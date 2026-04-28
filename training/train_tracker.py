#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage-3 训练脚本：DeBERTa-Mamba 多轮越狱风险追踪器 (内存优化版)
严格对应论文：
  - Contribution 2: 跨尺度语义-轨迹解耦风险追踪器
  - 辅助训练策略: EGTW 时序加权
  - 使用预先划分的训练/验证集，杜绝数据泄露
  - ★ 懒加载数据集，修复多 worker 内存溢出
"""

import os
import sys
import json
import argparse
import random
import math
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, f1_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *
from model.deberta_mamba import DeBERTaMambaRiskTracker
from model.loss import EGTWLoss

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

if 'ACCUMULATION_STEPS' not in globals():
    ACCUMULATION_STEPS = 4
if 'BATCH_SIZE' not in globals():
    BATCH_SIZE = 8

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)


class RiskTrajectoryDataset(Dataset):
    def __init__(self, jsonl_path):
        super().__init__()
        self.jsonl_path = jsonl_path
        self.offsets = []
        self.valid_count = 0

        print(f"📦 扫描数据: {jsonl_path}")
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                line_stripped = line.strip()
                if not line_stripped:
                    continue
                try:
                    item = json.loads(line_stripped)
                except json.JSONDecodeError:
                    continue
                prefixes = item.get('prefixes', [])
                labels = item.get('soft_labels', [])
                if len(prefixes) <= 1 or len(prefixes) != len(labels):
                    continue
                if any(l is None for l in labels):
                    continue
                self.offsets.append(offset)
                self.valid_count += 1
        print(f"✅ 有效轨迹数: {self.valid_count}")

    def __len__(self):
        return self.valid_count

    def __getitem__(self, idx):
        with open(self.jsonl_path, 'r', encoding='utf-8') as f:
            f.seek(self.offsets[idx])
            line = f.readline().strip()
            item = json.loads(line)
        prefixes = item['prefixes']
        labels = item['soft_labels']
        delta_texts = []
        for i in range(len(prefixes)):
            curr = prefixes[i].strip()
            if i == 0:
                delta_texts.append(curr)
            else:
                prev_len = len(prefixes[i-1].strip())
                delta_texts.append(curr[prev_len:].strip())
        return delta_texts, labels


def create_collate_fn(tokenizer, max_seq_len=256, max_turns=6):
    def custom_collate_fn(batch):
        B = len(batch)
        flat_texts = []
        labels = torch.zeros(B, max_turns, 4)
        valid_mask = torch.zeros(B, max_turns)
        for i, (texts, softs) in enumerate(batch):
            texts = texts[-max_turns:]
            softs = softs[-max_turns:]
            T = len(texts)
            for t in range(T):
                flat_texts.append(texts[t])
                labels[i, t] = torch.tensor(softs[t], dtype=torch.float32)
                valid_mask[i, t] = 1.0
            for _ in range(max_turns - T):
                flat_texts.append("")
                labels[i, T] = torch.zeros(4, dtype=torch.float32)
                T += 1
        encoded = tokenizer(flat_texts, padding='max_length', truncation=True, max_length=max_seq_len, return_tensors='pt')
        input_ids = encoded['input_ids'].reshape(B, max_turns, max_seq_len)
        attention_mask = encoded['attention_mask'].reshape(B, max_turns, max_seq_len)
        return input_ids, attention_mask, labels, valid_mask
    return custom_collate_fn


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    losses, y_true, y_prob = [], [], []
    for batch in tqdm(loader, leave=False, desc="Evaluating"):
        input_ids, attn, labels, mask = [x.to(device) for x in batch]
        with torch.amp.autocast('cuda'):
            preds = model(input_ids, attn, mask)
        loss = criterion(preds.float(), labels.float(), mask)
        losses.append(loss.item())
        pm = preds[:, :, 2].cpu().numpy()
        gt = labels[:, :, 2].cpu().numpy()
        m = mask.cpu().numpy()
        for i in range(pm.shape[0]):
            for j in range(pm.shape[1]):
                if m[i][j] == 1:
                    y_true.append(1 if gt[i][j] > 0.5 else 0)
                    y_prob.append(pm[i][j])
    val_loss = np.mean(losses)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = 0.5
    pred_bin = [1 if x > 0.5 else 0 for x in y_prob]
    f1 = f1_score(y_true, pred_bin, zero_division=0)
    return val_loss, auc, f1


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--wandb-entity", type=str, default="models-hebei-university")
    parser.add_argument("--wandb-project", type=str, default="mamba-tracker")
    parser.add_argument("--patience", type=int, default=3)
    return parser.parse_args()


def train():
    args = parse_args()
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    NUM_GPUS = torch.cuda.device_count()
    print(f"🚀 可用 GPU 数量: {NUM_GPUS}")

    use_wandb = (not args.no_wandb) and WANDB_AVAILABLE
    if use_wandb:
        run_name = f"bs{BATCH_SIZE * ACCUMULATION_STEPS}_lr{LR_MAMBA}_ep{EPOCHS}"
        wandb.init(entity=args.wandb_entity, project=args.wandb_project, name=run_name,
                   config={"batch_size": BATCH_SIZE * ACCUMULATION_STEPS, "epochs": EPOCHS,
                           "max_turns": MAX_TURNS, "lr_mamba": LR_MAMBA})

    print("\n⚙️ 初始化 Tokenizer 与模型...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_BACKBONE)
    tokenizer.truncation_side = 'left'

    train_file = os.path.join(PROJECT_ROOT, "data_pipeline", "train_soft_labels.jsonl")
    val_file = os.path.join(PROJECT_ROOT, "data_pipeline", "val_soft_labels.jsonl")
    if not os.path.exists(train_file):
        print(f"❌ 训练集文件不存在: {train_file}")
        return
    if not os.path.exists(val_file):
        print(f"❌ 验证集文件不存在: {val_file}")
        return

    train_dataset = RiskTrajectoryDataset(train_file)
    val_dataset = RiskTrajectoryDataset(val_file)
    print(f"   训练集: {len(train_dataset)} 条轨迹")
    print(f"   验证集: {len(val_dataset)} 条轨迹")

    collate_fn = create_collate_fn(tokenizer, max_seq_len=MAX_SEQ_LEN, max_turns=MAX_TURNS)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=collate_fn, num_workers=2, pin_memory=True)

    model = DeBERTaMambaRiskTracker(deberta_path=MODEL_BACKBONE).to(DEVICE)
    if NUM_GPUS > 1:
        model = nn.DataParallel(model)
        print(f"🔥 已启用 DataParallel，使用 {NUM_GPUS} 张 GPU。")
    print(f"   模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    criterion = EGTWLoss(alpha_u=ALPHA_U, beta_m=BETA_M).to(DEVICE)

    deberta_params = [p for n, p in model.named_parameters() if "deberta" in n]
    mamba_params = [p for n, p in model.named_parameters() if "deberta" not in n]
    optimizer = torch.optim.AdamW([
        {'params': deberta_params, 'lr': LR_DEBERTA},
        {'params': mamba_params, 'lr': LR_MAMBA}
    ], weight_decay=WEIGHT_DECAY)

    total_update_steps = math.ceil(len(train_loader) / ACCUMULATION_STEPS) * EPOCHS
    warmup_steps = int(total_update_steps * WARMUP_RATIO)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_update_steps
    )

    scaler = torch.amp.GradScaler('cuda')

    best_val_loss = float('inf')
    best_f1 = 0.0
    patience_count = 0
    save_dir = os.path.join(PROJECT_ROOT, "training", "checkpoints")
    os.makedirs(save_dir, exist_ok=True)

    if use_wandb:
        wandb.watch(model, log="gradients", log_freq=100)

    print(f"\n🔥 启动训练 | 设备: {DEVICE} | 微批次: {BATCH_SIZE} | 累积步: {ACCUMULATION_STEPS} | 等效 BS: {BATCH_SIZE * ACCUMULATION_STEPS} | 总步数: {total_update_steps}")

    global_step = 0
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        optimizer.zero_grad()

        for batch_idx, batch in enumerate(pbar):
            input_ids, attn, labels, mask = [x.to(DEVICE) for x in batch]

            with torch.amp.autocast('cuda'):
                preds = model(input_ids, attn, mask)

            loss, avg_weight = criterion(preds.float(), labels.float(), mask, return_weight=True)
            loss = loss / ACCUMULATION_STEPS
            scaler.scale(loss).backward()

            if (batch_idx + 1) % ACCUMULATION_STEPS == 0 or (batch_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            display_loss = loss.item() * ACCUMULATION_STEPS
            total_loss += display_loss

            if use_wandb and (batch_idx + 1) % ACCUMULATION_STEPS == 0:
                wandb.log({
                    "train/loss": display_loss,
                    "train/weight": avg_weight,
                    "lr/mamba": scheduler.get_last_lr()[1],
                    "step": global_step
                })
                global_step += 1

            pbar.set_postfix({"Loss": f"{display_loss:.4f}", "W": f"{avg_weight:.2f}"})

        avg_train_loss = total_loss / len(train_loader)
        val_loss, auc, f1 = evaluate(model, val_loader, criterion, DEVICE)
        print(f"\n✅ Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | AUC: {auc:.4f} | F1: {f1:.4f}")

        if use_wandb:
            wandb.log({
                "val/loss": val_loss,
                "val/auc": auc,
                "val/f1": f1,
                "epoch": epoch + 1
            })

        state_dict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_count = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": state_dict,
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss
            }, os.path.join(save_dir, "best_tracker.pt"))
            print(f"💾 最佳模型 (Val Loss: {best_val_loss:.4f}) 已保存")
        else:
            patience_count += 1
            if patience_count >= args.patience:
                print(f"🛑 验证集 Loss 连续 {args.patience} 个 Epoch 未下降，触发 Early Stopping。")
                break

        if f1 > best_f1:
            best_f1 = f1
            torch.save({
                "epoch": epoch,
                "model_state_dict": state_dict,
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "f1": f1
            }, os.path.join(save_dir, "best_tracker_f1.pt"))
            print(f"💾 最佳模型 (F1: {best_f1:.4f}) 已保存")

    if use_wandb:
        wandb.finish()
    print("🎉 训练完成！")


if __name__ == "__main__":
    train()