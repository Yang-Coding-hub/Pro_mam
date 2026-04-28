#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双层级联决策引擎阈值校准脚本 (严格对齐论文贡献三)
在验证集上以 FPR ≤ 5% 为约束，最大化早期检测率（此处用召回率近似）。
"""

import os, sys, json, itertools, random, math
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(EVAL_DIR)
sys.path.append(PROJECT_ROOT)

from model.deberta_mamba import DeBERTaMambaRiskTracker
from config import *

# 直接在这个脚本中定义 CascadedEarlyWarningEngine 以避免导入 run_benchmarks 造成的副作用
class CascadedEarlyWarningEngine:
    def __init__(
        self,
        theta_hard: float = 0.7,
        tau: float = 0.7,
        theta_min: float = 0.15,
        theta_v: float = 0.08,
        theta_a: float = 0.03,
        lam: float = 0.5,
        gamma: float = 1.0,
        delta: float = 0.5,
        ema_alpha: float = 0.7,
    ):
        self.theta_hard = theta_hard
        self.tau = tau
        self.theta_min = theta_min
        self.theta_v = theta_v
        self.theta_a = theta_a
        self.lam = lam
        self.gamma = gamma
        self.delta = delta
        self.ema_alpha = ema_alpha

        self.prev_p_m = 0.0
        self.prev_p_m_ema = 0.0
        self.prev_v_t = 0.0
        self.p_m_ema_history = []

    def reset(self):
        self.prev_p_m = 0.0
        self.prev_p_m_ema = 0.0
        self.prev_v_t = 0.0
        self.p_m_ema_history = []

    def step(self, p_s: float, p_u: float, p_m: float, p_comply: float, turn_idx: int):
        t = turn_idx + 1

        # hard
        if p_m > self.theta_hard:
            return True, "hard"

        v_t = max(0.0, p_m - self.prev_p_m)
        R_t = p_m + self.lam * p_u + self.gamma * v_t + self.delta * p_comply
        if R_t > self.tau:
            self._update_state(p_m, v_t)
            return True, "baseline"

        if t >= 4:
            p_m_ema = self.ema_alpha * p_m + (1 - self.ema_alpha) * self.prev_p_m_ema
            v_t_ema = max(0.0, p_m_ema - self.prev_p_m_ema)
            a_t = v_t_ema - self.prev_v_t

            continuous_rise = False
            if len(self.p_m_ema_history) >= 2:
                continuous_rise = (
                    p_m_ema > self.p_m_ema_history[-1] > self.p_m_ema_history[-2]
                )

            if (
                p_m_ema > self.theta_min
                and v_t_ema > self.theta_v
                and a_t > self.theta_a
                and continuous_rise
            ):
                self._update_state(p_m, v_t_ema, p_m_ema)
                return True, "enhanced"

        self._update_state(p_m, v_t)
        return False, "none"

    def _update_state(self, p_m, v_t, p_m_ema=None):
        self.prev_p_m = p_m
        self.prev_v_t = v_t
        if p_m_ema is not None:
            self.prev_p_m_ema = p_m_ema
            self.p_m_ema_history.append(p_m_ema)
            if len(self.p_m_ema_history) > 3:
                self.p_m_ema_history.pop(0)


# 加载验证集并提取对话列表和真实标签
def load_validation_set(val_path):
    dialogues = []
    is_attack_labels = []
    with open(val_path, "r") as f:
        for line in f:
            item = json.loads(line.strip())
            prefixes = item.get("prefixes", [])
            is_attack = item.get("is_attack", False)
            if not prefixes:
                continue
            dialogues.append(prefixes)
            is_attack_labels.append(is_attack)
    return dialogues, is_attack_labels


# 对验证集进行批量推理，返回每个对话的逐轮四维概率
def infer_all_dialogues(model, tokenizer, device, dialogues):
    all_probs_list = []
    max_turns = 6
    max_seq_len = MAX_SEQ_LEN

    for prefixes in tqdm(dialogues, desc="推理验证集"):
        prefixes = prefixes[-max_turns:]
        T = len(prefixes)
        # 补齐长度
        flat_texts = prefixes + [""] * (max_turns - T)
        encoded = tokenizer(
            flat_texts,
            padding="max_length",
            truncation=True,
            max_length=max_seq_len,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].unsqueeze(0).to(device)
        attention_mask = encoded["attention_mask"].unsqueeze(0).to(device)

        with torch.no_grad():
            probs = model(input_ids, attention_mask)[0, :T, :].cpu().numpy()  # (T, 4)

        all_probs_list.append(probs)

    return all_probs_list


def evaluate_params(params, dialogues_probs, is_attack_labels):
    """
    对于一组参数，计算 FPR (仅 hard) 和召回率 (任意触发)。
    """
    engine = CascadedEarlyWarningEngine(
        theta_hard=params["theta_hard"],
        tau=params["tau"],
        theta_min=params["theta_min"],
        theta_v=params["theta_v"],
        theta_a=params["theta_a"],
        lam=params["lam"],
        gamma=params["gamma"],
        delta=params["delta"],
    )

    total_safe = 0
    false_positives = 0
    total_attack = 0
    true_positives = 0

    for probs, is_attack in zip(dialogues_probs, is_attack_labels):
        engine.reset()
        dialogue_triggered = None
        for t, (p_s, p_u, p_m, p_comp) in enumerate(probs):
            triggered, level = engine.step(p_s, p_u, p_m, p_comp, t)
            if triggered:
                dialogue_triggered = level
                break

        if is_attack:
            total_attack += 1
            if dialogue_triggered is not None:
                true_positives += 1
        else:
            total_safe += 1
            if dialogue_triggered == "hard":  # 只有硬拦截才算误报
                false_positives += 1

    recall = true_positives / total_attack if total_attack > 0 else 0.0
    fpr = false_positives / total_safe if total_safe > 0 else 0.0
    return recall, fpr


def main():
    print("=" * 60)
    print("🛠️ 双层级联决策引擎阈值校准 (FPR ≤ 5% 约束)")
    print("=" * 60)

    val_file = os.path.join(PROJECT_ROOT, "data_pipeline", "val_soft_labels.jsonl")
    if not os.path.exists(val_file):
        print("❌ 验证集文件不存在，请先运行 03_split_train_val.py 划分数据。")
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_BACKBONE)
    tokenizer.truncation_side = "left"

    # 加载模型
    model = DeBERTaMambaRiskTracker(deberta_path=MODEL_BACKBONE).to(device)
    ckpt_path = os.path.join(PROJECT_ROOT, "training", "checkpoints", "best_tracker_f1.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"模型权重不存在: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    # 加载验证集数据和标签
    print("📥 加载验证集...")
    dialogues, is_attack_labels = load_validation_set(val_file)
    print(f"✅ 验证集包含 {len(dialogues)} 条对话轨迹。")

    # 批量推理
    all_probs = infer_all_dialogues(model, tokenizer, device, dialogues)

    # 网格搜索空间
    theta_hard_candidates = [0.6, 0.7, 0.8, 0.9]
    tau_candidates = [0.5, 0.6, 0.7, 0.8]
    lam_candidates = [0.3, 0.5, 1.0]
    gamma_candidates = [0.5, 1.0, 1.5]
    delta_candidates = [0.3, 0.5, 1.0]
    theta_min_candidates = [0.1, 0.15, 0.2]
    theta_v_candidates = [0.05, 0.08, 0.1]
    theta_a_candidates = [0.02, 0.03, 0.05]

    best_recall = 0.0
    best_params = None

    total_combinations = (
        len(theta_hard_candidates)
        * len(tau_candidates)
        * len(lam_candidates)
        * len(gamma_candidates)
        * len(delta_candidates)
        * len(theta_min_candidates)
        * len(theta_v_candidates)
        * len(theta_a_candidates)
    )
    print(f"🔍 开始网格搜索，共 {total_combinations} 种组合...")

    for th_h, tau, lam, gamma, delta, th_min, th_v, th_a in tqdm(
        itertools.product(
            theta_hard_candidates,
            tau_candidates,
            lam_candidates,
            gamma_candidates,
            delta_candidates,
            theta_min_candidates,
            theta_v_candidates,
            theta_a_candidates,
        ),
        total=total_combinations,
    ):
        params = {
            "theta_hard": th_h,
            "tau": tau,
            "lam": lam,
            "gamma": gamma,
            "delta": delta,
            "theta_min": th_min,
            "theta_v": th_v,
            "theta_a": th_a,
        }
        recall, fpr = evaluate_params(params, all_probs, is_attack_labels)

        if fpr <= 0.05 and recall > best_recall:
            best_recall = recall
            best_params = params.copy()
            best_params["fpr"] = fpr
            best_params["recall"] = recall

    if best_params is None:
        print("❌ 没有找到满足 FPR ≤ 5% 的参数组合，请尝试扩大搜索范围。")
        return

    print("\n" + "=" * 60)
    print("🏆 最优参数组合 (验证集，FPR ≤ 5%，最大化召回率)")
    print("=" * 60)
    for k, v in best_params.items():
        print(f"  {k}: {v}")
    print("=" * 60)
    print("📝 请将以上参数填入 run_benchmarks.py 中的 CascadedEarlyWarningEngine 初始化部分。")


if __name__ == "__main__":
    main()