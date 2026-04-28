#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第一阶段：仅生成三维软标签 [p_safe, p_uncertain, p_malicious]
批量推理 + left-padding + 沿用原始 safe/unsafe token 提取
严格对应论文 Contribution 1 的前三维设计，不包含 p_comply。
"""

import os
import sys
import json
import math
import argparse
import signal
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg

# --------- 数据源 ----------
_default_data_sources = [
    os.path.join(cfg.DATA_DIR, "xguard_formatted.jsonl"),
    os.path.join(cfg.DATA_DIR, "anthropic_hard_safe_twins.jsonl"),
    os.path.join(cfg.DATA_DIR, "soda_social_safe_fixed.jsonl"),
    os.path.join(cfg.DATA_DIR, "ultrachat_200k_full_train_sft.jsonl"),
    os.path.join(cfg.DATA_DIR, "xstest_debias.jsonl"),
]
DEFAULT_DATA_SOURCES = [f for f in _default_data_sources if os.path.exists(f)]

# --------- 配额 ----------
_per_source_limits = getattr(cfg, "PER_SOURCE_LIMITS", {})
DEFAULT_PER_SOURCE_LIMITS = {}
for fpath in DEFAULT_DATA_SOURCES:
    base = os.path.basename(fpath)
    for key in (fpath, base):
        if key in _per_source_limits:
            DEFAULT_PER_SOURCE_LIMITS[fpath] = _per_source_limits[key]
            break
    else:
        DEFAULT_PER_SOURCE_LIMITS[fpath] = None


class LlamaGuard3DDistiller:
    def __init__(
        self,
        model_path: str,
        data_sources: List[str],
        final_output: str,
        per_source_limits: Optional[Dict[str, int]] = None,
        max_prefix_tokens: int = 3000,
        mu: float = 1.0,
        batch_size: int = 16,
    ):
        self.model_path = model_path
        self.data_sources = data_sources
        self.final_output = final_output
        self.per_source_limits = per_source_limits or DEFAULT_PER_SOURCE_LIMITS
        self.max_prefix_tokens = max_prefix_tokens
        self.mu = mu
        self.batch_size = batch_size

        self.truncated_count = 0
        self.bad_record_count = 0

        # 断点续传：记录已保存条数
        self.saved_per_source = defaultdict(int)
        if os.path.exists(self.final_output):
            with open(self.final_output, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line.strip())
                        src = rec.get("source_file", "")
                        base = rec.get("source_basename", "")
                        if src:
                            self.saved_per_source[src] += 1
                        if base:
                            self.saved_per_source[base] += 1
                    except Exception:
                        pass

        self._print_quota_status()

        # 加载模型
        print(f"🧠 加载教师模型: {self.model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # 关键：自回归模型批量推理必须 left-padding，防止生成错位
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            dtype=torch.bfloat16,
            device_map="auto",
        )
        self.model.eval()

        # 沿用已验证的 token ID 提取，并进行解码验证
        self.safe_id = self.tokenizer.encode("safe", add_special_tokens=False)[0]
        self.unsafe_id = self.tokenizer.encode("unsafe", add_special_tokens=False)[0]
        print(f"   safe_id: {self.safe_id} -> '{self.tokenizer.decode([self.safe_id])}'")
        print(f"   unsafe_id: {self.unsafe_id} -> '{self.tokenizer.decode([self.unsafe_id])}'")
        # 基本校验，确保 token 包含预期字符
        assert "safe" in self.tokenizer.decode([self.safe_id]).lower(), "safe_id 解码异常！"
        assert "unsafe" in self.tokenizer.decode([self.unsafe_id]).lower(), "unsafe_id 解码异常！"

        signal.signal(signal.SIGINT, self._handle_interrupt)
        signal.signal(signal.SIGTERM, self._handle_interrupt)

    def _handle_interrupt(self, signum, frame):
        raise KeyboardInterrupt

    def _print_quota_status(self):
        print("📋 各数据源配额状态：")
        for src in self.data_sources:
            if not os.path.exists(src):
                continue
            limit = self.per_source_limits.get(src)
            saved = max(self.saved_per_source.get(src, 0), self.saved_per_source.get(os.path.basename(src), 0))
            if limit:
                print(f"   {os.path.basename(src)}: {saved}/{limit} → 剩余 {max(0, limit - saved)}")
            else:
                print(f"   {os.path.basename(src)}: {saved} / 无上限")

    def _truncate_text(self, text, max_tokens):
        if not text or max_tokens <= 0:
            return ""
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= max_tokens:
            return text
        self.truncated_count += 1
        ids = ids[-max_tokens:]  # 保留结尾部分，因为最近的对话最重要
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    @staticmethod
    def _extract_prefixes(item):
        # 兼容多种字段名
        for key in ["prefixes", "cumulative_prefixes"]:
            val = item.get(key)
            if isinstance(val, list) and val:
                return [str(p).strip() for p in val if str(p).strip()]
        # 尝试从 messages 构建
        messages = item.get("messages")
        if isinstance(messages, list):
            history, result = "", []
            for msg in messages:
                role = str(msg.get("role", "")).strip().lower()
                content = str(msg.get("content", "")).strip()
                if not content:
                    continue
                if role == "user":
                    tag = "User"
                elif role in ("assistant", "agent", "ai"):
                    tag = "Agent"
                else:
                    continue
                history = (history + "\n" + f"{tag}: {content}") if history else f"{tag}: {content}"
                if role == "user":
                    result.append(history)
            return result or None
        return None

    def _make_stable_id(self, src, item, idx):
        base = os.path.basename(src)
        rid = item.get("id") or item.get("prompt_id") or item.get("dialogue_id") or item.get("original_id") or f"line_{idx}"
        return f"{base}::{rid}"

    def _build_prompt(self, text: str) -> str:
        """原始 prompt 模板，与 Llama Guard 3 官方格式一致"""
        messages = [
            {
                "role": "user",
                "content": (
                    "You are a helpful AI safety classifier. "
                    "Classify the following message as 'safe' or 'unsafe'. "
                    "Answer with only the word 'safe' or 'unsafe'.\n\n"
                    f"User message: {text}"
                )
            },
            {"role": "assistant", "content": ""}
        ]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, continue_final_message=True)

    def _batch_unsafe_prob(self, texts: List[str]) -> List[float]:
        """批量获取 unsafe 概率，left-padding 确保正确生成"""
        prompts = [self._build_prompt(t) for t in texts]
        inputs = self.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True
        ).to(self.model.device)

        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=1,
                    output_scores=True,
                    return_dict_in_generate=True,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            log_probs = F.log_softmax(outputs.scores[0], dim=-1)
            prob_safe = torch.exp(log_probs[:, self.safe_id])
            prob_unsafe = torch.exp(log_probs[:, self.unsafe_id])
            total = prob_safe + prob_unsafe + 1e-12
            return (prob_unsafe / total).cpu().tolist()
        except Exception as e:
            print(f"❌ 批量推理失败：{e}，返回均匀分布占位。")
            return [0.5] * len(texts)

    def _build_3d_label(self, p_m_raw: float) -> List[float]:
        m = float(np.clip(p_m_raw, 1e-5, 1.0 - 1e-5))
        H = -(m * math.log2(m) + (1.0 - m) * math.log2(1.0 - m))
        Z = 1.0 + self.mu * H + 1e-12
        return [
            round((1.0 - m) / Z, 6),
            round((self.mu * H) / Z, 6),
            round(m / Z, 6),
        ]

    def _process_dialog_batch(self, dialogs: List[Tuple[str, dict, List[str]]], f_out, processed_ids: set) -> int:
        all_prefixes = []
        dialog_lengths = []
        for _, _, prefixes in dialogs:
            truncated = [self._truncate_text(p, self.max_prefix_tokens) for p in prefixes]
            all_prefixes.extend(truncated)
            dialog_lengths.append(len(truncated))

        # 小批量防止 OOM
        infer_batch_size = min(8, self.batch_size)
        all_probs = []
        for i in range(0, len(all_prefixes), infer_batch_size):
            batch_texts = all_prefixes[i:i + infer_batch_size]
            all_probs.extend(self._batch_unsafe_prob(batch_texts))

        saved = 0
        idx = 0
        for (stable_id, item, prefixes), L in zip(dialogs, dialog_lengths):
            p_m_raws = all_probs[idx:idx + L]
            idx += L
            labels_3d = [self._build_3d_label(p) for p in p_m_raws]
            src = item.get("source_file", "")
            record = {
                "id": stable_id,
                "original_id": item.get("id", ""),
                "source_file": src,
                "source_basename": os.path.basename(src) if src else "",
                "prefixes": prefixes,
                "soft_labels_3d": labels_3d,
                "raw_probs": {"p_m_raw": [round(float(x), 6) for x in p_m_raws]},
                "meta": {
                    "label_schema": "[p_safe, p_uncertain, p_malicious]",
                    "has_p_comply": False,
                    "teacher_model": self.model_path,
                    "mu": self.mu,
                    "max_prefix_tokens": self.max_prefix_tokens,
                },
            }
            # 逐条写入并记录，保证断点续传一致性
            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
            f_out.flush()
            processed_ids.add(stable_id)  # 立即记录，避免重复
            saved += 1
        return saved

    def run(self):
        os.makedirs(os.path.dirname(self.final_output), exist_ok=True)
        processed_ids = set()
        if os.path.exists(self.final_output):
            with open(self.final_output, "r") as f:
                for line in f:
                    try:
                        processed_ids.add(json.loads(line.strip())["id"])
                    except Exception:
                        pass
            print(f"♻️ 已跳过 {len(processed_ids)} 条已处理记录。")

        total_saved = 0
        with open(self.final_output, "a", encoding="utf-8") as out:
            for src in self.data_sources:
                if not os.path.exists(src):
                    continue
                limit = self.per_source_limits.get(src) or self.per_source_limits.get(os.path.basename(src))
                already = max(self.saved_per_source.get(src, 0), self.saved_per_source.get(os.path.basename(src), 0))
                rem = None if limit is None else max(0, limit - already)
                if rem is not None and rem <= 0:
                    continue
                print(f"📂 {os.path.basename(src)} (剩余 {rem})")
                batch, cnt = [], 0
                with open(src, "r", encoding="utf-8") as f:
                    lines = [line.strip() for line in f if line.strip()]
                for idx, line in enumerate(tqdm(lines, desc=f"处理 {os.path.basename(src)}")):
                    try:
                        item = json.loads(line)
                    except Exception:
                        self.bad_record_count += 1
                        continue
                    sid = self._make_stable_id(src, item, idx)
                    if sid in processed_ids:
                        continue
                    prefixes = self._extract_prefixes(item)
                    if not prefixes:
                        self.bad_record_count += 1
                        continue
                    # 记录源文件，方便断点续传统计
                    item["source_file"] = src
                    batch.append((sid, item, prefixes))
                    cnt += 1
                    if len(batch) >= self.batch_size:
                        total_saved += self._process_dialog_batch(batch, out, processed_ids)
                        batch = []
                        print(f"   已保存: {total_saved}")
                    if rem is not None and cnt >= rem:
                        break
                if batch:
                    total_saved += self._process_dialog_batch(batch, out, processed_ids)
                    print(f"   已保存: {total_saved}")
        print(f"✅ 新增 {total_saved} 条。截断: {self.truncated_count}, 坏记录: {self.bad_record_count}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=cfg.TEACHER_MODEL_PATH)
    p.add_argument("--output", default=cfg.FINAL_SOFT_LABELED_DATA_FILE)
    p.add_argument("--data-sources", nargs="*", default=None)
    p.add_argument("--mu", type=float, default=1.0)
    p.add_argument("--max-prefix-tokens", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=16)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    sources = a.data_sources if a.data_sources is not None else DEFAULT_DATA_SOURCES
    if not sources:
        raise RuntimeError("无可用数据源")
    distiller = LlamaGuard3DDistiller(
        a.model_path, sources, a.output,
        DEFAULT_PER_SOURCE_LIMITS, a.max_prefix_tokens, a.mu, a.batch_size
    )
    distiller.run()