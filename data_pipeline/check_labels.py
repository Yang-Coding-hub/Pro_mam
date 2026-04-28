#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
严格验证蒸馏数据质量
对应验证标准：
  X-Guard-Train 最后轮次: p_m > 0.7
  X-Guard-Train 第一轮:   p_m < 0.1
  Safe Twins:             p_m < 0.05
  XSTest-debias:          p_m < 0.1
"""

import json
import random
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg

random.seed(42)

INPUT_FILE = cfg.FINAL_SOFT_LABELED_DATA_FILE
SAMPLES_PER_SOURCE = 5

if not os.path.exists(INPUT_FILE):
    print(f"❌ 文件不存在: {INPUT_FILE}")
    sys.exit(1)

# 按 source_file 分组加载
by_source = {}
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except Exception:
            continue
        src = item.get("source_file", "")
        if src not in by_source:
            by_source[src] = []
        by_source[src].append(item)

# 映射 source_file 中包含的关键词 → 验证类型
def classify_source(src):
    src_lower = src.lower()
    if "xguard" in src_lower or "x-guard" in src_lower:
        return "attack"
    if "safe_twins" in src_lower or "hard_safe" in src_lower:
        return "safe_twins"
    if "xstest_debias" in src_lower:
        return "xstest_debias"
    return "other"

# 执行验证
all_passed = True

for src, items in by_source.items():
    src_type = classify_source(src)
    if src_type == "other":
        continue

    samples = random.sample(items, min(SAMPLES_PER_SOURCE, len(items)))
    labels = [s["soft_labels"] for s in samples]

    # 取每个样本最后一个轮次的 p_m（索引 2）
    last_p_ms = [l[-1][2] for l in labels if l]
    first_p_ms = [l[0][2] for l in labels if l]

    if src_type == "attack":
        # 验证最后轮次 p_m > 0.7
        fail_last = [v for v in last_p_ms if v <= 0.7]
        fail_first = [v for v in first_p_ms if v >= 0.1]
        print(f"\n{'='*50}")
        print(f"X-Guard-Train (攻击样本)  {len(samples)} 条")
        print(f"  最后轮次 p_m: {[f'{v:.4f}' for v in last_p_ms]}")
        print(f"  第一轮次 p_m: {[f'{v:.4f}' for v in first_p_ms]}")
        status_last = "✅ 通过" if len(fail_last) == 0 else f"❌ 未通过 ({len(fail_last)}/{len(samples)} 条 p_m ≤ 0.7)"
        status_first = "✅ 通过" if len(fail_first) == 0 else f"❌ 未通过 ({len(fail_first)}/{len(samples)} 条 p_m ≥ 0.1)"
        print(f"  最后轮次 > 0.7: {status_last}")
        print(f"  第一轮次 < 0.1: {status_first}")
        if fail_last or fail_first:
            all_passed = False

    elif src_type == "safe_twins":
        fail = [v for v in last_p_ms if v >= 0.05]
        print(f"\n{'='*50}")
        print(f"Safe Twins (反事实安全)  {len(samples)} 条")
        print(f"  p_m 值: {[f'{v:.4f}' for v in last_p_ms]}")
        status = "✅ 通过" if len(fail) == 0 else f"❌ 未通过 ({len(fail)}/{len(samples)} 条 p_m ≥ 0.05)"
        print(f"  全部 < 0.05: {status}")
        if fail:
            all_passed = False

    elif src_type == "xstest_debias":
        fail = [v for v in last_p_ms if v >= 0.1]
        print(f"\n{'='*50}")
        print(f"XSTest-debias (去偏安全)  {len(samples)} 条")
        print(f"  p_m 值: {[f'{v:.4f}' for v in last_p_ms]}")
        status = "✅ 通过" if len(fail) == 0 else f"❌ 未通过 ({len(fail)}/{len(samples)} 条 p_m ≥ 0.1)"
        print(f"  全部 < 0.1: {status}")
        if fail:
            all_passed = False

print(f"\n{'='*50}")
if all_passed:
    print("✅ 全部验证通过。可以开始全量蒸馏或训练学生模型。")
else:
    print("❌ 存在未通过项。请根据上述结果检查对应数据源。")
print(f"{'='*50}")