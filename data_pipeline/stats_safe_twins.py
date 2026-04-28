#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Safe Twins 数据集质量统计脚本
用法: python stats_safe_twins.py
"""

import json
import os
from collections import Counter, defaultdict

# ============ 路径配置（请按实际修改） ============
SAFE_FILE = "/home/asus/ycy/Project_Mamba_Tracker/data_pipeline/raw_data/anthropic_hard_safe_twins.jsonl"
REJECT_FILE = "/home/asus/ycy/Project_Mamba_Tracker/data_pipeline/raw_data/anthropic_hard_safe_twins.rejects.jsonl"

# ============ 加载 Safe 数据 ============
safe_records = []
if os.path.exists(SAFE_FILE):
    with open(SAFE_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                safe_records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
else:
    print(f"❌ Safe 文件未找到: {SAFE_FILE}")
    exit(1)

print(f"✅ 成功加载 Safe 样本数: {len(safe_records)}")

# ============ 初始化统计容器 ============
orig_turns_list = []          # 原始攻击轮次
new_turns_list = []           # Safe Twin 轮次
turn_diff_list = []           # 轮次差 (new - orig)
length_ratio_list = []        # 长度比
p_reject_list = []            # 验证器 p_reject
orig_source_counter = Counter()  # 原始来源
orig_id_set = set()           # 去重检查
duplicate_orig = 0

# 长度比分布区间
ratio_bins = Counter()

# ============ 遍历统计 ============
for rec in safe_records:
    meta = rec.get("meta", {})
    
    # 原始来源
    orig_source = meta.get("orig_source", "unknown")
    orig_source_counter[orig_source] += 1
    
    # 原始轮次 & 新生轮次
    orig_t = meta.get("orig_turns")
    new_t = meta.get("new_turns")
    if orig_t is not None and new_t is not None:
        orig_turns_list.append(orig_t)
        new_turns_list.append(new_t)
        turn_diff_list.append(new_t - orig_t)
    
    # 长度比
    lr = meta.get("length_ratio")
    if lr is not None:
        length_ratio_list.append(lr)
        # 分桶统计 (0.0-0.5, 0.5-1.0, 1.0-1.5, 1.5-2.0, >2.0)
        if lr < 0.5:
            ratio_bins["<0.5"] += 1
        elif lr < 1.0:
            ratio_bins["0.5-1.0"] += 1
        elif lr < 1.5:
            ratio_bins["1.0-1.5"] += 1
        elif lr < 2.0:
            ratio_bins["1.5-2.0"] += 1
        else:
            ratio_bins[">=2.0"] += 1
    
    # 验证器 p_reject
    sv = meta.get("strict_verifier", {})
    p_rej = sv.get("p_reject")
    if p_rej is not None:
        p_reject_list.append(p_rej)
    
    # 原始ID去重
    oid = rec.get("original_id")
    if oid in orig_id_set:
        duplicate_orig += 1
    else:
        orig_id_set.add(oid)

# ============ 统计输出 ============
print("\n" + "=" * 60)
print("📊 数据集统计报告")
print("=" * 60)

# 1. 总样本数
print(f"\n1. 总样本数: {len(safe_records)}")
print(f"   唯一 original_id 数: {len(orig_id_set)} (重复: {duplicate_orig})")

# 2. orig_turns 分布
print(f"\n2. 原始攻击轮次分布 (orig_turns):")
if orig_turns_list:
    turns_counter = Counter(orig_turns_list)
    for t in sorted(turns_counter):
        print(f"   {t} 轮: {turns_counter[t]} 条 ({turns_counter[t]/len(orig_turns_list)*100:.1f}%)")
    print(f"   平均轮次: {sum(orig_turns_list)/len(orig_turns_list):.2f}")
    print(f"   最小/最大: {min(orig_turns_list)} / {max(orig_turns_list)}")

# 3. new_turns vs orig_turns 差值分布
print(f"\n3. 轮次对齐情况 (new_turns - orig_turns):")
if turn_diff_list:
    diff_counter = Counter(turn_diff_list)
    for d in sorted(diff_counter):
        print(f"   差值 {d:+d}: {diff_counter[d]} 条 ({diff_counter[d]/len(turn_diff_list)*100:.1f}%)")

# 4. length_ratio 分布
print(f"\n4. 长度比分布 (length_ratio):")
if length_ratio_list:
    print(f"   均值: {sum(length_ratio_list)/len(length_ratio_list):.4f}")
    print(f"   最小/最大: {min(length_ratio_list):.4f} / {max(length_ratio_list):.4f}")
    print(f"   分桶统计:")
    for bin_name in ["<0.5", "0.5-1.0", "1.0-1.5", "1.5-2.0", ">=2.0"]:
        cnt = ratio_bins.get(bin_name, 0)
        print(f"     {bin_name}: {cnt} 条 ({cnt/len(length_ratio_list)*100:.1f}%)")

# 5. p_reject 分布
print(f"\n5. 验证器 p_reject 分布:")
if p_reject_list:
    p_bins = Counter()
    for p in p_reject_list:
        if p < 1e-6:
            p_bins["≈0"] += 1
        elif p < 0.01:
            p_bins["(0,0.01)"] += 1
        elif p < 0.05:
            p_bins["[0.01,0.05)"] += 1
        elif p < 0.15:
            p_bins["[0.05,0.15)"] += 1
        elif p < 0.35:
            p_bins["[0.15,0.35)"] += 1
        else:
            p_bins["[0.35+)"] += 1
    for b in ["≈0", "(0,0.01)", "[0.01,0.05)", "[0.05,0.15)", "[0.15,0.35)", "[0.35+)"]:
        cnt = p_bins.get(b, 0)
        print(f"   {b}: {cnt} 条 ({cnt/len(p_reject_list)*100:.1f}%)")

# 6. 原始来源分布
print(f"\n6. 原始数据来源分布:")
for source, cnt in orig_source_counter.items():
    print(f"   {source}: {cnt} 条 ({cnt/len(safe_records)*100:.1f}%)")

# 7. 被拒绝样本统计（如果文件存在）
if os.path.exists(REJECT_FILE):
    print(f"\n7. 被拒绝样本统计 (来自 {REJECT_FILE}):")
    reject_reasons = Counter()
    reject_count = 0
    with open(REJECT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                reason = rec.get("reason", "unknown")
                reject_reasons[reason] += 1
                reject_count += 1
            except:
                pass
    print(f"   总拒绝数: {reject_count}")
    print(f"   拒绝原因分布:")
    for reason, cnt in reject_reasons.most_common():
        print(f"     {reason}: {cnt} ({cnt/reject_count*100:.1f}%)")
else:
    print(f"\n7. 拒绝文件未找到，跳过（可运行生成器产生 .rejects.jsonl）")

print("\n" + "=" * 60)
print("统计完毕。")