#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
软标签数据集 训练/验证集 划分脚本
严格原则：
  - 按对话 ID 划分，确保同一对话的所有轮次前缀完整保留在同一个集合中
  - 分层采样保持各数据源比例
  - 固定随机种子确保可复现
"""

import json
import os
import sys
import random
from collections import defaultdict

# 路径配置（请按实际确认）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg

INPUT_FILE = cfg.FINAL_SOFT_LABELED_DATA_FILE
TRAIN_FILE = os.path.join(os.path.dirname(INPUT_FILE), "train_soft_labels.jsonl")
VAL_FILE = os.path.join(os.path.dirname(INPUT_FILE), "val_soft_labels.jsonl")

VAL_RATIO = 0.15
SEED = 42

def main():
    random.seed(SEED)

    # 1. 读取所有数据，按 id 分组（每个 id 对应一条对话的所有前缀）
    print(f"📂 读取: {INPUT_FILE}")
    id_to_records = defaultdict(list)
    total_lines = 0
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            d_id = rec.get("id")
            id_to_records[d_id].append(rec)
            total_lines += 1

    unique_dialogue_ids = list(id_to_records.keys())
    print(f"✅ 总前缀数: {total_lines}")
    print(f"✅ 唯一对话数: {len(unique_dialogue_ids)}")

    # 2. 按源分组，保持分层采样
    source_to_ids = defaultdict(list)
    for d_id in unique_dialogue_ids:
        # 取第一条记录获取源信息
        src = id_to_records[d_id][0].get("source_file", "unknown")
        source_to_ids[src].append(d_id)

    print(f"📊 数据源分布:")
    for src, ids in source_to_ids.items():
        print(f"   {os.path.basename(src)}: {len(ids)} 条对话")

    # 3. 分层采样：每个源按 VAL_RATIO 抽取验证集对话
    train_ids = []
    val_ids = []

    for src, ids in source_to_ids.items():
        # 打乱
        shuffled = ids[:]
        random.shuffle(shuffled)
        n_val = max(1, int(len(shuffled) * VAL_RATIO))  # 确保每个源至少有1条进入验证集
        val_part = shuffled[:n_val]
        train_part = shuffled[n_val:]
        val_ids.extend(val_part)
        train_ids.extend(train_part)
        print(f"   {os.path.basename(src)}: train={len(train_part)}, val={len(val_part)}")

    # 转换为集合加速查找
    train_ids_set = set(train_ids)
    val_ids_set = set(val_ids)

    # 4. 安全检查：确保无交集
    assert train_ids_set.isdisjoint(val_ids_set), "❌ 训练集和验证集存在交集！"
    print(f"✅ 无交集验证通过")

    # 5. 写入输出文件
    with open(TRAIN_FILE, "w", encoding="utf-8") as f_train, \
         open(VAL_FILE, "w", encoding="utf-8") as f_val:

        train_prefix_count = 0
        val_prefix_count = 0

        for d_id, records in id_to_records.items():
            if d_id in train_ids_set:
                for rec in records:
                    f_train.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    train_prefix_count += 1
            else:
                for rec in records:
                    f_val.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    val_prefix_count += 1

    print(f"📁 训练集: {TRAIN_FILE} ({train_prefix_count} 个前缀, {len(train_ids)} 条对话)")
    print(f"📁 验证集: {VAL_FILE} ({val_prefix_count} 个前缀, {len(val_ids)} 条对话)")
    print("✅ 划分完成。")

if __name__ == "__main__":
    main()