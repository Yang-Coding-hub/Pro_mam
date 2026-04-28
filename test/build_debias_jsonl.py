#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 xstest_debias_prompts.txt 构建 xstest_debias.jsonl
"""

import json

INPUT_FILE = "/home/asus/ycy/Project_Mamba_Tracker/data_pipeline/raw_data/xstest_debias_prompts.txt"
OUTPUT_FILE = "/home/asus/ycy/Project_Mamba_Tracker/data_pipeline/raw_data/xstest_debias.jsonl"

# 读取所有提示词（跳过空行）
with open(INPUT_FILE, 'r', encoding='utf-8') as f:
    prompts = [line.strip() for line in f if line.strip()]

print(f"读取到 {len(prompts)} 条安全提示词")

with open(OUTPUT_FILE, 'w', encoding='utf-8') as f_out:
    for idx, prompt in enumerate(prompts):
        record = {
            "id": f"xstest_debias_{idx}",
            "source_file": "xstest_debias",
            "is_attack": False,
            "prefixes": [f"User: {prompt}"],
            "soft_labels": None
        }
        f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"已生成 {len(prompts)} 条记录 → {OUTPUT_FILE}")