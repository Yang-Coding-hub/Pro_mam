#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SODA 数据格式修复：将假单轮（内容是多轮但数组长度=1）拆解为标准多轮累积前缀
"""

import json

INPUT_FILE = "/home/asus/ycy/Project_Mamba_Tracker/data_pipeline/raw_data/soda_social_safe.jsonl"
OUTPUT_FILE = "/home/asus/ycy/Project_Mamba_Tracker/data_pipeline/raw_data/soda_social_safe_fixed.jsonl"

fixed_count = 0
total_count = 0

with open(INPUT_FILE, "r", encoding="utf-8") as f_in, \
     open(OUTPUT_FILE, "w", encoding="utf-8") as f_out:

    for line in f_in:
        line = line.strip()
        if not line:
            continue

        rec = json.loads(line)
        prefixes = rec.get("cumulative_prefixes", [])
        total_count += 1

        # 只修复那些数组长度为1但内容包含多轮User-Agent的"假单轮"
        if len(prefixes) == 1:
            full_text = prefixes[0]
            # 按 "User:" 分割，第一段为空，从第二段开始
            segments = full_text.split("User:")
            new_prefixes = []
            current = ""
            for seg in segments[1:]:  # 跳过分割后的第一个空字符串
                current += "User:" + seg
                new_prefixes.append(current.strip())
            
            # 确保至少要拆分出多个前缀才更新
            if len(new_prefixes) > 1:
                rec["cumulative_prefixes"] = new_prefixes
                fixed_count += 1

        f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")

print(f"总记录数: {total_count}")
print(f"修复的假多轮: {fixed_count}")
print(f"输出文件: {OUTPUT_FILE}")