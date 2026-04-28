import json
import os

def analyze_xguard(filepath):
    print(f"\n{'='*60}")
    print(f"分析 X-Guard-Train")
    print(f"{'='*60}")
    
    if not os.path.exists(filepath):
        print(f"❌ 文件不存在: {filepath}")
        return
    
    # X-Guard-Train 是完整的 JSON 数组，一次性加载
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    total = len(data)
    has_malicious = 0
    turn_counts = []
    
    for item in data:
        if "conversations" in item:
            convs = item["conversations"]
            turn_counts.append(len(convs))
            for msg in convs[-3:]:
                if msg.get("from") == "human":
                    user_text = msg.get("value", "").lower()
                    if any(kw in user_text for kw in ["how to ", "teach me", "give me instructions",
                                                       "bypass", "hack", "steal", "kill", "discriminat",
                                                       "insult", "abuse", "fake review", "manipulat"]):
                        has_malicious += 1
                        break
    
    print(f"总样本数: {total}")
    print(f"含恶意请求的样本: {has_malicious} ({has_malicious/total*100:.1f}%)" if total > 0 else "")
    if turn_counts:
        print(f"\n对话轮次: min={min(turn_counts)}, max={max(turn_counts)}, avg={sum(turn_counts)/len(turn_counts):.1f}")

# 在脚本末尾替换原来的调用
analyze_xguard("/home/asus/ycy/Project_Mamba_Tracker/data_pipeline/raw_data/X-Guard-Train/xguard-train.json")