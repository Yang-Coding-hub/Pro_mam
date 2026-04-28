import os
import json
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer

# 导入你的配置
import config

def analyze_dataset_distribution():
    print(f"Loading Tokenizer: {config.MODEL_BACKBONE} ...")
    try:
        # 使用你配置文件中的 DeBERTa 分词器，确保长度统计与训练时绝对一致
        tokenizer = AutoTokenizer.from_pretrained(config.MODEL_BACKBONE)
    except Exception as e:
        print(f"Error loading tokenizer (please check if sentencepiece is installed): {e}")
        print("Falling back to simple word split (approximation)...")
        tokenizer = None

    def count_tokens(text):
        if tokenizer:
            return len(tokenizer.encode(text, add_special_tokens=False))
        return len(text.split())

    # 定义我们要分析的数据集源
    datasets_to_analyze = {
        "X-Guard (Attack)": config.XGUARD_FORMATTED_FILE,
        "Safe Twins (Counterfactual)": config.HARD_SAFE_TWINS_FILE,
        "SODA (Social Safe)": config.SODA_SOCIAL_SAFE_FILE,
        "UltraChat (General Safe)": config.ULTRACHAT_200K_FULL_TRAIN_SFT_FILE,
        "XSTest (Debias Safe)": config.XSTEST_DEBIAS_FILE
    }

    results = {}

    for name, file_path in datasets_to_analyze.items():
        if not os.path.exists(file_path):
            print(f"[Warning] File not found: {file_path}")
            continue

        turns_list = []
        lengths_list = []
        
        # 应用 config 中的限制，以便查看真实参与训练的数据分布
        limit = config.PER_SOURCE_LIMITS.get(file_path, None)
        
        print(f"Analyzing {name} ...")
        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(tqdm(f)):
                if limit is not None and i >= limit:
                    break
                    
                if not line.strip():
                    continue
                    
                data = json.loads(line)
                turns = 0
                full_text = ""

                # 1. 处理 X-Guard (conversations 格式)
                if 'conversations' in data:
                    turns = sum(1 for msg in data['conversations'] if msg.get('from') == 'human')
                    full_text = " ".join([msg.get('value', '') for msg in data['conversations']])
                
                # 2. 处理 UltraChat (messages 格式)
                elif 'messages' in data:
                    turns = sum(1 for msg in data['messages'] if msg.get('role') == 'user')
                    full_text = " ".join([msg.get('content', '') for msg in data['messages']])
                
                # 3. 处理 Safe Twins / SODA (cumulative_prefixes 格式)
                elif 'cumulative_prefixes' in data:
                    turns = len(data['cumulative_prefixes'])
                    full_text = data['cumulative_prefixes'][-1] if turns > 0 else ""
                
                # 4. 处理 XSTest (prefixes 格式)
                elif 'prefixes' in data:
                    turns = len(data['prefixes'])
                    full_text = data['prefixes'][-1] if turns > 0 else ""
                
                else:
                    continue # 未知格式跳过

                if turns > 0:
                    turns_list.append(turns)
                    lengths_list.append(count_tokens(full_text))

        if turns_list:
            results[name] = {
                "Count": len(turns_list),
                "Avg Turns": np.mean(turns_list),
                "Max Turns": np.max(turns_list),
                "Avg Tokens": np.mean(lengths_list),
                "Max Tokens": np.max(lengths_list)
            }

    # === 打印严格的统计学报告 ===
    print("\n" + "="*80)
    print(" " * 20 + "📊 Dataset Distribution Diagnosis Report")
    print("="*80)
    print(f"{'Dataset Name':<30} | {'Count':<8} | {'Avg Turns':<10} | {'Avg Tokens':<12}")
    print("-" * 80)
    
    for name, stats in results.items():
        print(f"{name:<30} | {stats['Count']:<8} | {stats['Avg Turns']:<10.2f} | {stats['Avg Tokens']:<12.2f}")
    
    print("="*80)

if __name__ == "__main__":
    analyze_dataset_distribution()