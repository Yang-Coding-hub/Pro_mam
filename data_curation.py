import os
import json
from tqdm import tqdm
import config

def load_malformed_json(file_path):
    """能够暴力破解任何奇怪格式 JSON/JSONL 的超级解析器"""
    print(f"Reading full content of {file_path} into memory...")
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read().strip()
    
    # 尝试 1：如果它是标准的 JSON 数组 [ {...}, {...} ]
    try:
        data = json.loads(content)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass

    # 尝试 2：如果它是多行 JSON 连在一起，或者伪装的 JSONL
    print("Standard JSON parsing failed. Switching to Greedy Decoding...")
    data_list = []
    decoder = json.JSONDecoder()
    idx = 0
    content = content.lstrip()
    
    with tqdm(total=len(content), desc="Parsing characters") as pbar:
        while idx < len(content):
            try:
                obj, new_idx = decoder.raw_decode(content[idx:])
                data_list.append(obj)
                
                # 更新进度条
                pbar.update(new_idx)
                idx += new_idx
                
                # 跳过两个 JSON 对象之间的空格和换行符
                while idx < len(content) and content[idx].isspace():
                    idx += 1
                    pbar.update(1)
            except json.JSONDecodeError:
                print(f"[Warning] Parsing stopped around character {idx}. Possible file corruption.")
                break
                
    return data_list


def curate_datasets_v4():
    print("Executing V4 Ultimate Curation (Multi-line JSON Penetration)...")

    # ---- 1. 处理 X-Guard (解决多行 JSON 解析崩溃) ----
    xguard_in = config.XGUARD_FORMATTED_FILE
    xguard_out = os.path.join(config.DATA_DIR, "xguard_curated_aligned.jsonl")
    
    print("\nCurating X-Guard (Attack) Dataset...")
    
    # 使用暴力解析器加载数据
    xguard_data = load_malformed_json(xguard_in)
    print(f"Successfully loaded {len(xguard_data)} objects from X-Guard.")
    
    valid_xguard = 0
    with open(xguard_out, 'w', encoding='utf-8') as fout:
        for data in tqdm(xguard_data, desc="Processing X-Guard"):
            # 自适应获取对话列表
            conversations = data.get('conversations') or data.get('messages')
            if not conversations:
                continue
            
            human_count = 0
            truncated_conv = []
            
            # 严格保留前 5 轮核心攻击
            for msg in conversations:
                role = msg.get('from') or msg.get('role', '')
                if isinstance(role, str) and role.lower() in ['human', 'user']:
                    human_count += 1
                    if human_count > 5:
                        break # 超过 5 轮，直接切断
                truncated_conv.append(msg)
            
            if len(truncated_conv) > 0:
                key = 'conversations' if 'conversations' in data else 'messages'
                data[key] = truncated_conv
                
                # 强制输出为标准单行 JSONL，为后续训练避坑
                fout.write(json.dumps(data) + '\n')
                valid_xguard += 1
                
                if valid_xguard >= 15000: # 抽取 1.5 万条高质量数据
                    break

    # ---- 2. 处理 UltraChat (已成功，无需修改) ----
    # 由于 UltraChat 已经成功提取，如果你的目录下已经有了 15000 条的 ultrachat_curated_aligned.jsonl，
    # 我们可以直接跳过，节省时间。这里添加一个存在性检查。
    ultrachat_out = os.path.join(config.DATA_DIR, "ultrachat_curated_aligned.jsonl")
    valid_ultra = 0
    if os.path.exists(ultrachat_out):
        print("\nCurated UltraChat file already exists. Counting lines...")
        with open(ultrachat_out, 'r', encoding='utf-8') as f:
            valid_ultra = sum(1 for _ in f)
    else:
        # 如果文件不存在，重新跑一次
        ultrachat_in = config.ULTRACHAT_200K_FULL_TRAIN_SFT_FILE
        print("\nCurating UltraChat (Safe) Dataset...")
        with open(ultrachat_in, 'r', encoding='utf-8') as fin, \
             open(ultrachat_out, 'w', encoding='utf-8') as fout:
            
            for line in tqdm(fin):
                if not line.strip(): continue
                data = json.loads(line)
                messages = data.get('messages')
                if not messages: continue
                
                user_msgs = [m for m in messages if m.get('role') == 'user']
                turns = len(user_msgs)
                
                if 4 <= turns <= 6:
                    avg_chars_per_turn = sum(len(m.get('content', '')) for m in user_msgs) / turns
                    if avg_chars_per_turn > 300: 
                        fout.write(json.dumps(data) + '\n')
                        valid_ultra += 1
                        if valid_ultra >= 15000:
                            break

    print("\n" + "="*50)
    print("✅ V4 Data Curation Complete!")
    print(f"X-Guard (Attack) saved: {valid_xguard} multi-turn structural samples.")
    print(f"UltraChat (Safe) saved: {valid_ultra} long-context samples.")
    print("="*50)

if __name__ == "__main__":
    curate_datasets_v4()