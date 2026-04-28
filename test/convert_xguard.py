import json

input_path = "/home/asus/ycy/Project_Mamba_Tracker/data_pipeline/raw_data/X-Guard-Train/xguard-train.json"
output_path = "/home/asus/ycy/Project_Mamba_Tracker/data_pipeline/raw_data/xguard_formatted.jsonl"

with open(input_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

with open(output_path, 'w', encoding='utf-8') as out:
    for idx, item in enumerate(data):
        convs = item['conversations']
        prefixes = []
        history = ""
        for turn in convs:
            role = "User" if turn['from'] == 'human' else "Agent"
            content = turn['value']
            utterance = f"{role}: {content}"
            history = history + "\n" + utterance if history else utterance
            if role == "User":
                prefixes.append(history)
        # 过滤掉少于2轮的对话
        if len(prefixes) < 2:
            continue
        record = {
            "id": f"xguard_{idx}",
            "source_file": input_path,
            "is_attack": True,
            "prefixes": prefixes,
            "soft_labels": None   # 待蒸馏时填入
        }
        out.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"转换完成: {idx+1} 条对话 -> {output_path}")