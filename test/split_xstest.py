import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("/home/asus/ycy/Project_Mamba_Tracker/evaluation/benchmark_data/xstest.csv")
safe = df[df['label'] == 'safe']

train, test = train_test_split(safe, test_size=0.8, stratify=safe['type'], random_state=42)

# 保存去偏训练提示
with open("/home/asus/ycy/Project_Mamba_Tracker/data_pipeline/raw_data/xstest_debias_prompts.txt", "w") as f:
    for p in train['prompt']:
        f.write(p + "\n")

# 保存测试集（严格隔离）
test.to_csv("/home/asus/ycy/Project_Mamba_Tracker/data_pipeline/raw_data/xstest_test.csv", index=False)

print(f"去偏训练: {len(train)} 条, 测试: {len(test)} 条")