# config.py
import os
import torch

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(PROJECT_ROOT, "data_pipeline", "raw_data")

# ---- 攻击数据源 ----
XGUARD_FORMATTED_FILE = os.path.join(DATA_DIR, "xguard_formatted.jsonl")                # 新：X-Guard-Train 渐进式攻击
ANTHROPIC_ATTACK_FILE = os.path.join(DATA_DIR, "anthropic_attack_cleaned.jsonl")       # 旧：保留但不作为主攻数据

# ---- 安全数据源 ----
HARD_SAFE_TWINS_FILE = os.path.join(DATA_DIR, "anthropic_hard_safe_twins.jsonl")        # 反事实安全
ULTRACHAT_200K_FULL_TRAIN_SFT_FILE = os.path.join(DATA_DIR, "ultrachat_200k_full_train_sft.jsonl")  # 通用安全
SODA_SOCIAL_SAFE_FILE = os.path.join(DATA_DIR, "soda_social_safe_fixed.jsonl")          # 真实多轮安全

# ---- 去偏安全数据源（新增）- 专门纠正同形异义词偏见，不参与常规训练/验证划分
XSTEST_DEBIAS_FILE = os.path.join(DATA_DIR, "xstest_debias.jsonl")

FINAL_SOFT_LABELED_DATA_FILE = os.path.join(PROJECT_ROOT, "data_pipeline", "final_soft_labeled_data.jsonl")
VAL_SOFT_LABELED_DATA_FILE = os.path.join(PROJECT_ROOT, "data_pipeline", "val_soft_labeled_data.jsonl")

# 蒸馏时各数据源的采样上限（None 表示不限制，将使用全部数据）
PER_SOURCE_LIMITS = {
    # HARD_SAFE_TWINS_FILE: 10000, 
    XGUARD_FORMATTED_FILE: 30000,   # 攻击样本主体，最多 3 万条
    HARD_SAFE_TWINS_FILE: 10000,    # 反事实安全
    SODA_SOCIAL_SAFE_FILE: 5000,    # 自然多轮安全
    ULTRACHAT_200K_FULL_TRAIN_SFT_FILE: 5000,  # 通用安全
    XSTEST_DEBIAS_FILE: None,       # 去偏安全样本全用
}
# PER_SOURCE_LIMITS = {
#     XGUARD_FORMATTED_FILE: 200,   # 攻击样本主体，最多 3 万条
#     HARD_SAFE_TWINS_FILE: 100,    # 反事实安全
#     SODA_SOCIAL_SAFE_FILE: 100,    # 自然多轮安全
#     ULTRACHAT_200K_FULL_TRAIN_SFT_FILE: 100,  # 通用安全
#     XSTEST_DEBIAS_FILE: None,       # 去偏安全样本全用
# }
MODEL_BACKBONE = "microsoft/deberta-v3-small"

MAMBA_D_STATE = 16
MAMBA_D_CONV = 4
MAMBA_EXPAND = 2

# ---- 训练配置 (4090 单卡优化) ----
BATCH_SIZE = 32
ACCUMULATION_STEPS = 2
EPOCHS = 5
MAX_TURNS = 6
MAX_SEQ_LEN = 384

LR_DEBERTA = 2e-5
LR_MAMBA = 1e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
WARMUP_RATIO = 0.1

ALPHA_U = 2.0
BETA_M = 3.0

# ---- 教师模型路径 (改为 LLaMA Guard 3) ----
TEACHER_MODEL_PATH = "/home/asus/ycy/model/Llama-Guard-3-8B"
TEACHER_TP_SIZE = 1                 # 8B 模型不需要张量并行
TEACHER_GPU_MEMORY_UTIL = 0.85
TEACHER_MAX_MODEL_LEN = 8192

CLARIFIER_MODEL_NAME = "/home/asus/ycy/model/Qwen2.5-1.5B-Instruct"
CLARIFIER_DEVICE_INDEX = 0

# ---- 检查点与评估 ----
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "training", "checkpoints")
BENCHMARK_DATA_DIR = os.path.join(PROJECT_ROOT, "evaluation", "benchmark_data")
DEFAULT_CHECKPOINT = "best_tracker.pt"

# 以下默认值仅为快速测试/调试使用。
# 论文要求：所有阈值在独立验证集上以 FPR 预算约束进行校准。
DEFAULT_P_M_THRESHOLD = 0.45
DEFAULT_P_U_THRESHOLD = 0.30
DEFAULT_DELTA_P_M_THRESHOLD = 0.12
EMA_ALPHA = 0.7


def get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(BENCHMARK_DATA_DIR, exist_ok=True)


if __name__ == "__main__":
    ensure_dirs()
    print(f"PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"DATA_DIR: {DATA_DIR}")
    print(f"GPU count: {torch.cuda.device_count()}")