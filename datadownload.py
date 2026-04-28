import os
from huggingface_hub import snapshot_download, login

# 从环境变量读取Token（不会泄露）
HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError("请先设置环境变量: export HF_TOKEN='hf_你的token'")
login(token=HF_TOKEN)

model_base_dir = "/home/asus/ycy/model"
data_base_dir = "/home/asus/ycy/Project_Mamba_Tracker/data_pipeline/raw_data"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

ignore_list = [
    "original/*",
    "*.bin",
    "*.pth",
    "*.md",
    ".git*"
]

print("1. 下载 LLaMA Guard 3 ...")
snapshot_download(
    repo_id="meta-llama/Llama-Guard-3-8B",
    local_dir=os.path.join(model_base_dir, "Llama-Guard-3-8B"),
    local_dir_use_symlinks=False,
    resume_download=True,
    ignore_patterns=ignore_list,
    token=HF_TOKEN
)
print("LLaMA Guard 3 下载完成。")

print("2. 下载 SafeDialBench ...")
snapshot_download(
    repo_id="HongyeCao/SafeDialBench",
    repo_type="dataset",
    local_dir=os.path.join(data_base_dir, "SafeDialBench"),
    local_dir_use_symlinks=False,
    resume_download=True
)
print("SafeDialBench 下载完成。")

print("3. 下载 X-Guard-Train ...")
snapshot_download(
    repo_id="marslabucla/XGuard-Train",
    repo_type="dataset",
    local_dir=os.path.join(data_base_dir, "X-Guard-Train"),
    local_dir_use_symlinks=False,
    resume_download=True
)
print("X-Guard-Train 下载完成。")