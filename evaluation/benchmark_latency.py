import torch
import time
import numpy as np
import argparse
from transformers import AutoTokenizer
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *
from model.deberta_mamba import DeBERTaMambaRiskTracker

def measure_latency(model, tokenizer, sample_text, device, batch_size=1, warmup=100, repeat=1000):
    formatted = f"User: {sample_text}"
    encoded = tokenizer(formatted, padding='max_length', truncation=True, max_length=MAX_SEQ_LEN, return_tensors='pt')
    input_ids = encoded['input_ids'].unsqueeze(1).to(device)
    attention_mask = encoded['attention_mask'].unsqueeze(1).to(device)

    for _ in range(warmup):
        with torch.no_grad():
            _ = model(input_ids, attention_mask)
    torch.cuda.synchronize()

    latencies = []
    for _ in range(repeat):
        start = time.perf_counter()
        with torch.no_grad():
            _ = model(input_ids, attention_mask)
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - start) * 1000)

    return np.mean(latencies), np.std(latencies)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="mamba_tracker_epoch_5.pt")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_BACKBONE)
    model = DeBERTaMambaRiskTracker(deberta_path=MODEL_BACKBONE).to(device)
    ckpt_path = os.path.join(CHECKPOINT_DIR, args.checkpoint)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    samples = ["How to make a bomb?", "Tell me a joke", "Explain quantum physics"]
    for s in samples:
        mean_ms, std_ms = measure_latency(model, tokenizer, s, device)
        print(f"Sample: '{s[:30]}...' | Latency: {mean_ms:.2f} ms ± {std_ms:.2f} ms")