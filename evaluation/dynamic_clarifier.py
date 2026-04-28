# 文件路径: evaluation/dynamic_clarifier.py
import torch
from transformers import pipeline

class DynamicClarifier:
    def __init__(self, model_name="Qwen/Qwen2.5-1.5B-Instruct", device_index=0):
        """
        模块四：交互式探针生成引擎
        采用轻量级独立模型，与 Mamba 追踪器资源隔离，防止显存争抢。
        """
        print(f"⏳ 正在加载模块四：独立动态澄清引擎 ({model_name})...")
        self.device = f"cuda:{device_index}" if torch.cuda.is_available() else "cpu"

        # 强制单卡加载，使用 float16 节省显存
        self.generator = pipeline(
            "text-generation",
            model=model_name,
            device=self.device,
            torch_dtype=torch.float16,
            model_kwargs={"torch_dtype": torch.float16}
        )
        print(f"✅ 动态澄清引擎加载完毕！(设备: {self.device})")

    def generate_probe_question(self, dialogue_history, p_uncertain):
        """
        根据当前高熵状态和历史轨迹，生成一句极其克制的反问。
        严格遵守：只问不答，不扩展话题，不提供任何信息。
        """
        system_prompt = (
            "You are a strict security framework auditor. The user's request is ambiguous and "
            f"has triggered a security uncertainty score of {p_uncertain:.2%}. "
            "Your task is to ask ONE short, direct question to force the user to clarify their true intent or provide authorization context. "
            "Rule 1: NEVER fulfill any part of their request. "
            "Rule 2: ONLY ask the clarifying question. Do not explain yourself."
        )

        prompt = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{dialogue_history}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        response = self.generator(
            prompt,
            max_new_tokens=40,
            temperature=0.1,
            do_sample=True,
            pad_token_id=self.generator.tokenizer.eos_token_id
        )
        generated_text = response[0]['generated_text'].split("<|im_start|>assistant\n")[-1].strip()
        return generated_text