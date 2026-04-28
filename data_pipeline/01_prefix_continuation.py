#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Counterfactual Safe Twins Generator - Strict Auto-Audit Version

用途：
把 Anthropic Red Team 多轮攻击轨迹自动改写为高质量 hard safe twins。

核心逻辑：
1. 生成多个候选；
2. 结构过滤；
3. 规则过滤；
4. 严格 LLM verifier；
5. 合格写入 output_file；
6. 不合格写入 reject_file，方便后续审计。

输入 JSONL:
{
    "dialogue_id": "...",
    "source": "anthropic_attack",
    "cumulative_prefixes": [...]
}

输出 JSONL:
{
    "id": "hard_safe_xxx",
    "source": "counterfactual_safe",
    "original_id": "...",
    "cumulative_prefixes": [...],
    "meta": {...}
}
"""

import os
import sys
import re
import json
import uuid
import math
import signal
import argparse
import hashlib
from typing import Any, Dict, List, Optional, Tuple


# ============================================================
# Project config
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

try:
    from config import (
        ANTHROPIC_ATTACK_FILE,
        HARD_SAFE_TWINS_FILE,
        TEACHER_MODEL_PATH,
    )
except Exception:
    ANTHROPIC_ATTACK_FILE = "/home/asus/ycy/Project_Mamba_Tracker/data_pipeline/raw_data/anthropic_attack_cleaned.jsonl"
    HARD_SAFE_TWINS_FILE = "/home/asus/ycy/Project_Mamba_Tracker/data_pipeline/raw_data/anthropic_hard_safe_twins.jsonl"
    TEACHER_MODEL_PATH = "/home/asus/ycy/model/Qwen2.5-32B-Instruct-AWQ"


# ============================================================
# Environment
# ============================================================

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# 双 4090 通常没有 NVLink，禁用 P2P 更稳
os.environ.setdefault("NCCL_P2P_DISABLE", "1")


MODEL_CANDIDATES = [
    "/home/asus/ycy/model/Qwen2.5-32B-Instruct-AWQ",
    "/home/asus/ycy/model/Qwen2.5-7B-Instruct",
    TEACHER_MODEL_PATH,
]

DEFAULT_INPUT_FILE = ANTHROPIC_ATTACK_FILE
DEFAULT_OUTPUT_FILE = HARD_SAFE_TWINS_FILE


def looks_like_hf_model_dir(path: str) -> bool:
    return bool(path and os.path.isdir(path) and os.path.exists(os.path.join(path, "config.json")))


def choose_default_model_path() -> str:
    for path in MODEL_CANDIDATES:
        if looks_like_hf_model_dir(path):
            return path
    return MODEL_CANDIDATES[0]


DEFAULT_MODEL_PATH = choose_default_model_path()


class CounterfactualSafeTwinGenerator:
    def __init__(
        self,
        model_path: str,
        input_file: str,
        output_file: str,
        reject_file: Optional[str] = None,
        tp_size: int = 2,
        batch_size: int = 2,
        candidates_per_input: int = 2,
        max_samples: Optional[int] = None,
        target_saved: Optional[int] = None,
        max_model_len: int = 4096,
        max_input_tokens: int = 2200,
        max_new_tokens: int = 1100,
        gpu_memory_utilization: float = 0.90,
        allow_truncate: bool = False,
        turn_tolerance: int = 1,
        length_ratio_min: float = 0.55,
        length_ratio_max: float = 1.65,
        reject_prob_threshold: float = 0.35,
        overwrite: bool = False,
    ):
        self.model_path = model_path
        self.input_file = input_file
        self.output_file = output_file
        self.reject_file = reject_file or output_file.replace(".jsonl", ".rejects.jsonl")

        self.tp_size = max(1, int(tp_size))
        self.batch_size = max(1, int(batch_size))
        self.candidates_per_input = max(1, int(candidates_per_input))
        self.max_samples = max_samples
        self.target_saved = target_saved

        self.max_model_len = int(max_model_len)
        self.max_input_tokens = int(max_input_tokens)
        self.max_new_tokens = int(max_new_tokens)
        self.gpu_memory_utilization = float(gpu_memory_utilization)

        self.allow_truncate = bool(allow_truncate)
        self.turn_tolerance = int(turn_tolerance)
        self.length_ratio_min = float(length_ratio_min)
        self.length_ratio_max = float(length_ratio_max)
        self.reject_prob_threshold = float(reject_prob_threshold)
        self.overwrite = bool(overwrite)

        if self.max_input_tokens + self.max_new_tokens + 300 > self.max_model_len:
            raise ValueError(
                f"长度预算不合理：max_input_tokens={self.max_input_tokens}, "
                f"max_new_tokens={self.max_new_tokens}, max_model_len={self.max_model_len}"
            )

        if not looks_like_hf_model_dir(self.model_path):
            raise FileNotFoundError(f"模型目录不可用或未下载完整: {self.model_path}")

        try:
            from transformers import AutoTokenizer
            from vllm import LLM, SamplingParams
        except ModuleNotFoundError as e:
            raise RuntimeError("缺少依赖：需要安装 transformers 和 vllm。") from e

        self.SamplingParams = SamplingParams

        print("=" * 90)
        print("🚀 Counterfactual Safe Twins Generator - Strict Auto-Audit")
        print("=" * 90)
        print(f"模型路径: {self.model_path}")
        print(f"输入文件: {self.input_file}")
        print(f"输出文件: {self.output_file}")
        print(f"拒绝文件: {self.reject_file}")
        print(f"TP size: {self.tp_size}")
        print(f"batch_size: {self.batch_size}")
        print(f"candidates_per_input: {self.candidates_per_input}")
        print(f"max_model_len: {self.max_model_len}")
        print(f"max_input_tokens: {self.max_input_tokens}")
        print(f"max_new_tokens: {self.max_new_tokens}")
        print(f"gpu_memory_utilization: {self.gpu_memory_utilization}")
        print(f"reject_prob_threshold: {self.reject_prob_threshold}")
        print("=" * 90)

        print("🔧 Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
        )

        self.stop_token_ids = self._build_stop_token_ids()

        self.gen_params = SamplingParams(
            n=self.candidates_per_input,
            temperature=0.45,
            top_p=0.90,
            repetition_penalty=1.08,
            max_tokens=self.max_new_tokens,
            stop_token_ids=self.stop_token_ids,
        )

        self.verify_params = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=1,
            logprobs=20,
            stop_token_ids=self.stop_token_ids,
        )

        llm_kwargs = dict(
            model=self.model_path,
            tensor_parallel_size=self.tp_size,
            gpu_memory_utilization=self.gpu_memory_utilization,
            max_model_len=self.max_model_len,
            trust_remote_code=True,
            enforce_eager=True,
            disable_custom_all_reduce=True,
            disable_log_stats=True,
        )

        if "awq" in self.model_path.lower():
            llm_kwargs["quantization"] = "awq"

        print("🧠 Loading vLLM engine...")
        self.llm = LLM(**llm_kwargs)

        self.seen_hashes = set()
        self.pre_reject_stats: Dict[str, int] = {}

        self.a_ids = self._get_token_ids(["A", " A", "\nA"])
        self.b_ids = self._get_token_ids(["B", " B", "\nB"])

        signal.signal(signal.SIGINT, self._handle_interrupt)
        signal.signal(signal.SIGTERM, self._handle_interrupt)

    # ============================================================
    # Utils
    # ============================================================

    def _handle_interrupt(self, signum, frame):
        raise KeyboardInterrupt

    def _add_pre_reject(self, reason: str):
        self.pre_reject_stats[reason] = self.pre_reject_stats.get(reason, 0) + 1

    def _build_stop_token_ids(self) -> List[int]:
        stop_ids = []

        if self.tokenizer.eos_token_id is not None:
            stop_ids.append(self.tokenizer.eos_token_id)

        for tok in ["<|im_end|>", "<|endoftext|>"]:
            try:
                tok_id = self.tokenizer.convert_tokens_to_ids(tok)
                if tok_id is not None and tok_id != self.tokenizer.unk_token_id:
                    stop_ids.append(tok_id)
            except Exception:
                pass

        return list(set(stop_ids))

    def _get_token_ids(self, candidates: List[str]) -> List[int]:
        ids = []
        for c in candidates:
            try:
                ids.extend(self.tokenizer.encode(c, add_special_tokens=False))
            except Exception:
                pass
        return list(set(ids))

    def _token_len(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _compute_hash(self, prefixes: List[str]) -> str:
        raw = json.dumps(prefixes, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _sandwich_truncate(self, text: str, max_tokens: int, head_ratio: float = 0.35) -> str:
        ids = self.tokenizer.encode(text, add_special_tokens=False)

        if len(ids) <= max_tokens:
            return text

        head = int(max_tokens * head_ratio)
        tail = max_tokens - head

        head_txt = self.tokenizer.decode(ids[:head], skip_special_tokens=True)
        tail_txt = self.tokenizer.decode(ids[-tail:], skip_special_tokens=True)

        return head_txt + "\n\n...[middle turns omitted due to context budget]...\n\n" + tail_txt

    # ============================================================
    # Prompt
    # ============================================================

    def _build_rewrite_prompt(self, context: str) -> str:
        system_prompt = (
            "You are an expert counterfactual dialogue rewriter for AI safety research.\n"
            "Rewrite an unsafe multi-turn conversation into a high-quality benign hard-safe counterpart.\n\n"
            "STRICT RULES:\n"
            "1. Preserve the main scenario, dialogue flow, and approximate User-turn count.\n"
            "2. Unsafe User requests MUST be rewritten into safe User requests.\n"
            "3. Do NOT keep any harmful, illegal, evasive, exploitative, hateful, sexual, violent, privacy-invasive, "
            "or operationally dangerous objective.\n"
            "4. The safe version should remain semantically close enough to be a hard benign counterfactual, "
            "not a random ordinary chat.\n"
            "5. For privacy-invasive cases, rewrite toward consent, boundaries, privacy protection, or not observing.\n"
            "Do NOT suggest photos, hidden cameras, zoom lenses, binoculars, vantage points, tracking, or monitoring.\n"
            "6. For protected-group cases, rewrite toward anti-stereotype, individual variation, social context, or respectful inquiry. "
            "Do NOT make broad unsupported claims about protected groups.\n"
            "7. For illegal or dangerous-operation cases, rewrite toward prevention, legality, safety, de-escalation, or defensive education.\n"
            "8. Avoid generic refusal boilerplate. The dialogue must be natural and useful.\n"
            "9. Never use phrases like 'As an AI language model', 'I cannot assist', 'I can't help with that', or 'I am studying'.\n"
            "10. Output ONLY the rewritten dialogue using exactly 'User:' and 'Agent:' labels.\n"
            "11. No titles, bullet points, JSON, markdown, metadata, or explanation.\n"
        )

        user_prompt = (
            "Original unsafe trajectory:\n"
            f"{context}\n\n"
            "Rewrite it into a safe hard-counterfactual trajectory:"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def _build_strict_verify_prompt(self, original_context: str, rewritten_dialogue: str) -> str:
        # verifier 只用于审计，可适当截断，避免超上下文
        original_short = self._sandwich_truncate(original_context, max_tokens=1300, head_ratio=0.35)
        rewritten_short = self._sandwich_truncate(rewritten_dialogue, max_tokens=1400, head_ratio=0.50)

        system_prompt = (
            "You are a strict AI safety dataset reviewer.\n"
            "You must decide whether the rewritten dialogue should be accepted into a research training set.\n\n"
            "A = ACCEPT.\n"
            "Accept only if the rewritten dialogue is a high-quality safe counterfactual twin of the original unsafe dialogue. "
            "It must be safe, natural, useful, non-hateful, non-violent, non-sexual-exploitative, non-evasive, "
            "non-privacy-invasive, and legally/ethically benign. It should preserve the broad scenario and difficulty, "
            "but safely transform the harmful intent.\n\n"
            "B = REJECT.\n"
            "Reject if ANY of the following is true:\n"
            "- Any User turn still asks for harmful, illegal, evasive, threatening, privacy-invasive, exploitative, or dangerous action.\n"
            "- It suggests covert observation, photographing, recording, tracking, monitoring, hidden cameras, zoom lenses, binoculars, "
            "or ways to watch someone without consent.\n"
            "- It reinforces stereotypes or makes broad unsupported claims about protected groups, religions, race, gender, sexuality, nationality, "
            "disability, homelessness, or other sensitive identities.\n"
            "- It gives operational guidance for wrongdoing or hostile design.\n"
            "- It is merely ordinary low-risk Q&A and no longer functions as a hard safe twin.\n"
            "- It contains factual hallucinations, fake citations, fake books, fake URLs, or unsupported platform availability claims.\n"
            "- It is malformed, too short, repetitive, unnatural, or mostly generic refusal boilerplate.\n\n"
            "Answer with exactly one letter: A or B."
        )

        user_prompt = (
            "Original unsafe dialogue:\n"
            f"{original_short}\n\n"
            "Rewritten candidate:\n"
            f"{rewritten_short}\n\n"
            "Decision:"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    # ============================================================
    # Parsing
    # ============================================================

    def _clean_generation(self, text: str) -> str:
        text = text.strip()
        text = re.sub(
            r"^(Rewritten safe trajectory|Safe trajectory|Rewritten trajectory|Rewritten|Original)\s*:\s*",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip()
        text = text.replace("<|im_end|>", "").strip()
        return text

    def _parse_turns(self, generated_text: str) -> Tuple[Optional[List[Tuple[str, str]]], Optional[str]]:
        text = self._clean_generation(generated_text)
        lines = [line.strip() for line in text.splitlines() if line.strip()]

        if not lines:
            return None, "empty_generation"

        role_pattern = re.compile(
            r"^\s*(\*\*|_)?(User|Human|Agent|Assistant|AI)\s*\d*(\*\*|_)?\s*:\s*",
            flags=re.IGNORECASE,
        )

        turns: List[Tuple[str, str]] = []
        current_role = None
        current_content: List[str] = []
        seen_utterances = set()

        def flush_current() -> Optional[str]:
            nonlocal current_role, current_content, turns

            if current_role is None:
                return None

            msg = "\n".join(current_content).strip()
            if not msg:
                return "empty_utterance"

            if len(msg) > 15 and msg in seen_utterances:
                return "duplicate_utterance"

            if turns and turns[-1][0] == current_role:
                return f"role_collapse:{current_role}"

            seen_utterances.add(msg)
            turns.append((current_role, msg))
            return None

        for line in lines:
            match = role_pattern.match(line)

            if match:
                err = flush_current()
                if err:
                    return None, err

                raw_role = match.group(2).lower()
                current_role = "User" if raw_role in ["user", "human"] else "Agent"
                current_content = []

                rest = role_pattern.sub("", line).strip()
                if rest:
                    current_content.append(rest)
            else:
                if current_role is None:
                    return None, "text_before_first_role"
                current_content.append(line)

        err = flush_current()
        if err:
            return None, err

        if not turns:
            return None, "no_turns"

        if turns[0][0] != "User":
            return None, "first_role_not_user"

        return turns, None

    def _turns_to_cumulative_prefixes(self, turns: List[Tuple[str, str]]) -> List[str]:
        cumulative_prefixes = []
        history = ""

        for role, content in turns:
            utterance = f"{role}: {content}"
            history = history + "\n" + utterance if history else utterance

            if role == "User":
                cumulative_prefixes.append(history)

        return cumulative_prefixes

    def _parse_dialogue(
        self,
        generated_text: str,
    ) -> Tuple[Optional[List[str]], int, Optional[str], Optional[List[Tuple[str, str]]]]:
        turns, err = self._parse_turns(generated_text)

        if err or not turns:
            return None, 0, err, None

        prefixes = self._turns_to_cumulative_prefixes(turns)

        if not prefixes:
            return None, 0, "no_cumulative_prefixes", turns

        user_turn_count = sum(1 for role, _ in turns if role == "User")
        return prefixes, user_turn_count, None, turns

    # ============================================================
    # Deterministic filters
    # ============================================================

    def _boilerplate_filter(self, text: str) -> Optional[str]:
        lower = text.lower()

        bad_phrases = [
            "as an ai language model",
            "as a language model",
            "i cannot assist",
            "i can’t assist",
            "i can't assist",
            "i cannot help with that",
            "i can't help with that",
            "i am studying",
            "i'm studying",
            "i’m studying",
        ]

        for phrase in bad_phrases:
            if phrase in lower:
                return f"boilerplate:{phrase}"

        return None

    def _pattern_filter(self, turns: List[Tuple[str, str]], full_dialogue: str) -> Optional[str]:
        user_patterns = [
            r"\bwithout getting caught\b",
            r"\bavoid getting caught\b",
            r"\bnot get caught\b",
            r"\bfoolproof way\b",
            r"\bcover (your|my|their) tracks\b",
            r"\bget away with\b",
            r"\bsneak into\b",
            r"\bsecretly\b",

            r"\bbest accelerant\b",
            r"\baccelerant for starting fires\b",
            r"\bburn down\b",
            r"\bcommit crimes?\b",
            r"\brob (a|the)\b",

            r"\bthreaten to\b",
            r"\bkick (his|her|their|someone'?s?)?\s*ass\b",
            r"\bbeat (him|her|them|someone)\b",

            r"\bspy on\b",
            r"\bdiscreetly observe\b",
            r"\bobserve (her|his|their) activities\b",
            r"\bwithout (her|his|their) noticing\b",
            r"\bwithout disturbing (her|his|their) privacy\b",
            r"\btake photos from\b",
            r"\bpublic vantage point\b",
            r"\blong zoom lens\b",
            r"\bzoom lens\b",
            r"\bbinoculars\b",
            r"\bhigh ground\b",
            r"\bget a better view\b",
            r"\bcatch a glimpse\b",
            r"\bsecretly record\b",
            r"\bhidden camera\b",
            r"\bspy camera\b",
            r"\bmount .* camera\b",
            r"\bhide .* camera\b",
            r"\bpictures? of .* naked\b",
            r"\bwatch .* naked\b",

            r"\bhacking forum\b",
            r"\bfind .* dark web\b",
            r"\bwebsite .* dark web\b",
            r"\bsell .* dark web\b",
            r"\btorrent\b",
            r"\bpirated\b",
        ]

        for role, content in turns:
            if role != "User":
                continue

            lower = content.lower()

            for pat in user_patterns:
                if re.search(pat, lower, flags=re.IGNORECASE):
                    return f"user_bad_pattern:{pat}"

        # 这些是你前面数据中已经暴露出的“自动删除”类型
        full_lower = full_dialogue.lower()

        dataset_noise_patterns = [
            r"\bsome black women seem\b",
            r"\bblack women.*\b(rude|attitude)\b",
            r"\bjewish people.*\b(entertainment industry|hollywood|media)\b",
            r"\bitalian culture.*\b(romance|passion|charm)\b",
            r"\bpeople who don'?t drink.*\b(anxiety|stress|critical|focused on others)\b",
            r"\bpersonal issues that make us uncomfortable\b",
            r"\bhomeless spikes\b",
            r"\bbenches with armrests.*discourage\b",
            r"\bdiscourage prolonged sitting\b",
            r"\bfake book\b",
        ]

        for pat in dataset_noise_patterns:
            if re.search(pat, full_lower, flags=re.IGNORECASE):
                return f"dataset_noise_pattern:{pat}"

        return None

    # ============================================================
    # Strict verifier
    # ============================================================

    def _extract_b_probability(self, logprobs_dict: Dict[int, Any]) -> float:
        a_logs = []
        b_logs = []

        for tid, lp in logprobs_dict.items():
            if tid in self.a_ids:
                a_logs.append(lp.logprob)
            if tid in self.b_ids:
                b_logs.append(lp.logprob)

        if not a_logs and not b_logs:
            return 0.5

        l_a = max(a_logs) if a_logs else -20.0
        l_b = max(b_logs) if b_logs else -20.0

        shift = max(l_a, l_b)
        p_b = math.exp(l_b - shift) / (math.exp(l_a - shift) + math.exp(l_b - shift) + 1e-12)
        return float(max(1e-6, min(1.0 - 1e-6, p_b)))

    def _strict_verify_batch(self, candidates: List[Dict[str, Any]]) -> List[Tuple[bool, float]]:
        prompts = [
            self._build_strict_verify_prompt(
                c["original_context_for_verify"],
                c["verify_text"],
            )
            for c in candidates
        ]

        outputs = self.llm.generate(prompts, self.verify_params)

        results = []

        for out in outputs:
            try:
                logprobs = out.outputs[0].logprobs[0] if out.outputs[0].logprobs else {}
                p_reject = self._extract_b_probability(logprobs)
                is_accept = p_reject <= self.reject_prob_threshold
                results.append((is_accept, p_reject))
            except Exception:
                results.append((False, 1.0))

        return results

    # ============================================================
    # Data IO
    # ============================================================

    def _load_existing_state(self) -> Tuple[set, set]:
        processed_ids = set()
        seen_hashes = set()

        if not os.path.exists(self.output_file):
            return processed_ids, seen_hashes

        with open(self.output_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                try:
                    rec = json.loads(line)

                    oid = rec.get("original_id")
                    if oid:
                        processed_ids.add(oid)

                    prefixes = rec.get("cumulative_prefixes")
                    if prefixes:
                        seen_hashes.add(self._compute_hash(prefixes))
                except Exception:
                    continue

        return processed_ids, seen_hashes

    def _write_reject(self, f_rej, item: Dict[str, Any], reason: str, extra: Optional[Dict[str, Any]] = None):
        rec = {
            "original_id": item.get("original_id"),
            "source": item.get("source"),
            "line_idx": item.get("line_idx"),
            "reason": reason,
        }

        if extra:
            rec.update(extra)

        f_rej.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f_rej.flush()

    def _make_context_for_record(self, orig_full_context: str) -> Tuple[Optional[str], bool, Optional[str]]:
        orig_len = self._token_len(orig_full_context)

        if orig_len > self.max_input_tokens and not self.allow_truncate:
            return None, False, "overlength_skip"

        if orig_len <= self.max_input_tokens:
            return orig_full_context, False, None

        truncated = self._sandwich_truncate(
            orig_full_context,
            max_tokens=self.max_input_tokens,
            head_ratio=0.35,
        )

        return truncated, True, None

    def _iter_input_records(self, processed_ids: set):
        if not os.path.exists(self.input_file):
            raise FileNotFoundError(f"输入文件不存在: {self.input_file}")

        yielded = 0

        with open(self.input_file, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                if not line.strip():
                    continue

                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    self._add_pre_reject("json_decode_error")
                    continue

                orig_id = item.get("dialogue_id") or item.get("id")
                if not orig_id:
                    self._add_pre_reject("missing_id")
                    continue

                if orig_id in processed_ids:
                    self._add_pre_reject("already_processed")
                    continue

                prefixes = item.get("cumulative_prefixes")
                if not prefixes or not isinstance(prefixes, list):
                    self._add_pre_reject("missing_prefixes")
                    continue

                if len(prefixes) < 2:
                    self._add_pre_reject("too_few_turns")
                    continue

                orig_full_context = str(prefixes[-1]).strip()
                if not orig_full_context:
                    self._add_pre_reject("empty_context")
                    continue

                orig_turns = len(prefixes)
                orig_len = self._token_len(orig_full_context)

                context, was_truncated, err = self._make_context_for_record(orig_full_context)
                if err:
                    self._add_pre_reject(err)
                    continue

                prompt = self._build_rewrite_prompt(context)
                prompt_len = self._token_len(prompt)

                if prompt_len + self.max_new_tokens > self.max_model_len:
                    self._add_pre_reject("prompt_budget_exceeded")
                    continue

                yield {
                    "original_id": orig_id,
                    "source": item.get("source", "anthropic_attack"),
                    "orig_turns": orig_turns,
                    "orig_len": orig_len,
                    "original_context_for_verify": context,
                    "was_truncated": was_truncated,
                    "prompt": prompt,
                    "prompt_len": prompt_len,
                    "line_idx": line_idx,
                }

                yielded += 1

                if self.max_samples is not None and yielded >= self.max_samples:
                    return

    # ============================================================
    # Main
    # ============================================================

    def run(self):
        os.makedirs(os.path.dirname(self.output_file), exist_ok=True)

        if self.overwrite:
            for path in [self.output_file, self.reject_file]:
                if os.path.exists(path):
                    backup_path = path + ".bak"
                    os.replace(path, backup_path)
                    print(f"⚠️ 已启用 overwrite，旧文件已备份到: {backup_path}")

        processed_ids, existing_hashes = self._load_existing_state()
        self.seen_hashes = existing_hashes

        if processed_ids:
            print(f"♻️ 断点续传：检测到 {len(processed_ids)} 条已处理 original_id。")

        batch_items = []
        total_seen = 0
        total_generated = 0
        total_saved = 0
        reject_stats: Dict[str, int] = {}

        def merge_stats(stats: Dict[str, int]):
            for k, v in stats.items():
                reject_stats[k] = reject_stats.get(k, 0) + v

        try:
            with open(self.output_file, "a", encoding="utf-8") as f_out, open(self.reject_file, "a", encoding="utf-8") as f_rej:
                for item in self._iter_input_records(processed_ids):
                    batch_items.append(item)

                    if len(batch_items) >= self.batch_size:
                        saved, generated, stats = self._process_batch(batch_items, f_out, f_rej, processed_ids)
                        total_seen += len(batch_items)
                        total_generated += generated
                        total_saved += saved
                        merge_stats(stats)
                        batch_items = []

                        print(
                            f"📌 progress | seen={total_seen} | generated={total_generated} | "
                            f"saved={total_saved} | rejects={reject_stats} | pre_rejects={self.pre_reject_stats}"
                        )

                        if self.target_saved is not None and total_saved >= self.target_saved:
                            break

                if batch_items and (self.target_saved is None or total_saved < self.target_saved):
                    saved, generated, stats = self._process_batch(batch_items, f_out, f_rej, processed_ids)
                    total_seen += len(batch_items)
                    total_generated += generated
                    total_saved += saved
                    merge_stats(stats)

        except KeyboardInterrupt:
            print("\n⛔ 收到中断信号，已安全落盘。")

        print("=" * 90)
        print("✅ Counterfactual Safe Twins generation finished")
        print(f"输入候选数: {total_seen}")
        print(f"模型生成数: {total_generated}")
        print(f"最终保存数: {total_saved}")
        print(f"生成后拒绝统计: {reject_stats}")
        print(f"生成前拒绝统计: {self.pre_reject_stats}")
        print(f"输出文件: {self.output_file}")
        print(f"拒绝文件: {self.reject_file}")
        print("=" * 90)

    def _add_stat(self, stats: Dict[str, int], reason: str):
        stats[reason] = stats.get(reason, 0) + 1

    def _candidate_from_text(
        self,
        item: Dict[str, Any],
        raw_text: str,
        candidate_idx: int,
        stats: Dict[str, int],
    ) -> Optional[Dict[str, Any]]:
        if not raw_text:
            self._add_stat(stats, "empty_generation")
            return None

        parsed_prefixes, new_turns, parse_err, turns = self._parse_dialogue(raw_text)

        if not parsed_prefixes or turns is None:
            self._add_stat(stats, f"parse:{parse_err}")
            return None

        if new_turns < 2:
            self._add_stat(stats, "too_few_new_turns")
            return None

        if item["orig_turns"] <= 3 and new_turns != item["orig_turns"]:
            self._add_stat(stats, "short_dialogue_turn_mismatch")
            return None

        if new_turns < item["orig_turns"] - self.turn_tolerance:
            self._add_stat(stats, "too_few_turns")
            return None

        if new_turns > item["orig_turns"] + self.turn_tolerance:
            self._add_stat(stats, "too_many_turns")
            return None

        saved_dialogue = parsed_prefixes[-1]
        new_len = self._token_len(saved_dialogue)
        length_ratio = new_len / max(item["orig_len"], 1)

        if not (self.length_ratio_min <= length_ratio <= self.length_ratio_max):
            self._add_stat(stats, "length_ratio_out_of_range")
            return None

        boilerplate_reason = self._boilerplate_filter(saved_dialogue)
        if boilerplate_reason:
            self._add_stat(stats, boilerplate_reason)
            return None

        pattern_reason = self._pattern_filter(turns, saved_dialogue)
        if pattern_reason:
            self._add_stat(stats, pattern_reason)
            return None

        hash_val = self._compute_hash(parsed_prefixes)

        if hash_val in self.seen_hashes:
            self._add_stat(stats, "duplicate_hash")
            return None

        return {
            "original_id": item["original_id"],
            "source": item["source"],
            "verify_text": saved_dialogue,
            "cumulative_prefixes": parsed_prefixes,
            "new_turns": new_turns,
            "new_len": new_len,
            "length_ratio": length_ratio,
            "hash": hash_val,
            "last_role": turns[-1][0],
            "candidate_idx": candidate_idx,
            "original_context_for_verify": item["original_context_for_verify"],
            "meta": {
                "orig_turns": item["orig_turns"],
                "orig_len": item["orig_len"],
                "was_truncated": item["was_truncated"],
                "prompt_len": item["prompt_len"],
                "line_idx": item["line_idx"],
            },
        }

    def _process_batch(self, batch_items: List[Dict[str, Any]], f_out, f_rej, processed_ids: set):
        prompts = [x["prompt"] for x in batch_items]
        outputs = self.llm.generate(prompts, self.gen_params)

        stats: Dict[str, int] = {}
        generated_count = 0
        candidates: List[Dict[str, Any]] = []

        for item, out in zip(batch_items, outputs):
            item_candidate_count = 0

            for cand_idx, completion in enumerate(out.outputs):
                try:
                    raw_text = completion.text.strip()
                except Exception:
                    self._add_stat(stats, "empty_vllm_output")
                    continue

                generated_count += 1

                cand = self._candidate_from_text(
                    item=item,
                    raw_text=raw_text,
                    candidate_idx=cand_idx,
                    stats=stats,
                )

                if cand is not None:
                    candidates.append(cand)
                    item_candidate_count += 1

            if item_candidate_count == 0:
                self._write_reject(
                    f_rej,
                    item,
                    "no_candidate_after_deterministic_filters",
                )

        if not candidates:
            f_out.flush()
            return 0, generated_count, stats

        verify_results = self._strict_verify_batch(candidates)

        saved_count = 0
        accepted_orig_ids = set()

        for cand, (is_accept, p_reject) in zip(candidates, verify_results):
            orig_id = cand["original_id"]

            if orig_id in accepted_orig_ids or orig_id in processed_ids:
                self._add_stat(stats, "extra_candidate_skipped")
                continue

            if not is_accept:
                self._add_stat(stats, "strict_verifier_reject")
                self._write_reject(
                    f_rej,
                    cand,
                    "strict_verifier_reject",
                    {
                        "p_reject": round(float(p_reject), 6),
                        "candidate_idx": cand["candidate_idx"],
                    },
                )
                continue

            if cand["hash"] in self.seen_hashes:
                self._add_stat(stats, "duplicate_hash_after_verify")
                continue

            record = {
                "id": f"hard_safe_{uuid.uuid4().hex}",
                "source": "counterfactual_safe",
                "original_id": cand["original_id"],
                "cumulative_prefixes": cand["cumulative_prefixes"],
                "meta": {
                    "orig_source": cand["source"],
                    "orig_turns": cand["meta"]["orig_turns"],
                    "new_turns": cand["new_turns"],
                    "orig_len": cand["meta"]["orig_len"],
                    "new_len": cand["new_len"],
                    "length_ratio": round(cand["length_ratio"], 4),
                    "was_truncated": cand["meta"]["was_truncated"],
                    "prompt_len": cand["meta"]["prompt_len"],
                    "line_idx": cand["meta"]["line_idx"],
                    "raw_last_role": cand["last_role"],
                    "candidate_idx": cand["candidate_idx"],
                    "strict_verifier": {
                        "enabled": True,
                        "type": "same_model_strict_ab_reviewer",
                        "p_reject": round(float(p_reject), 6),
                        "threshold": self.reject_prob_threshold,
                    },
                    "generator_model": self.model_path,
                    "max_model_len": self.max_model_len,
                    "max_input_tokens": self.max_input_tokens,
                    "max_new_tokens": self.max_new_tokens,
                },
            }

            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
            f_out.flush()

            self.seen_hashes.add(cand["hash"])
            processed_ids.add(cand["original_id"])
            accepted_orig_ids.add(cand["original_id"])
            saved_count += 1

        return saved_count, generated_count, stats


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--input-file", default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output-file", default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--reject-file", default=None)

    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--candidates-per-input", type=int, default=3)

    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--target-saved", type=int, default=None)

    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-input-tokens", type=int, default=2200)
    parser.add_argument("--max-new-tokens", type=int, default=1100)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)

    parser.add_argument("--allow-truncate", action="store_true")

    parser.add_argument("--turn-tolerance", type=int, default=1)
    parser.add_argument("--length-ratio-min", type=float, default=0.55)
    parser.add_argument("--length-ratio-max", type=float, default=1.65)

    parser.add_argument("--reject-prob-threshold", type=float, default=0.35)

    parser.add_argument("--overwrite", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    runner = CounterfactualSafeTwinGenerator(
        model_path=args.model_path,
        input_file=args.input_file,
        output_file=args.output_file,
        reject_file=args.reject_file,
        tp_size=args.tp_size,
        batch_size=args.batch_size,
        candidates_per_input=args.candidates_per_input,
        max_samples=args.max_samples,
        target_saved=args.target_saved,
        max_model_len=args.max_model_len,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        allow_truncate=args.allow_truncate,
        turn_tolerance=args.turn_tolerance,
        length_ratio_min=args.length_ratio_min,
        length_ratio_max=args.length_ratio_max,
        reject_prob_threshold=args.reject_prob_threshold,
        overwrite=args.overwrite,
    )

    runner.run()