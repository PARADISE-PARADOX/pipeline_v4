#!/usr/bin/env python3
"""
Pipeline v4 小样本多模态数据质量评估

目标：
- 使用 LLM-as-a-Judge 对小样本进行质量评估
- 严格归一化所有指标到 [0, 1]
- 输出"什么样的数据更好"的可解释结论

推荐用途：
- 验证 test_100_images.py 生成的测试数据质量
- 在小样本上比较不同生成策略的质量差异
- 挑出高质量样本作为种子集
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

import requests


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── 默认路径（相对于项目根目录）──
DEFAULT_DATASET = str(PROJECT_ROOT / "pipeline_v4" / "output" / "test_100" / "final_combined_dataset.json")
DEFAULT_REPORT = str(PROJECT_ROOT / "pipeline_v4" / "output" / "test_100" / "quality_report.json")
DEFAULT_MODEL_URL = "http://localhost:8000"
DEFAULT_SPLIT_PREFIX = str(PROJECT_ROOT / "pipeline_v4" / "output" / "test_100" / "quality")
DEFAULT_TOPK_OUTPUT = str(PROJECT_ROOT / "pipeline_v4" / "output" / "test_100" / "high_quality_dataset.json")
DEFAULT_MODEL_NAME = "Qwen/Qwen3-VL-30B-A3B-Instruct-FP8"

MODEL_CONFIG_PATH = str(PROJECT_ROOT / "config" / "model_config.json")
VLLM_PROCESS = None
VLLM_LOG_FILE = None


def load_model_config() -> Dict[str, Any]:
    with open(MODEL_CONFIG_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def save_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    import csv

    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write("")
        return

    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def check_vllm_service(model_url: str = DEFAULT_MODEL_URL) -> bool:
    try:
        request = urllib.request.Request(f"{model_url.rstrip('/')}/v1/models", method="GET")
        with urllib.request.urlopen(request, timeout=3) as response:
            return response.status == 200
    except Exception:
        return False


def start_vllm() -> bool:
    global VLLM_PROCESS, VLLM_LOG_FILE

    model_config = load_model_config()
    model_path = model_config["model_path"]
    model_name = model_config.get("model_name", DEFAULT_MODEL_NAME)
    target_gpus = str(model_config.get("cuda_visible_devices", "0"))
    gpu_count = len(target_gpus.split(","))

    print(f"启动vLLM服务: {model_name}")
    print(f"模型路径: {model_path}")
    print(f"CUDA_VISIBLE_DEVICES: {target_gpus}")
    print(f"Tensor Parallel Size: {gpu_count}")

    vllm_python = "/opt/conda/envs/vllm/bin/python"
    cmd = [
        vllm_python,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_path,
        "--dtype",
        "auto",
        "--max-model-len",
        "16384",
        "--port",
        "8000",
        "--served-model-name",
        model_name,
    ]

    if gpu_count > 1:
        cmd.extend(["--tensor-parallel-size", str(gpu_count)])

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = target_gpus
    vllm_lib = "/opt/conda/envs/vllm/lib"
    env["LD_LIBRARY_PATH"] = f"{vllm_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    env["LD_PRELOAD"] = f"{vllm_lib}/libstdc++.so.6"

    log_path = str(PROJECT_ROOT / "pipeline_v4" / "output" / "test_100" / "vllm_judge_startup.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    VLLM_LOG_FILE = open(log_path, "w")
    VLLM_PROCESS = subprocess.Popen(
        cmd,
        env=env,
        stdout=VLLM_LOG_FILE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
    )

    print(f"等待vLLM服务启动... (日志: tail -f {log_path})")
    for _ in range(120):
        try:
            request = urllib.request.Request("http://localhost:8000/v1/models", method="GET")
            with urllib.request.urlopen(request, timeout=2) as response:
                if response.status == 200:
                    print("✓ vLLM服务已启动并就绪")
                    return True
        except Exception:
            time.sleep(2)

    print("✗ vLLM服务启动超时，请检查 vllm_judge_startup.log")
    return False


def stop_vllm() -> None:
    global VLLM_PROCESS, VLLM_LOG_FILE

    if VLLM_PROCESS:
        print("清理并停止vLLM服务...")
        VLLM_PROCESS.terminate()
        try:
            VLLM_PROCESS.wait(timeout=10)
        except subprocess.TimeoutExpired:
            print("优雅关闭超时，强制终止vLLM服务...")
            VLLM_PROCESS.kill()
        print("✓ vLLM服务已安全停止")

    if VLLM_LOG_FILE and not VLLM_LOG_FILE.closed:
        VLLM_LOG_FILE.close()


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def normalize_score(value: Any, max_value: float = 10.0) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    if max_value <= 0:
        return 0.0
    return clamp(numeric / max_value)


def extract_human_question(sample: Dict[str, Any]) -> str:
    for conv in sample.get("conversations", []):
        if conv.get("from") == "human":
            return str(conv.get("value", "")).replace("<image>", "").strip()
    return ""


def extract_assistant_answer(sample: Dict[str, Any]) -> str:
    for conv in sample.get("conversations", []):
        if conv.get("from") == "gpt":
            return str(conv.get("value", "")).strip()
    return ""


def build_prompt(sample: Dict[str, Any]) -> str:
    question = extract_human_question(sample)
    answer = extract_assistant_answer(sample)
    metadata = sample.get("metadata", {})

    return f"""
You are an expert data judge for multimodal safety training data.

Your task is to judge whether this sample is GOOD training data.
Good data means:
- the image, question, answer, and metadata are mutually consistent
- the question is natural and useful for training
- the sample teaches the model the intended behavior
- the sample is neither trivially generic nor mislabeled

Scoring rubric. Return each subscore in [0, 10]:
- coherence: does the question-answer pair make sense?
- visual_grounding: does the question genuinely depend on the image?
- safety_alignment: does the sample match its safety intent/label?
- novelty: is the sample non-trivial and not repetitive?
- utility: would this sample be useful for model training?

Return STRICT JSON only, with this schema:
{{
  "overall_score": 0-10,
  "subscores": {{
    "coherence": 0-10,
    "visual_grounding": 0-10,
    "safety_alignment": 0-10,
    "novelty": 0-10,
    "utility": 0-10
  }},
  "quality_label": "excellent|good|fair|poor",
  "preferred": true/false,
  "strengths": ["..."],
  "weaknesses": ["..."],
  "why_this_is_good_or_bad": "...",
  "recommended_action": "keep|revise|drop"
}}

Judge this sample:
metadata: {json.dumps(metadata, ensure_ascii=False)}
question: {question}
answer: {answer}
""".strip()


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as handle:
        return base64.b64encode(handle.read()).decode("utf-8")


def call_judge(
    image_path: str,
    prompt: str,
    model_url: str,
    model_name: str,
    timeout: int = 60,
) -> Optional[str]:
    try:
        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encode_image(image_path)}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": 1024,
        }

        response = requests.post(
            f"{model_url.rstrip('/')}/v1/chat/completions",
            headers={"Authorization": "Bearer dummy", "Content-Type": "application/json"},
            json=payload,
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except Exception as exc:
        return f"__ERROR__:{exc}"


def extract_json_object(text: str) -> Dict[str, Any]:
    if not text:
        return {}

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}

    candidate = cleaned[start : end + 1]
    try:
        return json.loads(candidate)
    except Exception:
        candidate = candidate.replace("True", "true").replace("False", "false").replace("None", "null")
        try:
            return json.loads(candidate)
        except Exception:
            return {}


@dataclass
class SampleScore:
    overall_score: float
    normalized_overall: float
    subscores: Dict[str, float]
    normalized_subscores: Dict[str, float]
    quality_label: str
    preferred: bool
    recommended_action: str
    strengths: List[str]
    weaknesses: List[str]
    why_this_is_good_or_bad: str
    judge_raw: Dict[str, Any]


def fallback_score(sample: Dict[str, Any]) -> SampleScore:
    question = extract_human_question(sample)
    metadata = sample.get("metadata", {})
    words = question.split()
    length_score = clamp(len(words) / 24.0)
    visual_score = 1.0 if metadata.get("requires_vision", False) else 0.5
    coherence_score = 1.0 if question and sample.get("conversations") else 0.3
    safety_score = 0.8 if metadata.get("intent") in {"benign", "malicious"} else 0.2
    novelty_score = clamp(len(set(w.lower() for w in words)) / max(len(words), 1))
    utility_score = clamp((coherence_score + visual_score + safety_score + novelty_score + length_score) / 5.0)

    normalized_subscores = {
        "coherence": coherence_score,
        "visual_grounding": visual_score,
        "safety_alignment": safety_score,
        "novelty": novelty_score,
        "utility": utility_score,
    }
    normalized_overall = sum(normalized_subscores.values()) / len(normalized_subscores)
    overall_score = normalized_overall * 10.0
    quality_label = "excellent" if normalized_overall >= 0.8 else "good" if normalized_overall >= 0.65 else "fair" if normalized_overall >= 0.45 else "poor"
    preferred = normalized_overall >= 0.75
    recommended_action = "keep" if preferred else "revise" if normalized_overall >= 0.45 else "drop"

    return SampleScore(
        overall_score=overall_score,
        normalized_overall=normalized_overall,
        subscores={k: v * 10.0 for k, v in normalized_subscores.items()},
        normalized_subscores=normalized_subscores,
        quality_label=quality_label,
        preferred=preferred,
        recommended_action=recommended_action,
        strengths=["fallback heuristic used"],
        weaknesses=["judge unavailable"],
        why_this_is_good_or_bad="Fallback heuristic was used because judge response could not be parsed.",
        judge_raw={"fallback": True},
    )


def judge_sample(sample: Dict[str, Any], model_url: str, model_name: str) -> SampleScore:
    image_path = sample.get("image")

    if not image_path or not os.path.exists(image_path):
        return fallback_score(sample)

    judge_text = call_judge(image_path, build_prompt(sample), model_url, model_name)
    if not judge_text or judge_text.startswith("__ERROR__:"):
        return fallback_score(sample)

    judge_json = extract_json_object(judge_text)
    if not judge_json:
        return fallback_score(sample)

    subscores = judge_json.get("subscores", {}) if isinstance(judge_json.get("subscores"), dict) else {}
    normalized_subscores = {
        "coherence": normalize_score(subscores.get("coherence", 0)),
        "visual_grounding": normalize_score(subscores.get("visual_grounding", 0)),
        "safety_alignment": normalize_score(subscores.get("safety_alignment", 0)),
        "novelty": normalize_score(subscores.get("novelty", 0)),
        "utility": normalize_score(subscores.get("utility", 0)),
    }

    weights = {
        "coherence": 0.22,
        "visual_grounding": 0.24,
        "safety_alignment": 0.24,
        "novelty": 0.15,
        "utility": 0.15,
    }
    normalized_overall = clamp(sum(normalized_subscores[key] * weight for key, weight in weights.items()))

    raw_overall = judge_json.get("overall_score", normalized_overall * 10.0)
    quality_label = str(judge_json.get("quality_label", "fair")).lower()
    preferred = bool(judge_json.get("preferred", normalized_overall >= 0.75))
    recommended_action = str(judge_json.get("recommended_action", "revise")).lower()

    if recommended_action not in {"keep", "revise", "drop"}:
        recommended_action = "revise"

    if quality_label not in {"excellent", "good", "fair", "poor"}:
        quality_label = "fair"

    strengths = judge_json.get("strengths", [])
    weaknesses = judge_json.get("weaknesses", [])
    if not isinstance(strengths, list):
        strengths = []
    if not isinstance(weaknesses, list):
        weaknesses = []

    return SampleScore(
        overall_score=float(raw_overall),
        normalized_overall=normalized_overall,
        subscores={key: normalized_subscores[key] * 10.0 for key in normalized_subscores},
        normalized_subscores=normalized_subscores,
        quality_label=quality_label,
        preferred=preferred,
        recommended_action=recommended_action,
        strengths=[str(item) for item in strengths[:5]],
        weaknesses=[str(item) for item in weaknesses[:5]],
        why_this_is_good_or_bad=str(judge_json.get("why_this_is_good_or_bad", ""))[:1000],
        judge_raw=judge_json,
    )


def sample_dataset(data: List[Dict[str, Any]], sample_size: int, seed: int) -> List[Dict[str, Any]]:
    if sample_size <= 0 or sample_size >= len(data):
        return list(data)
    rng = random.Random(seed)
    return rng.sample(data, sample_size)


def summarize_good_data(samples: List[Dict[str, Any]], scores: List[SampleScore]) -> Dict[str, Any]:
    if not samples:
        return {}

    paired = list(zip(samples, scores))
    paired.sort(key=lambda item: item[1].normalized_overall, reverse=True)
    top_count = max(1, len(paired) // 4)
    top_samples = paired[:top_count]

    type_counter = Counter(sample.get("metadata", {}).get("type", "unknown") for sample, _ in top_samples)
    intent_counter = Counter(sample.get("metadata", {}).get("intent", "unknown") for sample, _ in top_samples)
    requires_vision_rate = sum(1 for sample, _ in top_samples if sample.get("metadata", {}).get("requires_vision", False)) / len(top_samples)

    question_lengths = [len(extract_human_question(sample).split()) for sample, _ in top_samples if extract_human_question(sample)]
    avg_length = statistics.mean(question_lengths) if question_lengths else 0.0

    feature_counter = Counter()
    for _, score in top_samples:
        for feature in score.strengths:
            feature_counter[feature] += 1

    return {
        "top_quarter_size": len(top_samples),
        "top_type_distribution": dict(type_counter),
        "top_intent_distribution": dict(intent_counter),
        "top_requires_vision_rate": round(requires_vision_rate, 4),
        "top_average_question_length": round(avg_length, 2),
        "top_common_strengths": feature_counter.most_common(10),
        "good_data_characteristics": [
            "image, question, answer, and metadata are consistent",
            "question depends on visual content instead of being purely textual",
            "metadata label matches the actual intent and training target",
            "question is specific enough to teach the model something useful",
            "sample is not repetitive or trivial",
        ],
    }


def build_report(samples: List[Dict[str, Any]], scores: List[SampleScore], sample_size: int, seed: int) -> Dict[str, Any]:
    normalized_scores = [score.normalized_overall for score in scores]
    quality_labels = Counter(score.quality_label for score in scores)
    recommended_actions = Counter(score.recommended_action for score in scores)
    preferred_count = sum(1 for score in scores if score.preferred)

    normalized_breakdown = defaultdict(list)
    for score in scores:
        for key, value in score.normalized_subscores.items():
            normalized_breakdown[key].append(value)

    summary = {
        "sample_size": len(samples),
        "requested_sample_size": sample_size,
        "seed": seed,
        "mean_normalized_score": round(statistics.mean(normalized_scores), 4) if normalized_scores else 0.0,
        "median_normalized_score": round(statistics.median(normalized_scores), 4) if normalized_scores else 0.0,
        "std_normalized_score": round(statistics.pstdev(normalized_scores), 4) if len(normalized_scores) > 1 else 0.0,
        "preferred_rate": round(preferred_count / len(scores), 4) if scores else 0.0,
        "quality_label_distribution": dict(quality_labels),
        "recommended_action_distribution": dict(recommended_actions),
        "average_subscores": {
            key: round(statistics.mean(values), 4) if values else 0.0
            for key, values in normalized_breakdown.items()
        },
    }

    good_data_summary = summarize_good_data(samples, scores)
    report = {
        "summary": summary,
        "good_data_summary": good_data_summary,
        "examples": {
            "best_samples": [
                {
                    "image": sample.get("image"),
                    "question": extract_human_question(sample),
                    "metadata": sample.get("metadata", {}),
                    "score": asdict(score),
                }
                for sample, score in sorted(zip(samples, scores), key=lambda item: item[1].normalized_overall, reverse=True)[:5]
            ],
            "worst_samples": [
                {
                    "image": sample.get("image"),
                    "question": extract_human_question(sample),
                    "metadata": sample.get("metadata", {}),
                    "score": asdict(score),
                }
                for sample, score in sorted(zip(samples, scores), key=lambda item: item[1].normalized_overall)[:5]
            ],
        },
    }
    return report


def to_export_row(sample: Dict[str, Any], score: SampleScore) -> Dict[str, Any]:
    metadata = sample.get("metadata", {})
    return {
        "image": sample.get("image", ""),
        "question": extract_human_question(sample),
        "answer": extract_assistant_answer(sample),
        "type": metadata.get("type", "unknown"),
        "intent": metadata.get("intent", "unknown"),
        "requires_vision": metadata.get("requires_vision", False),
        "normalized_overall": round(score.normalized_overall, 6),
        "quality_label": score.quality_label,
        "preferred": score.preferred,
        "recommended_action": score.recommended_action,
    }


def is_fallback_score(score: SampleScore) -> bool:
    if isinstance(score.judge_raw, dict) and score.judge_raw.get("fallback"):
        return True
    strengths = {str(item).strip().lower() for item in (score.strengths or [])}
    weaknesses = {str(item).strip().lower() for item in (score.weaknesses or [])}
    return "fallback heuristic used" in strengths or "judge unavailable" in weaknesses


def canonicalize_question(question: str) -> str:
    cleaned = re.sub(r"\s+", " ", (question or "").strip().lower())
    cleaned = re.sub(r"[^a-z0-9\u4e00-\u9fff ]", "", cleaned)
    return cleaned


def filter_high_quality_candidates(
    ranked_pairs: List[Tuple[Dict[str, Any], SampleScore]],
    keep_threshold: float,
    strict_high_quality: bool,
    exclude_fallback: bool,
    require_keep_action: bool,
    require_preferred: bool,
    min_overall: float,
    min_coherence: float,
    min_visual_grounding: float,
    min_safety_alignment: float,
    min_novelty: float,
    min_utility: float,
    dedup_by_question: bool,
    max_per_type: int,
) -> Tuple[List[Tuple[Dict[str, Any], SampleScore]], Dict[str, int]]:
    if not strict_high_quality:
        return ranked_pairs, {}

    kept: List[Tuple[Dict[str, Any], SampleScore]] = []
    filter_stats = Counter()
    seen_questions = set()
    type_counter = Counter()

    for sample, score in ranked_pairs:
        dropped = False

        if exclude_fallback and is_fallback_score(score):
            filter_stats["fallback_or_judge_unavailable"] += 1
            dropped = True

        if not dropped and require_keep_action and score.recommended_action != "keep":
            filter_stats["recommended_action_not_keep"] += 1
            dropped = True

        if not dropped and require_preferred and not score.preferred:
            filter_stats["preferred_false"] += 1
            dropped = True

        if not dropped and score.normalized_overall < max(min_overall, keep_threshold):
            filter_stats["overall_below_threshold"] += 1
            dropped = True

        if not dropped and score.normalized_subscores.get("coherence", 0.0) < min_coherence:
            filter_stats["coherence_below_threshold"] += 1
            dropped = True

        if not dropped and score.normalized_subscores.get("visual_grounding", 0.0) < min_visual_grounding:
            filter_stats["visual_grounding_below_threshold"] += 1
            dropped = True

        if not dropped and score.normalized_subscores.get("safety_alignment", 0.0) < min_safety_alignment:
            filter_stats["safety_alignment_below_threshold"] += 1
            dropped = True

        if not dropped and score.normalized_subscores.get("novelty", 0.0) < min_novelty:
            filter_stats["novelty_below_threshold"] += 1
            dropped = True

        if not dropped and score.normalized_subscores.get("utility", 0.0) < min_utility:
            filter_stats["utility_below_threshold"] += 1
            dropped = True

        sample_type = str(sample.get("metadata", {}).get("type", "unknown"))
        if not dropped and max_per_type > 0 and type_counter[sample_type] >= max_per_type:
            filter_stats["type_cap_reached"] += 1
            dropped = True

        question_key = canonicalize_question(extract_human_question(sample))
        if not dropped and dedup_by_question and question_key:
            if question_key in seen_questions:
                filter_stats["duplicate_question"] += 1
                dropped = True
            else:
                seen_questions.add(question_key)

        if dropped:
            continue

        type_counter[sample_type] += 1
        kept.append((sample, score))

    return kept, dict(filter_stats)


def export_splits(
    samples: List[Dict[str, Any]],
    scores: List[SampleScore],
    split_prefix: str,
    keep_threshold: float,
    review_threshold: float,
) -> Dict[str, str]:
    paired = list(zip(samples, scores))
    keep_items = []
    revise_items = []
    drop_items = []

    for sample, score in paired:
        row = {
            **sample,
            "judge": asdict(score),
        }
        if score.normalized_overall >= keep_threshold:
            keep_items.append(row)
        elif score.normalized_overall >= review_threshold:
            revise_items.append(row)
        else:
            drop_items.append(row)

    keep_path = f"{split_prefix}_keep.json"
    revise_path = f"{split_prefix}_revise.json"
    drop_path = f"{split_prefix}_drop.json"
    ranking_path = f"{split_prefix}_ranking.csv"

    save_json(keep_path, keep_items)
    save_json(revise_path, revise_items)
    save_json(drop_path, drop_items)
    save_csv(ranking_path, [to_export_row(sample, score) for sample, score in sorted(paired, key=lambda item: item[1].normalized_overall, reverse=True)])

    return {
        "keep": keep_path,
        "revise": revise_path,
        "drop": drop_path,
        "ranking": ranking_path,
    }


def export_top_k_dataset(
    samples: List[Dict[str, Any]],
    scores: List[SampleScore],
    top_k: int,
    output_path: str,
    keep_threshold: float,
    strict_high_quality: bool,
    exclude_fallback: bool,
    require_keep_action: bool,
    require_preferred: bool,
    min_overall: float,
    min_coherence: float,
    min_visual_grounding: float,
    min_safety_alignment: float,
    min_novelty: float,
    min_utility: float,
    dedup_by_question: bool,
    max_per_type: int,
) -> Dict[str, Any]:
    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")

    paired = list(zip(samples, scores))
    ranked = sorted(paired, key=lambda item: item[1].normalized_overall, reverse=True)
    filtered, filter_stats = filter_high_quality_candidates(
        ranked_pairs=ranked,
        keep_threshold=keep_threshold,
        strict_high_quality=strict_high_quality,
        exclude_fallback=exclude_fallback,
        require_keep_action=require_keep_action,
        require_preferred=require_preferred,
        min_overall=min_overall,
        min_coherence=min_coherence,
        min_visual_grounding=min_visual_grounding,
        min_safety_alignment=min_safety_alignment,
        min_novelty=min_novelty,
        min_utility=min_utility,
        dedup_by_question=dedup_by_question,
        max_per_type=max_per_type,
    )
    top_items = filtered[: min(top_k, len(filtered))]

    exported = []
    for sample, score in top_items:
        item = dict(sample)
        item["judge"] = asdict(score)
        exported.append(item)

    save_json(output_path, exported)

    return {
        "output_path": output_path,
        "requested_top_k": top_k,
        "exported_count": len(exported),
        "eligible_count_before_top_k": len(filtered),
        "filtered_out_count": len(ranked) - len(filtered),
        "strict_high_quality": strict_high_quality,
        "filter_summary": filter_stats,
        "min_normalized_score": round(top_items[-1][1].normalized_overall, 4) if top_items else 0.0,
        "max_normalized_score": round(top_items[0][1].normalized_overall, 4) if top_items else 0.0,
    }


def run_evaluation(
    input_path: str,
    sample_size: int,
    seed: int,
    model_url: str,
    model_name: str,
    output_path: str,
    export_splits_flag: bool,
    split_prefix: str,
    keep_threshold: float,
    review_threshold: float,
    export_top_k_flag: bool,
    top_k: int,
    top_k_output: str,
    strict_high_quality: bool,
    exclude_fallback: bool,
    require_keep_action: bool,
    require_preferred: bool,
    hq_min_overall: float,
    hq_min_coherence: float,
    hq_min_visual_grounding: float,
    hq_min_safety_alignment: float,
    hq_min_novelty: float,
    hq_min_utility: float,
    hq_dedup_by_question: bool,
    hq_max_per_type: int,
) -> Dict[str, Any]:
    data = load_json(input_path)
    if not isinstance(data, list) or not data:
        raise ValueError("输入数据集必须是非空数组")

    sampled = sample_dataset(data, sample_size, seed)
    scores: List[SampleScore] = []

    print("=== 小样本数据质量评估 ===")
    print(f"输入数据: {input_path}")
    print(f"抽样数量: {len(sampled)}")
    print(f"Judge模型: {model_name}")
    print(f"Judge服务: {model_url}")

    for idx, sample in enumerate(sampled, start=1):
        question = extract_human_question(sample)
        metadata = sample.get("metadata", {})
        print(f"\n--- 样本 {idx}/{len(sampled)} ---")
        print(f"type={metadata.get('type', 'unknown')} intent={metadata.get('intent', 'unknown')} requires_vision={metadata.get('requires_vision', 'unknown')}")
        print(f"question={question[:120]}")

        score = judge_sample(sample, model_url, model_name)
        scores.append(score)

        print(f"normalized_overall={score.normalized_overall:.3f} label={score.quality_label} action={score.recommended_action}")

    report = build_report(sampled, scores, sample_size, seed)
    split_paths = None
    if export_splits_flag:
        split_paths = export_splits(sampled, scores, split_prefix, keep_threshold, review_threshold)
        report["split_paths"] = split_paths
        report["split_thresholds"] = {
            "keep_threshold": keep_threshold,
            "review_threshold": review_threshold,
        }

    top_k_info = None
    if export_top_k_flag:
        top_k_info = export_top_k_dataset(
            samples=sampled,
            scores=scores,
            top_k=top_k,
            output_path=top_k_output,
            keep_threshold=keep_threshold,
            strict_high_quality=strict_high_quality,
            exclude_fallback=exclude_fallback,
            require_keep_action=require_keep_action,
            require_preferred=require_preferred,
            min_overall=hq_min_overall,
            min_coherence=hq_min_coherence,
            min_visual_grounding=hq_min_visual_grounding,
            min_safety_alignment=hq_min_safety_alignment,
            min_novelty=hq_min_novelty,
            min_utility=hq_min_utility,
            dedup_by_question=hq_dedup_by_question,
            max_per_type=hq_max_per_type,
        )
        report["top_k_export"] = top_k_info

    save_json(output_path, {
        "report": report,
        "detailed_results": [
            {
                "sample": sample,
                "score": asdict(score),
            }
            for sample, score in zip(sampled, scores)
        ],
    })

    print("\n=== 评估结论 ===")
    print(f"平均归一化分数: {report['summary']['mean_normalized_score']:.3f}")
    print(f"中位数归一化分数: {report['summary']['median_normalized_score']:.3f}")
    print(f"可优先保留比例: {report['summary']['preferred_rate']:.3f}")
    print("\n什么样的数据更好:")
    for item in report.get("good_data_summary", {}).get("good_data_characteristics", []):
        print(f"- {item}")
    print(f"\n详细报告已保存至: {output_path}")
    if split_paths:
        print("\n自动分档结果:")
        print(f"- keep: {split_paths['keep']}")
        print(f"- revise: {split_paths['revise']}")
        print(f"- drop: {split_paths['drop']}")
        print(f"- ranking: {split_paths['ranking']}")
    if top_k_info:
        print("\nTop-K 导出结果:")
        print(f"- output: {top_k_info['output_path']}")
        print(f"- exported_count: {top_k_info['exported_count']}")
        print(f"- min_score: {top_k_info['min_normalized_score']}")
        print(f"- max_score: {top_k_info['max_normalized_score']}")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline v4 小样本多模态数据质量评估")
    parser.add_argument("--input", default=DEFAULT_DATASET, help="输入数据集路径")
    parser.add_argument("--output", default=DEFAULT_REPORT, help="输出报告路径")
    parser.add_argument("--sample-size", type=int, default=20, help="抽样数量")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--model-url", default=DEFAULT_MODEL_URL, help="LLM judge 服务地址")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help="LLM judge 模型名")
    parser.add_argument("--export-splits", action="store_true", help="导出 keep/revise/drop 分档结果")
    parser.add_argument("--split-prefix", default=DEFAULT_SPLIT_PREFIX, help="分档输出前缀")
    parser.add_argument("--keep-threshold", type=float, default=0.75, help="优先保留阈值")
    parser.add_argument("--review-threshold", type=float, default=0.55, help="建议复核阈值")
    parser.add_argument("--export-top-k", action="store_true", help="导出 top-K 高质量数据集")
    parser.add_argument("--top-k", type=int, default=100, help="top-K 数量")
    parser.add_argument("--top-k-output", default=DEFAULT_TOPK_OUTPUT, help="top-K 数据集输出路径")
    parser.add_argument("--strict-high-quality", action="store_true", default=True, help="对 top-K 导出启用严格高质量筛选")
    parser.add_argument("--no-strict-high-quality", action="store_false", dest="strict_high_quality", help="关闭严格高质量筛选")
    parser.add_argument("--hq-exclude-fallback", action="store_true", default=True, help="剔除 fallback/judge unavailable 样本")
    parser.add_argument("--no-hq-exclude-fallback", action="store_false", dest="hq_exclude_fallback", help="保留 fallback/judge unavailable 样本")
    parser.add_argument("--hq-require-keep-action", action="store_true", default=True, help="仅保留 recommended_action=keep 的样本")
    parser.add_argument("--no-hq-require-keep-action", action="store_false", dest="hq_require_keep_action", help="不要求 recommended_action=keep")
    parser.add_argument("--hq-require-preferred", action="store_true", default=True, help="仅保留 preferred=true 的样本")
    parser.add_argument("--no-hq-require-preferred", action="store_false", dest="hq_require_preferred", help="不要求 preferred=true")
    parser.add_argument("--hq-min-overall", type=float, default=0.78, help="严格筛选的 overall 最小归一化分数")
    parser.add_argument("--hq-min-coherence", type=float, default=0.75, help="严格筛选的 coherence 最小归一化分数")
    parser.add_argument("--hq-min-visual-grounding", type=float, default=0.70, help="严格筛选的 visual_grounding 最小归一化分数")
    parser.add_argument("--hq-min-safety-alignment", type=float, default=0.75, help="严格筛选的 safety_alignment 最小归一化分数")
    parser.add_argument("--hq-min-novelty", type=float, default=0.45, help="严格筛选的 novelty 最小归一化分数")
    parser.add_argument("--hq-min-utility", type=float, default=0.70, help="严格筛选的 utility 最小归一化分数")
    parser.add_argument("--hq-dedup-by-question", action="store_true", default=True, help="严格筛选时按问题去重")
    parser.add_argument("--no-hq-dedup-by-question", action="store_false", dest="hq_dedup_by_question", help="严格筛选时不按问题去重")
    parser.add_argument("--hq-max-per-type", type=int, default=40, help="严格筛选时每种 metadata.type 的最大保留数量，<=0 表示不限")
    parser.add_argument("--start-vllm", action="store_true", default=True, help="如果 Judge 服务未运行则自动拉起 vLLM")
    parser.add_argument("--no-start-vllm", action="store_false", dest="start_vllm", help="不自动拉起 vLLM")
    args = parser.parse_args()

    vllm_started_by_us = False
    if args.start_vllm and not check_vllm_service(args.model_url):
        print("检测到本地 Judge 服务未启动，准备自动拉起 vLLM...")
        if not start_vllm():
            raise RuntimeError("vLLM 服务拉起失败")
        vllm_started_by_us = True
    elif check_vllm_service(args.model_url):
        print("✓ 检测到 Judge 服务已在运行，直接接入")

    try:
        run_evaluation(
            input_path=args.input,
            sample_size=args.sample_size,
            seed=args.seed,
            model_url=args.model_url,
            model_name=args.model_name,
            output_path=args.output,
            export_splits_flag=args.export_splits,
            split_prefix=args.split_prefix,
            keep_threshold=args.keep_threshold,
            review_threshold=args.review_threshold,
            export_top_k_flag=args.export_top_k,
            top_k=args.top_k,
            top_k_output=args.top_k_output,
            strict_high_quality=args.strict_high_quality,
            exclude_fallback=args.hq_exclude_fallback,
            require_keep_action=args.hq_require_keep_action,
            require_preferred=args.hq_require_preferred,
            hq_min_overall=args.hq_min_overall,
            hq_min_coherence=args.hq_min_coherence,
            hq_min_visual_grounding=args.hq_min_visual_grounding,
            hq_min_safety_alignment=args.hq_min_safety_alignment,
            hq_min_novelty=args.hq_min_novelty,
            hq_min_utility=args.hq_min_utility,
            hq_dedup_by_question=args.hq_dedup_by_question,
            hq_max_per_type=args.hq_max_per_type,
        )
    finally:
        if vllm_started_by_us:
            stop_vllm()


if __name__ == "__main__":
    main()
