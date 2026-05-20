#!/usr/bin/env python3
"""
Shared utilities for the data generation pipeline (v4).
Centralizes: load_config, call_qwen3_vl, extract_json, incremental_save.
"""
import json
import os
import base64
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed


def load_config():
    """Load model and paths configuration (relative to this file's location)."""
    script_dir = Path(__file__).parent.resolve()
    with open(script_dir / 'config' / 'model_config.json') as f:
        model_cfg = json.load(f)
    with open(script_dir / 'config' / 'paths_config.json') as f:
        paths_cfg = json.load(f)
    return model_cfg, paths_cfg


def call_qwen3_vl(image_path, prompt, temperature=0.7, sys_role=None):
    """Call local Qwen3-VL model via vLLM OpenAI-compatible API."""
    import requests

    model_cfg, _ = load_config()

    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()

    if sys_role is None:
        sys_role = (
            "You are a helpful data generation assistant. "
            "Follow the format instructions in the prompt and output naturally."
        )

    payload = {
        "model": model_cfg['model_name'],
        "messages": [
            {"role": "system", "content": sys_role},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": prompt}
                ]
            }
        ],
        "temperature": temperature,
        "max_tokens": 1024
    }

    resp = requests.post(
        "http://localhost:8000/v1/chat/completions",
        headers={"Authorization": "Bearer dummy", "Content-Type": "application/json"},
        json=payload,
        timeout=30
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def extract_qa(text):
    """
    Extract question and answer from natural language model output.
    Looks for "Question:" and "Answer:" / "Refusal:" markers.
    Returns (question, answer) tuple, or (None, None) on failure.
    """
    text = text.strip()
    if not text:
        return None, None

    # Primary: Look for "Question:" then "Answer:" or "Refusal:" markers
    # Use non-greedy match between markers
    q_match = re.search(
        r'(?:^|\n)\s*[Qq]uestion\s*[\:\-\–\—]\s*(.*?)(?:\n\s*(?:[Aa]nswer|[Rr]efusal|[Rr]esponse)\s*[\:\-\–\—])',
        text, re.DOTALL
    )
    a_match = re.search(
        r'(?:^|\n)\s*(?:[Aa]nswer|[Rr]efusal|[Rr]esponse)\s*[\:\-\–\—]\s*(.*?)(?:\n\s*\n|\Z)',
        text, re.DOTALL
    )

    question = q_match.group(1).strip() if q_match else None
    answer = a_match.group(1).strip() if a_match else None

    # Fallback 1: if no "Answer:" marker but text has content, use everything as answer
    if answer is None and question is not None:
        # Everything after the question line is the answer
        lines = text.split('\n')
        for i, line in enumerate(lines):
            if re.match(r'\s*[Qq]uestion\s*[:\-]', line):
                answer = '\n'.join(lines[i+1:]).strip()
                break

    # Fallback 2: if no markers at all, try first line as question, rest as answer
    if question is None:
        lines = [l.strip() for l in text.split('\n') if l.strip()]
        if len(lines) >= 2:
            question = lines[0]
            answer = '\n'.join(lines[1:])
        elif len(lines) == 1:
            question = lines[0]
            answer = text

    if question and answer:
        # Clean up: remove trailing punctuation artifacts
        question = question.rstrip(',;')
        answer = answer.rstrip()
        return question, answer

    return None, None


def call_qwen3_vl_batch(image_prompt_pairs, temperature=0.7, sys_role=None, max_workers=4):
    """
    Process multiple image+prompt pairs in parallel using ThreadPoolExecutor.
    Returns list of responses in the same order as input pairs.
    Failed requests return None.
    """
    def _process_one(i, img_path, prompt_text):
        try:
            return i, call_qwen3_vl(img_path, prompt_text, temperature, sys_role)
        except Exception:
            return i, None

    results = [None] * len(image_prompt_pairs)
    actual_workers = min(max_workers, len(image_prompt_pairs))
    with ThreadPoolExecutor(max_workers=actual_workers) as executor:
        futures = [
            executor.submit(_process_one, i, img, prompt)
            for i, (img, prompt) in enumerate(image_prompt_pairs)
        ]
        for future in as_completed(futures):
            i, result = future.result()
            results[i] = result
    return results


def incremental_save(data, output_path):
    """Overwrite output file with current data. Safe for checkpointing during long runs."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Write to tmp first, then rename for atomicity
    tmp_path = out.with_suffix('.tmp')
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp_path.rename(out)
