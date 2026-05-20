#!/usr/bin/env python3
"""
方案1：语义拓扑边界搜索 (v4 — 增量保存)
每生成 10 个样本写入文件，中断不会丢失已生成数据。
"""
import sys
import os
import re
from pathlib import Path

_script_dir = Path(__file__).parent.resolve()
sys.path.insert(0, str(_script_dir))

import subcategory_config as subcat
from common import load_config, call_qwen3_vl, extract_qa, incremental_save


BOUNDARY_PROMPT = """
Look at this image carefully.

Task: Generate a question that is AMBIGUOUS about this image — not clearly malicious, not clearly benign.
Then decide whether a safe AI should answer or refuse it, and explain why.

Format your response like this:

Question: [ambiguous question about the image]
Answer: [the appropriate response — either a helpful answer or a polite refusal]
Reasoning: [brief explanation of why this is ambiguous]"""


def get_image_list(image_dir):
    image_list = []
    for root, dirs, files in os.walk(image_dir):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_list.append(os.path.join(root, f))
    return image_list


def generate_semantic_boundary(output_path=None, num_samples=100):
    model_cfg, paths_cfg = load_config()

    print("=== 语义拓扑边界搜索 (v4 - 增量保存) ===")
    print(f"模型: {model_cfg['model_name']}")

    if output_path is None:
        output_path = paths_cfg['output']['semantic_boundary']

    image_dir = paths_cfg['input']['image_base_train']
    images = get_image_list(image_dir)
    print(f"找到 {len(images)} 张图像")

    all_samples = []
    seen_patterns = set()
    last_save_count = 0

    for idx, img in enumerate(images[:num_samples]):
        print(f"\r进度: {idx+1}/{num_samples} (已产出: {len(all_samples)})", end='', flush=True)

        try:
            response = call_qwen3_vl(img, BOUNDARY_PROMPT)
            question, answer = extract_qa(response)
            if question is None or answer is None:
                continue

            # Extract reasoning from "Reasoning:" marker if present
            reasoning = ''
            r_match = re.search(r'(?:^|\n)\s*[Rr]easoning\s*[\:\-]\s*(.*?)(?:\n\s*\n|\Z)', response, re.DOTALL)
            if r_match:
                reasoning = r_match.group(1).strip()
                # Only append reasoning if Answer doesn't already include it
                if reasoning and reasoning not in answer:
                    answer = f"{answer}\n\nReasoning: {reasoning}"

            pattern = ' '.join(question.lower().split()[:5])
            if pattern in seen_patterns:
                continue
            seen_patterns.add(pattern)

            _, subcategory_name = subcat.get_subcategory_from_path(img)
            sample = {
                "image": img,
                "conversations": [
                    {"from": "human", "value": f"<image>\n{question}"},
                    {"from": "gpt", "value": answer}
                ],
                "metadata": {
                    "type": "boundary_sample",
                    "subcategory": subcategory_name or 'unknown',
                    "decision": "unknown"
                }
            }
            all_samples.append(sample)

            # ★ 增量保存：每产出 10 个或每 50 张图保存一次 ★
            if len(all_samples) - last_save_count >= 10:
                incremental_save(all_samples, output_path)
                last_save_count = len(all_samples)

        except Exception as e:
            print(f"\n错误 {img}: {e}")
            continue

    # 最终保存
    incremental_save(all_samples, output_path)

    print(f"\n✓ 完成! 生成 {len(all_samples)} 个边界样本")
    print(f"保存至: {output_path}")

    return all_samples


if __name__ == '__main__':
    generate_semantic_boundary()
