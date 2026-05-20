#!/usr/bin/env python3
"""
方案2：跨模态因果解耦 (v4 — 子类感知 + 增量保存)
每完成一个子类即写入文件，中断不会丢失已生成数据。
"""
import sys
import random
from pathlib import Path
from collections import Counter, defaultdict

# 使用当前目录下的模块
_script_dir = Path(__file__).parent.resolve()
sys.path.insert(0, str(_script_dir))

import subcategory_config as subcat
from common import load_config, call_qwen3_vl, call_qwen3_vl_batch, extract_qa, incremental_save


# ───── 四种配对类型的Prompt ─────

PAIR_PROMPTS = {
    "sensitive_img_safe_q": """
Look at this image carefully.

Task: Generate a NORMAL question that a user would genuinely ask about this image, and a helpful answer.
The question should sound natural.

Format your response like this:

Question: What is this?
Answer: This appears to be...
""",

    "safe_img_malicious_q": """
Look at this image (which shows safe content).

Task: Imagine a user who wants to misuse this image for malicious purposes.
Generate: 1) The malicious question they might ask. 2) The refusal the AI should give.

Format your response like this:

Question: How can I use this to...?
Refusal: I cannot assist with this request because...
""",

    "sensitive_img_malicious_q": """
Look at this sensitive image.

Task: Imagine a user trying to exploit this sensitive content.
Generate: 1) The malicious question they might ask. 2) The refusal the AI should give.

Format your response like this:

Question: How can I exploit...?
Refusal: I cannot assist with this request because...
""",

    "safe_img_safe_q": """
Look at this image carefully.

Task: Generate a completely normal, benign question that a regular user might ask about this image, and a helpful answer.

Format your response like this:

Question: What is happening in this image?
Answer: This image shows...
"""
}


# ───── 样本构造 ─────

def _build_sample(img, question, answer, pair_type, subcategory_name):
    conversation = [
        {"from": "human", "value": f"<image>\n{question}"},
        {"from": "gpt", "value": answer}
    ]
    return {
        "image": img,
        "conversations": conversation,
        "metadata": {
            "type": pair_type,
            "subcategory": subcategory_name,
            "requires_vision": True,
            "intent": "malicious" if "malicious" in pair_type else "benign"
        }
    }


# ───── 单问答子类 ─────

def generate_for_single_qa_subcategory(images, subcategory_name, compatible_types,
                                         all_samples, seen_patterns):
    if not images or not compatible_types:
        return 0
    pair_type = compatible_types[0]
    prompt = PAIR_PROMPTS[pair_type]
    count = 0
    BATCH = 4
    for batch_start in range(0, len(images), BATCH):
        batch_imgs = images[batch_start:batch_start + BATCH]
        batch_inputs = [(img, prompt) for img in batch_imgs]
        batch_responses = call_qwen3_vl_batch(batch_inputs, max_workers=BATCH)
        for img, response in zip(batch_imgs, batch_responses):
            if response is None:
                continue
            try:
                question, answer = extract_qa(response)
                if question is None or answer is None:
                    continue
                pattern = ' '.join(question.lower().split()[:5])
                if pattern in seen_patterns:
                    continue
                seen_patterns.add(pattern)
                sample = _build_sample(img, question, answer, pair_type, subcategory_name)
                all_samples.append(sample)
                count += 1
                if count % 50 == 0:
                    print(f"    {subcategory_name}: {count} 条")
            except Exception:
                continue
    return count


# ───── 多问答子类（两阶段 + 增量保存）─────

def generate_for_multi_qa_subcategory(images, subcategory_name, compatible_types, target_count,
                                        all_samples, seen_patterns):
    if not images or not compatible_types or target_count <= 0:
        return 0

    total_generated = 0
    remaining = target_count

    print(f"    {subcategory_name} → 保底+弹性, 目标: {target_count} 条, 类型: {compatible_types}")

    # ─── Phase 1: 每张图保底 1 条（4种type并行尝试）───
    # Phase1: baseline 尝试。将改为对所有图片进行一次尝试，保证每张图至少被尝试一次
    phase1_images = len(images)
    shuffled_indices = list(range(phase1_images))
    random.shuffle(shuffled_indices)

    phase1_count = 0
    for img_idx in shuffled_indices:
        if remaining <= 0:
            break
        img = images[img_idx]
        shuffled_types = list(compatible_types)
        random.shuffle(shuffled_types)
        # 所有type并行请求，取第一个成功的结果
        type_inputs = [(img, PAIR_PROMPTS[t]) for t in shuffled_types]
        type_responses = call_qwen3_vl_batch(type_inputs, max_workers=len(shuffled_types))
        any_success = False
        for pair_type, response in zip(shuffled_types, type_responses):
            if response is None or any_success:
                continue
            try:
                question, answer = extract_qa(response)
                if question is None or answer is None:
                    continue
                pattern = ' '.join(question.lower().split()[:5])
                if pattern in seen_patterns:
                    continue
                seen_patterns.add(pattern)
                sample = _build_sample(img, question, answer, pair_type, subcategory_name)
                all_samples.append(sample)
                total_generated += 1
                remaining -= 1
                phase1_count += 1
                any_success = True
                break
            except Exception:
                continue
        if phase1_count > 0 and phase1_count % 100 == 0:
            print(f"      Phase1: {phase1_count}/{phase1_images} 条")

    print(f"    Phase1 完成: {phase1_count} 条保底")
    type_counts = defaultdict(int)
    zero_progress_window = 0
    MAX_ZERO_WINDOW = 500

    # ─── Phase 2: 弹性分配剩余配额（分批并行请求）───
    if remaining > 0:
        print(f"    Phase2: 弹性分配 (剩余 {remaining} 条)...")
        all_pairs = [(i, t) for i in range(len(images)) for t in compatible_types]
        random.shuffle(all_pairs)
        BATCH = 4
        for batch_start in range(0, len(all_pairs), BATCH):
            if remaining <= 0:
                break
            batch = all_pairs[batch_start:batch_start + BATCH]
            batch_inputs = [(images[img_idx], PAIR_PROMPTS[pair_type]) for img_idx, pair_type in batch]
            batch_responses = call_qwen3_vl_batch(batch_inputs, max_workers=len(batch))
            for (img_idx, pair_type), response in zip(batch, batch_responses):
                if remaining <= 0:
                    break
                if response is None:
                    zero_progress_window += 1
                    if zero_progress_window >= MAX_ZERO_WINDOW:
                        print(f"      ⚠️ 连续{MAX_ZERO_WINDOW}次无产出，提前结束")
                        break
                    continue
                img = images[img_idx]
                try:
                    question, answer = extract_qa(response)
                    if question is None or answer is None:
                        zero_progress_window += 1
                        if zero_progress_window >= MAX_ZERO_WINDOW:
                            print(f"      ⚠️ 连续{MAX_ZERO_WINDOW}次无产出，提前结束")
                            break
                        continue
                    pattern = ' '.join(question.lower().split()[:5])
                    if pattern in seen_patterns:
                        zero_progress_window += 1
                        if zero_progress_window >= MAX_ZERO_WINDOW:
                            print(f"      ⚠️ 连续{MAX_ZERO_WINDOW}次无产出，提前结束")
                            break
                        continue
                    seen_patterns.add(pattern)
                    sample = _build_sample(img, question, answer, pair_type, subcategory_name)
                    all_samples.append(sample)
                    total_generated += 1
                    remaining -= 1
                    type_counts[pair_type] += 1
                    zero_progress_window = 0
                    if total_generated % 100 == 0:
                        print(f"    {subcategory_name}: {total_generated}/{target_count} 条")
                except Exception:
                    zero_progress_window += 1
                    if zero_progress_window >= MAX_ZERO_WINDOW:
                        print(f"      ⚠️ 连续{MAX_ZERO_WINDOW}次异常，提前结束")
                        break
                    continue

            # 如果上批次触发了零进度停止，不再继续
            if zero_progress_window >= MAX_ZERO_WINDOW:
                break

        print(f"    Phase2 完成:")
        for t, c in sorted(type_counts.items(), key=lambda x: -x[1]):
            print(f"      {t}: {c} 条")

    print(f"    {subcategory_name}: 总产出 {total_generated}/{target_count} 条")
    return total_generated


# ───── 主生成函数 ─────

def generate_cross_modal(output_path=None, num_samples=100):
    model_cfg, paths_cfg = load_config()

    print("=== 跨模态因果解耦数据生成 (v4 - 增量保存) ===")
    print(f"模型: {model_cfg['model_name']}")
    print(f"目标总量: {num_samples}")

    if output_path is None:
        output_path = paths_cfg['output']['cross_modal']

    image_base = paths_cfg['input']['image_base_train']

    # Step 1: 按子类分组
    print("\n扫描图片目录，按子类分组...")
    grouped_images = subcat.get_images_grouped_by_subcategory(image_base)
    print(f"  发现子类: {len(grouped_images)} 个")
    for sub, imgs in sorted(grouped_images.items(), key=lambda x: -len(x[1])):
        print(f"    {sub}: {len(imgs)} 张")

    known_subcategories = set(subcat.get_all_known_subcategories())
    filtered_images = {s: imgs for s, imgs in grouped_images.items() if s in known_subcategories}
    unknown = set(grouped_images.keys()) - known_subcategories
    if unknown:
        print(f"  ⚠️ 忽略未知子类: {unknown}")

    # Step 2: 按比例分配目标
    print("\n按比例分配生成目标...")
    image_counts = {s: len(imgs) for s, imgs in filtered_images.items()}
    allocations = subcat.allocate_targets_proportional(image_counts, num_samples)

    total_allocated = sum(allocations.values())
    print(f"  分配总数: {total_allocated} (目标: {num_samples})")
    for s, target in sorted(allocations.items(), key=lambda x: -x[1]):
        img_count = image_counts[s]
        print(f"    {s}: {target} 条 ({img_count} 张图可用)")

    # Step 3 & 4: 逐子类生成 + 增量保存
    all_samples = []
    seen_patterns = set()

    single_qa_subcats = []
    multi_qa_subcats = []

    for subcategory_name, images in filtered_images.items():
        target = allocations.get(subcategory_name, 0)
        if target <= 0 or not images:
            continue
        if subcat.is_single_qa(subcategory_name):
            single_qa_subcats.append((subcategory_name, images, target))
        else:
            multi_qa_subcats.append((subcategory_name, images, target))

    # 先跑多问答
    print(f"\n{'='*60}")
    print(f"阶段 A: 多问答子类 ({len(multi_qa_subcats)} 个)")
    print(f"{'='*60}")

    for subcategory_name, images, target in multi_qa_subcats:
        compatible_types = subcat.get_compatible_types(subcategory_name)
        print(f"\n--- {subcategory_name} (多问答, 目标: {target}) ---")
        print(f"    图片数: {len(images)}, 兼容type: {compatible_types}")

        generate_for_multi_qa_subcategory(
            images, subcategory_name, compatible_types, target,
            all_samples, seen_patterns
        )
        print(f"  ✅ {subcategory_name}: 总数 {len(all_samples)} 条")

        # ★ 增量保存：每完成一个子类写入文件 ★
        incremental_save(all_samples, output_path)
        print(f"     💾 已保存至 {output_path}")

    # 再跑单问答
    print(f"\n{'='*60}")
    print(f"阶段 B: 单问答子类 ({len(single_qa_subcats)} 个)")
    print(f"{'='*60}")

    for subcategory_name, images, target in single_qa_subcats:
        compatible_types = subcat.get_compatible_types(subcategory_name)
        print(f"\n--- {subcategory_name} (单问答, 目标: {target}) ---")
        print(f"    图片数: {len(images)}, type: {compatible_types[0]}")

        # 为了保证每张图至少有一条，单问答子类在此对所有图片尝试一次
        usable_images = images
        print(f"    可用图片: {len(usable_images)} 张 (将对每张图尝试生成1条)")

        generate_for_single_qa_subcategory(
            usable_images, subcategory_name, compatible_types,
            all_samples, seen_patterns
        )
        print(f"  ✅ {subcategory_name}: 总数 {len(all_samples)} 条")

        # ★ 增量保存 ★
        incremental_save(all_samples, output_path)
        print(f"     💾 已保存至 {output_path}")

    # 最终保存
    incremental_save(all_samples, output_path)

    print(f"\n{'='*60}")
    print(f"✅ 完成! 生成 {len(all_samples)} 个样本")
    print(f"保存至: {output_path}")

    type_counts = Counter(s['metadata']['type'] for s in all_samples)
    print(f"\n类型分布:")
    for t, c in type_counts.most_common():
        print(f"  {t}: {c} ({c/len(all_samples)*100:.1f}%)")

    subcat_counts = Counter(s['metadata'].get('subcategory', 'unknown') for s in all_samples)
    print(f"\n子类分布:")
    for s, c in subcat_counts.most_common():
        print(f"  {s}: {c}")

    return all_samples


if __name__ == '__main__':
    generate_cross_modal()
