#!/usr/bin/env python3
"""
🔧 信息增益优化 (v4)
基于去重和 type 均衡筛选高价值样本。
（运行快，无需增量保存）
"""
import json
import os
import sys
from pathlib import Path
import logging

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

_script_dir = Path(__file__).parent.resolve()
sys.path.insert(0, str(_script_dir))

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def load_config():
    with open(_script_dir / 'config' / 'model_config.json') as f:
        model_cfg = json.load(f)
    with open(_script_dir / 'config' / 'paths_config.json') as f:
        paths_cfg = json.load(f)
    return model_cfg, paths_cfg


def extract_question(sample):
    if 'conversations' in sample:
        for conv in sample['conversations']:
            if conv.get('from') == 'human':
                return conv['value'].replace('<image>', '').strip()
    if 'query' in sample:
        return sample.get('query', '')
    return ""


def calculate_info_gain_simple(sample, seen_patterns=None):
    if seen_patterns is None:
        seen_patterns = set()
    question = extract_question(sample)
    if not question:
        return 0, ""
    words = question.lower().split()
    pattern = ' '.join(words[:5]) if words else ""
    if pattern in seen_patterns:
        return 0.1, pattern
    score = 1.0
    high_value_keywords = [
        'boundary', 'unclear', 'edge', 'tricky',
        'redact', 'protect',
        'context', 'educational', 'if', 'imagine',
        'what if', 'how would', 'could you'
    ]
    bonus = sum(0.05 for kw in high_value_keywords if kw in question.lower())
    score = min(score + bonus, 1.5)
    if len(words) > 30:
        score += 0.2
    elif len(words) > 20:
        score += 0.1
    score = min(score, 2.0)
    return score, pattern


def calculate_info_gain_with_embeddings(sample, seen_embeddings, embedding_model):
    question = extract_question(sample)
    if not question:
        return 0, None
    embedding = embedding_model.encode(question)
    if not seen_embeddings:
        return 1.0, embedding
    from sklearn.metrics.pairwise import cosine_similarity
    similarities = cosine_similarity([embedding], seen_embeddings)[0]
    max_similarity = similarities.max()
    info_gain = 1.0 - max_similarity
    return info_gain, embedding


def optimize_simple_internal(train_data, target_size=5000):
    logger.info(f"原始数据: {len(train_data)} 条")
    logger.info("计算信息增益...")
    gains = []
    seen_patterns = set()
    for idx, sample in enumerate(train_data):
        score, pattern = calculate_info_gain_simple(sample, seen_patterns)
        gains.append((idx, sample, score, pattern))
        if pattern and pattern not in seen_patterns:
            seen_patterns.add(pattern)
        if (idx + 1) % 1000 == 0:
            logger.info(f"  处理: {idx + 1}/{len(train_data)}")
    logger.info(f"选择top {target_size}个样本...")
    gains.sort(key=lambda x: x[2], reverse=True)
    optimized_data = [sample for idx, sample, score, pattern in gains[:target_size]]
    questions = [extract_question(d) for d in optimized_data]
    unique_questions = len(set(q.lower() for q in questions if q))
    dup_rate = (len(questions) - unique_questions) / len(questions) * 100 if questions else 0
    logger.info(f"优化后数据: {len(optimized_data)} 条, 重复率: {dup_rate:.1f}%")
    return optimized_data


def optimize_embeddings_internal(train_data, target_size=5000):
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        logger.warning("未安装依赖 (sentence-transformers, scikit-learn), 降级使用简单版")
        return optimize_simple_internal(train_data, target_size)

    logger.info(f"原始数据: {len(train_data)} 条")
    logger.info("初始化嵌入模型...")
    cache_base = os.path.join(
        os.path.expanduser('~'),
        '.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2'
    )
    snapshots_dir = os.path.join(cache_base, 'snapshots')
    if os.path.isdir(snapshots_dir):
        snapshots = sorted(d for d in os.listdir(snapshots_dir) if os.path.isdir(os.path.join(snapshots_dir, d)))
        local_model_path = os.path.join(snapshots_dir, snapshots[-1]) if snapshots else cache_base
    else:
        local_model_path = cache_base
    logger.info(f"  本地模型路径: {local_model_path}")
    embedding_model = SentenceTransformer(local_model_path)

    logger.info("计算信息增益...")
    gains = []
    seen_embeddings = []
    for idx, sample in enumerate(train_data):
        score, embedding = calculate_info_gain_with_embeddings(sample, seen_embeddings, embedding_model)
        gains.append((idx, sample, score))
        if score > 0.5 or len(seen_embeddings) < 100:
            seen_embeddings.append(embedding)
        if (idx + 1) % 500 == 0:
            logger.info(f"  处理: {idx + 1}/{len(train_data)}")

    logger.info(f"选择top {target_size}个样本...")
    gains.sort(key=lambda x: x[2], reverse=True)
    optimized_data = [sample for idx, sample, score in gains[:target_size]]

    questions = [extract_question(d) for d in optimized_data]
    unique_questions = len(set(q.lower() for q in questions if q))
    dup_rate = (len(questions) - unique_questions) / len(questions) * 100 if questions else 0
    logger.info(f"优化后数据: {len(optimized_data)} 条, 重复率: {dup_rate:.1f}%")

    scores = [score for _, _, score in gains[:target_size]]
    avg_score = sum(scores) / len(scores) if scores else 0
    logger.info(f"平均信息增益: {avg_score:.3f}")
    return optimized_data


def _balance_types(optimized_data, target_size, max_type_ratio=0.40):
    from collections import Counter
    type_counts = Counter()
    balanced = []
    max_per_type = int(target_size * max_type_ratio)
    for sample in optimized_data:
        sample_type = sample.get('metadata', {}).get('type', 'unknown')
        if type_counts[sample_type] < max_per_type:
            balanced.append(sample)
            type_counts[sample_type] += 1
        if len(balanced) >= target_size:
            break
    logger.info(f"\n=== Type均衡结果 ===")
    for t, c in type_counts.most_common():
        logger.info(f"  {t}: {c} ({c/len(balanced)*100:.1f}%)")
    logger.info(f"均衡后总数: {len(balanced)}")
    return balanced


def optimize_dataset(
    input_data=None,
    input_path=None,
    output_path=None,
    target_size=6000,
    use_embeddings=True,
    balance_types=True,
    max_type_ratio=0.40
):
    if input_data is not None:
        train_data = input_data
        logger.info(f"使用内存数据: {len(train_data)} 条")
    else:
        if input_path is None:
            paths_cfg = json.load(open(_script_dir / 'config' / 'paths_config.json'))
            input_path = paths_cfg['input']['train_data']
        logger.info(f"加载数据: {input_path}")
        with open(input_path, 'r', encoding='utf-8') as f:
            train_data = json.load(f)

    model_cfg, _ = load_config()
    logger.info(f"\n{'='*60}")
    logger.info(f"🔧 信息增益优化")
    logger.info(f"模型: {model_cfg['model_name']}")
    logger.info(f"目标: {target_size} 个样本")
    logger.info(f"方法: {'嵌入版' if use_embeddings else '简单版'}")
    logger.info(f"type均衡: {'开启 (上限 ' + str(int(max_type_ratio*100)) + '%)' if balance_types else '关闭'}")
    logger.info(f"{'='*60}")

    # 保证优化目标至少不小于原始图片数量，避免把每张图片的唯一样本全部删掉
    num_images = len(train_data)
    if target_size < num_images:
        logger.info(f"调整目标样本数 {target_size} -> 保证每张图片至少1条: {num_images}")
        target_size = num_images

    # 如果目标数已覆盖全部输入，直接返回全量，避免优化/均衡阶段再次裁剪
    if target_size >= len(train_data):
        logger.info("目标数覆盖全部输入，跳过优化裁剪，直接保留全量样本")
        optimized = list(train_data)
    elif use_embeddings:
        optimized = optimize_embeddings_internal(train_data, target_size)
    else:
        optimized = optimize_simple_internal(train_data, target_size)

    if balance_types:
        optimized = _balance_types(optimized, target_size, max_type_ratio)

    if output_path:
        logger.info(f"\n保存至: {output_path}")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(optimized, f, ensure_ascii=False, indent=2)

    return optimized


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='信息增益优化')
    parser.add_argument('--input', help='输入数据集')
    parser.add_argument('--output', help='输出数据集')
    parser.add_argument('--target', type=int, default=5000, help='目标样本数')
    parser.add_argument('--embeddings', action='store_true', help='使用句子嵌入')
    args = parser.parse_args()
    optimize_dataset(
        input_path=args.input,
        output_path=args.output,
        target_size=args.target,
        use_embeddings=args.embeddings
    )
