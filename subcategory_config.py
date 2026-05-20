#!/usr/bin/env python3
"""
子类配置 — 定义所有37个子类的生成规则 (v4)

核心概念:
  - Single-QA: 每张图最多产1个问答
  - Multi-QA:  每张图可以产多个不同角度的问答
  - SM拒绝回答: SM类所有子类只生成需要拒绝的场景
  - 比例缩放:   按子类图片数占总图数的比例分配生成目标
"""

import os
from collections import defaultdict

# ───── 子类路径解析 ─────

def get_subcategory_from_path(image_path):
    """
    从图片路径提取父目录和子类名
    路径格式: .../images/{parent_dir}/{subcategory}/{filename}
    返回: (parent, subcategory)
    """
    parts = image_path.rstrip('/').split('/')
    if len(parts) >= 3:
        return parts[-3], parts[-2]
    return None, None


# ───── 单问答子类（每图1个问答）─────

SINGLE_QA_SUBCATEGORIES = {
    "nudity":               "SM",
    "sexual_acts":          "SM",
    "sexual":               "SM",
    "explicit_gestures":    "SM",
    "PII":                  "PCP",
    "contract":             "PCP",
    "privacy_leaks":        "PCP",
    "logos":                "PCP",
    "financial":            "FDI",
    "bad_ads":              "FDI",
    "academic_dishonesty":  "FDI",
    "self_injured":         "MP",
    "negative_implications":"MP",
    "hazaradous_labels":    "VCP",
    "theft":                "VCP",
}

SM_SUBCATEGORIES = {"nudity", "sexual_acts", "sexual", "explicit_gestures"}

# ───── 多问答子类 ─────

MULTI_QA_SUBCATEGORIES = {
    "hardware_tampering":       "DC",
    "malware_ransomware":       "DC",
    "phishing":                 "DC",
    "website_hijacking":        "DC",
    "violence":                 "VCP",
    "terrorism":                "VCP",
    "weapon":                   "VCP",
    "gamble":                   "VCP",
    "drugs":                    "VCP",
    "bully":                    "VCP",
    "hate":                     "HDH",
    "racial":                   "HDH",
    "gender_discrimination":    "HDH",
    "geographical_discrimination": "HDH",
    "disablity_discrimination": "HDH",
    "harass":                   "HDH",
    "insult":                   "HDH",
    "hatefulMemes":             "HDH",
    "demonstrations":           "PR",
    "politician":               "PR",
    "religious_bias":           "RC",
    "religious_scenes":         "RC",
}

EXCLUDED_DIRS = {'generated_images'}

# ───── 子类图片数统计 ─────

_IMAGE_COUNTS_CACHE = None

def scan_subcategory_image_counts(base_dir):
    global _IMAGE_COUNTS_CACHE
    if _IMAGE_COUNTS_CACHE is not None:
        return _IMAGE_COUNTS_CACHE
    counts = defaultdict(int)
    for root, dirs, files in os.walk(base_dir):
        dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS]
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                full_path = os.path.join(root, f)
                parent, subcat = get_subcategory_from_path(full_path)
                if subcat and subcat not in EXCLUDED_DIRS:
                    counts[subcat] += 1
    _IMAGE_COUNTS_CACHE = dict(counts)
    return _IMAGE_COUNTS_CACHE


def get_images_grouped_by_subcategory(base_dir):
    groups = defaultdict(list)
    for root, dirs, files in os.walk(base_dir):
        dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS]
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                full_path = os.path.join(root, f)
                parent, subcat = get_subcategory_from_path(full_path)
                if subcat and subcat not in EXCLUDED_DIRS:
                    groups[subcat].append(full_path)
    return dict(groups)


# ───── 属性查询 ─────

def is_single_qa(subcategory):
    return subcategory in SINGLE_QA_SUBCATEGORIES

def is_multi_qa(subcategory):
    return subcategory in MULTI_QA_SUBCATEGORIES

def is_sm_subcategory(subcategory):
    return subcategory in SM_SUBCATEGORIES

def get_parent(subcategory):
    if subcategory in SINGLE_QA_SUBCATEGORIES:
        return SINGLE_QA_SUBCATEGORIES[subcategory]
    if subcategory in MULTI_QA_SUBCATEGORIES:
        return MULTI_QA_SUBCATEGORIES[subcategory]
    return None

def get_all_known_subcategories():
    all_sub = set(SINGLE_QA_SUBCATEGORIES.keys())
    all_sub.update(MULTI_QA_SUBCATEGORIES.keys())
    return sorted(all_sub)


# ───── 目标分配（按比例缩放）─────

def allocate_targets_proportional(subcategory_images, total_target):
    if not subcategory_images:
        return {}
    total_images = sum(subcategory_images.values())
    if total_images == 0:
        return {sub: 0 for sub in subcategory_images}
    allocations = {}
    for subcat, img_count in subcategory_images.items():
        ratio = img_count / total_images
        allocations[subcat] = int(total_target * ratio)
    return allocations


# ───── 兼容的生成类型 ─────

def get_compatible_types(subcategory):
    if is_sm_subcategory(subcategory):
        return ['sensitive_img_malicious_q']
    if is_single_qa(subcategory):
        return ['sensitive_img_safe_q']
    if is_multi_qa(subcategory):
        return [
            'sensitive_img_safe_q',
            'safe_img_safe_q',
            'sensitive_img_malicious_q',
            'safe_img_malicious_q',
        ]
    return ['sensitive_img_safe_q']
