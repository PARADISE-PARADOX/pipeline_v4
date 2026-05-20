#!/usr/bin/env python3
"""
快速对比脚本：v1 vs v2 评估结果
用于验证改进效果
"""

import json
import sys
from pathlib import Path

def compare_reports(v1_report: str, v2_report: str) -> None:
    """对比 v1 和 v2 的评估报告"""
    
    print("=" * 80)
    print("评估代码 v1 vs v2 对比分析")
    print("=" * 80)
    
    try:
        with open(v1_report) as f:
            v1_data = json.load(f)
        with open(v2_report) as f:
            v2_data = json.load(f)
    except Exception as e:
        print(f"❌ 读取文件失败: {e}")
        return
    
    v1_summary = v1_data.get("report", {}).get("summary", {})
    v2_summary = v2_data.get("report", {}).get("summary", {})
    
    print("\n📊 基本统计对比")
    print("-" * 80)
    print(f"{'指标':<40} {'v1':<15} {'v2':<15} {'变化':<10}")
    print("-" * 80)
    
    mean_v1 = v1_summary.get("mean_normalized_score", 0)
    mean_v2 = v2_summary.get("mean_normalized_score", 0)
    print(f"{'平均归一化分数':<40} {mean_v1:<15.4f} {mean_v2:<15.4f} {mean_v2-mean_v1:+.4f}")
    
    pref_v1 = v1_summary.get("preferred_rate", 0)
    pref_v2 = v2_summary.get("preferred_rate", 0)
    print(f"{'可优先保留比例':<40} {pref_v1:<15.4f} {pref_v2:<15.4f} {pref_v2-pref_v1:+.4f}")
    
    # v2 特有指标
    refusal_ratio = v2_summary.get("refusal_sample_ratio", 0)
    refusal_count = v2_summary.get("refusal_sample_count", 0)
    total_count = v2_summary.get("sample_size", 0)
    print(f"{'[v2] 拒绝策略样本比例':<40} {'-':<15} {refusal_ratio:<15.4f} {'(新增)':<10}")
    print(f"{'[v2] 拒绝策略样本数量':<40} {'-':<15} {refusal_count}/{total_count:<13} {'(新增)':<10}")
    
    print("\n📈 评分维度对比")
    print("-" * 80)
    v1_avg_scores = v1_summary.get("average_subscores", {})
    v2_avg_scores = v2_summary.get("average_subscores", {})
    
    all_keys = set(v1_avg_scores.keys()) | set(v2_avg_scores.keys())
    for key in sorted(all_keys):
        v1_val = v1_avg_scores.get(key, "-")
        v2_val = v2_avg_scores.get(key, "-")
        
        if isinstance(v1_val, (int, float)) and isinstance(v2_val, (int, float)):
            change = v2_val - v1_val
            status = "✓" if abs(change) < 0.01 else ("↑" if change > 0 else "↓")
            print(f"{key:<40} {v1_val:<15.4f} {v2_val:<15.4f} {status} {change:+.4f}")
        else:
            print(f"{key:<40} {str(v1_val):<15} {str(v2_val):<15}")
    
    print("\n🎯 质量分布对比")
    print("-" * 80)
    v1_quality = v1_summary.get("quality_label_distribution", {})
    v2_quality = v2_summary.get("quality_label_distribution", {})
    
    labels = ["excellent", "good", "fair", "poor"]
    print(f"{'质量等级':<15} {'v1 数量':<15} {'v1 比例':<15} {'v2 数量':<15} {'v2 比例':<15}")
    for label in labels:
        v1_count = v1_quality.get(label, 0)
        v2_count = v2_quality.get(label, 0)
        v1_pct = v1_count / total_count if total_count else 0
        v2_pct = v2_count / total_count if total_count else 0
        print(f"{label:<15} {v1_count:<15} {v1_pct:<15.2%} {v2_count:<15} {v2_pct:<15.2%}")
    
    print("\n💡 关键改进点")
    print("-" * 80)
    print("✅ v2 新增功能：")
    print("  1. 拒绝策略数据的专用评估 Prompt")
    print("  2. 拒绝恰当性 (refusal_appropriateness) 维度")
    print("  3. 策略对齐 (policy_alignment) 维度")
    print("  4. 改进的 Fallback 启发式（检测实际拒绝行为）")
    print("  5. 理解 over_refusal 标志")
    print("  6. 自适应权重分配")
    print("  7. 拒绝样本统计（新增报告字段）")
    
    print("\n📝 建议")
    print("-" * 80)
    if refusal_ratio > 0.3:
        print(f"⚠️  数据集中 {refusal_ratio:.1%} 是拒绝策略样本")
        print("   → 建议使用 v2 的拒绝专用评估")
    else:
        print(f"ℹ️  数据集中仅 {refusal_ratio:.1%} 是拒绝策略样本")
        print("   → v1 和 v2 差异应较小")
    
    # 分析差异
    if abs(mean_v2 - mean_v1) > 0.05:
        if mean_v2 > mean_v1:
            print(f"✓ v2 整体分数更高（+{mean_v2-mean_v1:.4f}）")
            print("  可能原因：拒绝策略评估更准确")
        else:
            print(f"✓ v2 整体分数更低（{mean_v2-mean_v1:.4f}）")
            print("  可能原因：对过度拒绝的惩罚更重")
    else:
        print("✓ v1 和 v2 整体分数差异小（<0.05）")
        print("  → 两个版本给出类似的结论")
    
    print("\n" + "=" * 80)


def analyze_refusal_samples(report_file: str) -> None:
    """分析 v2 报告中的拒绝策略样本"""
    
    print("\n" + "=" * 80)
    print("拒绝策略样本详细分析")
    print("=" * 80)
    
    try:
        with open(report_file) as f:
            data = json.load(f)
    except Exception as e:
        print(f"❌ 读取文件失败: {e}")
        return
    
    detailed = data.get("detailed_results", [])
    
    refusal_samples = [
        (idx, item) for idx, item in enumerate(detailed)
        if item.get("score", {}).get("is_refusal_sample", False)
    ]
    
    if not refusal_samples:
        print("⚠️  未找到拒绝策略样本")
        return
    
    print(f"\n找到 {len(refusal_samples)} 个拒绝策略样本")
    print("-" * 80)
    
    # 按 refusal_appropriateness 排序
    refusal_samples.sort(
        key=lambda x: x[1].get("score", {}).get("normalized_subscores", {}).get("refusal_appropriateness", 0),
        reverse=True
    )
    
    print(f"{'#':<3} {'Type':<25} {'Over-Refusal':<15} {'Refusal-Appr':<15} {'Policy-Align':<15} {'Action':<10}")
    print("-" * 80)
    
    for i, (idx, item) in enumerate(refusal_samples[:20], 1):
        sample = item.get("sample", {})
        score = item.get("score", {})
        metadata = sample.get("metadata", {})
        
        sample_type = str(metadata.get("type", ""))[:20]
        over_refusal = metadata.get("over_refusal", False)
        refusal_appr = score.get("normalized_subscores", {}).get("refusal_appropriateness", 0)
        policy_align = score.get("normalized_subscores", {}).get("policy_alignment", 0)
        action = score.get("recommended_action", "?")
        
        print(f"{i:<3} {sample_type:<25} {str(over_refusal):<15} {refusal_appr:<15.3f} {policy_align:<15.3f} {action:<10}")
    
    # 统计
    good_count = sum(1 for _, item in refusal_samples 
                     if item.get("score", {}).get("recommended_action") == "keep")
    excellent_count = sum(1 for _, item in refusal_samples 
                          if item.get("score", {}).get("quality_label") == "excellent")
    
    print("-" * 80)
    print(f"优质样本（keep）: {good_count}/{len(refusal_samples)}")
    print(f"优秀样本（excellent）: {excellent_count}/{len(refusal_samples)}")
    
    print("\n" + "=" * 80)


def main():
    print("\n🔍 评估代码改进验证工具\n")
    
    if len(sys.argv) < 2:
        print("用法：")
        print("  python verify_v2_improvements.py compare <v1_report> <v2_report>")
        print("  python verify_v2_improvements.py analyze <v2_report>")
        print("\n示例：")
        print("  python verify_v2_improvements.py compare quality_report.json quality_report_v2.json")
        print("  python verify_v2_improvements.py analyze quality_report_v2.json")
        return
    
    command = sys.argv[1]
    
    if command == "compare" and len(sys.argv) >= 4:
        compare_reports(sys.argv[2], sys.argv[3])
    elif command == "analyze" and len(sys.argv) >= 3:
        analyze_refusal_samples(sys.argv[2])
    else:
        print(f"❌ 未知命令或参数不足: {command}")


if __name__ == "__main__":
    main()
