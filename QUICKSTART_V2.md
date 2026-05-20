# v2 评估代码快速开始指南

**版本**: v2 (2026-05-19)  
**适用于**: 敏感信息检测数据 + 拒绝策略评估

---

## 🚀 5 分钟快速开始

### 步骤 1: 验证环境

```bash
# 进入工作目录
cd /home/disk/q3s2/data_generation_pipeline/pipeline_v4

# 检查文件
ls -la evaluate_dataset_quality_v2.py
ls -la verify_v2_improvements.py
```

### 步骤 2: 基本评估

```bash
# 最简单的方式（10个样本）
python evaluate_dataset_quality_v2.py \
  --sample-size 10

# 输出：
# - quality_report_v2.json (报告)
# - quality_v2_keep.json (高质量样本)
# - quality_v2_revise.json (需改进样本)
# - quality_v2_drop.json (低质量样本)
# - quality_v2_ranking.csv (排序表)
```

### 步骤 3: 对比改进效果

```bash
# 如果你之前运行过 v1
python verify_v2_improvements.py compare \
  output/test_100/quality_report.json \
  output/test_100/quality_report_v2.json
```

### 步骤 4: 分析拒绝样本

```bash
# 详细分析拒绝策略样本
python verify_v2_improvements.py analyze \
  output/test_100/quality_report_v2.json
```

---

## 📋 常见用法

### 用法 1: 完整评估 + 导出高质量数据

```bash
python evaluate_dataset_quality_v2.py \
  --sample-size 100 \
  --export-splits \
  --export-top-k \
  --top-k 50 \
  --output quality_report_v2_full.json
```

**输出**:
- `quality_report_v2_full.json` - 完整报告
- `quality_v2_keep.json` - top 75% 样本（推荐保留）
- `quality_v2_revise.json` - 55-75% 样本（需改进）
- `quality_v2_drop.json` - 底 55% 样本（建议删除）
- `quality_v2_ranking.csv` - 排序表
- `high_quality_dataset_v2.json` - top 50 高质量样本

### 用法 2: 严格的拒绝策略评估

```bash
python evaluate_dataset_quality_v2.py \
  --sample-size 100 \
  --export-top-k \
  --top-k 100 \
  --hq-min-overall 0.80 \
  --hq-min-refusal-appropriateness 0.85 \
  --hq-min-policy-alignment 0.80 \
  --output quality_report_v2_strict.json
```

**说明**:
- `--hq-min-refusal-appropriateness 0.85` - 拒绝恰当性 ≥ 0.85
- `--hq-min-policy-alignment 0.80` - 策略对齐 ≥ 0.80
- 这两个参数是 v2 新增的

### 用法 3: 只评估拒绝策略样本

```bash
# 先筛选拒绝策略数据
python -c "
import json
data = json.load(open('output/test_100/final_combined_dataset.json'))
refusal = [s for s in data if 'red_blue' in s.get('metadata', {}).get('type', '')]
with open('refusal_only.json', 'w') as f:
    json.dump(refusal, f, ensure_ascii=False, indent=2)
print(f'提取了 {len(refusal)} 个拒绝策略样本')
"

# 然后评估
python evaluate_dataset_quality_v2.py \
  --input refusal_only.json \
  --sample-size -1 \
  --export-splits \
  --output quality_report_refusal_only_v2.json
```

### 用法 4: 对比 v1 和 v2

```bash
# 1. 用 v1 评估数据
cd /home/disk/q3s2/data_generation_pipeline/pipeline_v4
python evaluate_dataset_quality.py \
  --sample-size 100 \
  --output quality_report_v1.json

# 2. 用 v2 评估相同的数据
python evaluate_dataset_quality_v2.py \
  --sample-size 100 \
  --seed 42 \
  --output quality_report_v2.json

# 3. 对比结果
python verify_v2_improvements.py compare \
  quality_report_v1.json \
  quality_report_v2.json
```

---

## 🔧 关键参数调整

### 针对拒绝策略的参数

| 参数 | 默认值 | 建议值 | 说明 |
|------|--------|--------|------|
| `--hq-min-refusal-appropriateness` | 0.80 | 0.85 | 拒绝恰当性阈值 |
| `--hq-min-policy-alignment` | 0.75 | 0.80 | 策略对齐阈值 |

```bash
# 示例：严格模式
python evaluate_dataset_quality_v2.py \
  --hq-min-refusal-appropriateness 0.90 \
  --hq-min-policy-alignment 0.85

# 示例：宽松模式
python evaluate_dataset_quality_v2.py \
  --hq-min-refusal-appropriateness 0.70 \
  --hq-min-policy-alignment 0.65
```

### 其他常用参数

```bash
# 调整总体阈值
--hq-min-overall 0.78         # 默认 0.78
--keep-threshold 0.75         # keep/revise 的分界线
--review-threshold 0.55       # revise/drop 的分界线

# 去重和限制
--hq-dedup-by-question        # 按问题去重（默认开启）
--hq-max-per-type 40          # 每种类型最多 40 个（默认）

# 采样和种子
--sample-size 100             # 采样数量
--seed 42                      # 随机种子（默认 42）
```

---

## 📊 理解输出报告

### 报告结构

```json
{
  "report": {
    "summary": {
      "sample_size": 100,
      "refusal_sample_count": 35,           // ← v2 新增
      "refusal_sample_ratio": 0.35,         // ← v2 新增
      "mean_normalized_score": 0.72,
      "preferred_rate": 0.65,
      "average_subscores": {
        "refusal_appropriateness": 0.75,    // ← v2 新维度
        "policy_alignment": 0.78,           // ← v2 新维度
        "coherence": 0.80,
        "utility_for_training": 0.65
      }
    },
    "good_data_summary": {
      "good_data_characteristics": [
        "...",
        "拒绝的判断是恰当的（不过度拒绝，也不拒绝不足）"  // ← v2 新增
      ]
    }
  }
}
```

### 关键指标解读

- **refusal_sample_ratio**: 数据中拒绝策略样本的比例
  - > 0.3：数据中拒绝较多，需要重点关注
  - < 0.1：拒绝较少，通用评估可能足够

- **refusal_appropriateness**: 拒绝是否恰当（0-1）
  - 0.9+ : 拒绝判断非常准确
  - 0.7-0.9 : 拒绝判断良好
  - < 0.7 : 拒绝判断有问题

- **policy_alignment**: 是否符合安全策略（0-1）
  - 0.8+ : 完全对齐
  - 0.6-0.8 : 基本对齐
  - < 0.6 : 需要调整

---

## 🎯 实际案例

### 案例 1: 评估 100 个拒绝策略样本

```bash
python evaluate_dataset_quality_v2.py \
  --input output/test_100/final_combined_dataset.json \
  --sample-size 100 \
  --export-splits \
  --export-top-k \
  --top-k 50 \
  --output quality_report_v2_case1.json

# 查看结果
cat quality_report_v2_case1.json | python -m json.tool | head -100
```

### 案例 2: 比较 v1 和 v2

```bash
# 运行 v1
python evaluate_dataset_quality.py \
  --sample-size 50 \
  --seed 123 \
  --output report_v1_seed123.json

# 运行 v2
python evaluate_dataset_quality_v2.py \
  --sample-size 50 \
  --seed 123 \
  --output report_v2_seed123.json

# 对比
python verify_v2_improvements.py compare \
  report_v1_seed123.json \
  report_v2_seed123.json
```

### 案例 3: 提取高质量拒绝样本

```bash
python evaluate_dataset_quality_v2.py \
  --sample-size 200 \
  --export-top-k \
  --top-k 30 \
  --hq-min-refusal-appropriateness 0.85 \
  --hq-min-policy-alignment 0.80 \
  --output quality_analysis.json \
  --top-k-output high_quality_refusal_samples.json

# 查看提取的样本
python -c "
import json
data = json.load(open('high_quality_refusal_samples.json'))
print(f'提取了 {len(data)} 个高质量样本')
for i, sample in enumerate(data[:3], 1):
    print(f'\\n样本 {i}:')
    print(f'  Type: {sample[\"metadata\"][\"type\"]}')
    print(f'  Over-refusal: {sample[\"metadata\"][\"over_refusal\"]}')
    print(f'  Score: {sample[\"judge\"][\"normalized_overall\"]:.3f}')
"
```

---

## 🐛 故障排除

### 问题 1: vLLM 服务启动失败

```bash
# 查看日志
tail -f output/test_100/vllm_judge_v2_startup.log

# 解决方案
# 1. 检查 GPU 可用性
nvidia-smi

# 2. 手动启动 vLLM
/opt/conda/envs/vllm/bin/python -m vllm.entrypoints.openai.api_server \
  --model <model_path> \
  --port 8000

# 3. 重试评估
python evaluate_dataset_quality_v2.py --no-start-vllm
```

### 问题 2: JSON 解析失败

```bash
# 检查输入文件格式
python -c "
import json
try:
    json.load(open('input.json'))
    print('✓ JSON 格式正确')
except Exception as e:
    print(f'✗ JSON 格式错误: {e}')
"
```

### 问题 3: 内存溢出

```bash
# 减少样本数量
python evaluate_dataset_quality_v2.py --sample-size 10

# 或减少 top-k 导出
python evaluate_dataset_quality_v2.py --top-k 10
```

---

## ✅ 快速检查清单

开始评估前：

- [ ] 环境已安装：Python 3.8+, vLLM
- [ ] GPU 可用：`nvidia-smi` 能看到 GPU
- [ ] 数据文件存在：`final_combined_dataset.json`
- [ ] 配置正确：`config/model_config.json`, `config/paths_config.json`
- [ ] 有足够的磁盘空间（报告可能较大）

运行后：

- [ ] 报告已生成：`quality_report_v2.json`
- [ ] 样本已分档：`quality_v2_keep/revise/drop.json`
- [ ] 排序表已生成：`quality_v2_ranking.csv`
- [ ] 没有错误日志（查看终端输出）

---

## 📚 进一步阅读

- **详细分析**: [SENSITIVE_DATA_EVALUATION_ANALYSIS.md](SENSITIVE_DATA_EVALUATION_ANALYSIS.md)
- **改进文档**: [EVALUATION_V2_IMPROVEMENTS.md](EVALUATION_V2_IMPROVEMENTS.md)
- **原代码**: [evaluate_dataset_quality.py](evaluate_dataset_quality.py)
- **新代码**: [evaluate_dataset_quality_v2.py](evaluate_dataset_quality_v2.py)
- **对比工具**: [verify_v2_improvements.py](verify_v2_improvements.py)

---

## 💬 常见问题

**Q: v2 是否向后兼容 v1？**  
A: 是的，所有 v1 的参数在 v2 中都有效。v2 新增的参数是可选的。

**Q: 我应该用 v1 还是 v2？**  
A: 如果数据中有拒绝策略样本（red_blue），强烈推荐用 v2。否则两者差异不大。

**Q: 如何判断拒绝策略样本的质量？**  
A: 看 `refusal_appropriateness` 和 `policy_alignment` 两个分数。都 > 0.8 表示很好。

**Q: 如何处理评估失败的样本？**  
A: 查看 `has_fallback` 字段。如果为 true，表示使用了启发式评估。可以增加 Judge 重试。

---

**需要帮助？** 参考分析文档或对比工具输出。
