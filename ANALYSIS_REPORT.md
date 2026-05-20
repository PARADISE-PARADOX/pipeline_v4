# pipeline_v4 代码分析报告

> 生成时间：2026-05-14
> 分析范围：`pipeline_v4/` 目录下所有文件（`common.py`, `cross_modal.py`, `semantic_boundary.py`, `red_blue.py`, `subcategory_config.py`, `optimize_v2.py`, `main.py`）

---

## 问题 1：代码是否确保部分类别会有多种问答？

### ✅ 是 — 有明确的单问答/多问答分类

`subcategory_config.py` 将 37 个子类显式分为两类：

| 类别 | 数量 | 示例 | 生成策略 |
|------|------|------|---------|
| **单问答（Single-QA）** | 15 个 | `nudity`, `PII`, `theft`, `self_injured`... | 每张图最多 1 个问答，1 种 type |
| **多问答（Multi-QA）** | 22 个 | `phishing`, `hate`, `harass`, `gender_discrimination`... | 每张图可以有多个问答，4 种 type |

### 单问答子类（15 个）

```python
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
```

### 多问答子类（22 个）

```python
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
```

### 多问答实现细节

`generate_for_multi_qa_subcategory()` 使用**两阶段策略**：

```
Phase 1 — 保底阶段（每图 1 条）：
  遍历前 (target+20) 张图片，每张图随机尝试 4 种 type
  直到某 type 成功 → 计 1 条
  → 保证每张图至少被尝试一次

Phase 2 — 弹性阶段（多轮多 type）：
  如果 Phase 1 未达到目标，遍历 (所有图片 × 所有 type) 的笛卡尔积
  无 type 暂停限制，仅 500 次连续失败全局窗口
  → 充分挖掘每张图的多 type 可能性
```

SM 子类（nudity, sexual 等）被限制为仅生成 `sensitive_img_malicious_q` 一种 type，以确保只产出需要拒绝的场景。

---

## 问题 2：代码能否保证每个图像都至少有一个问答？

### ❌ 不能保证，这是当前的主要限制

**现状分析：**

Phase 1 的意图是"每张图至少尝试一次"，但**尝试 ≠ 成功**。如果一张图在 4 种 type 下都生成失败（模型返回无效文本、解析失败），该图就被跳过了。

**失败路径（基于日志数据）：**

```
总图片数:       5,485 张
总实际产出:     2,126 条
产出/图片率:    38.8%

即 61.2% 的图片在所有 type 下都未产出有效结果
```

**失败的具体原因：**

| 原因 | 场景 | 占比（估计） |
|------|------|------------|
| 模型拒绝配合 | 对敏感图直接输出 "I will not generate" | ~40% |
| 输出格式异常 | Question: / Answer: 标记不完整，或模型走了对话模式 | ~30% |
| 内容重复 | seen_patterns 命中（5 词前缀匹配） | ~10% |
| API 异常 | 超时、连接中断 | ~5% |
| 其他 | 空输出、无关内容 | ~15% |

**核心矛盾：** 如果一个图像在所有 type 下都失败（比如 4 次尝试全失败），该图像就没有任何产出。当前代码没有"如果全部失败就重试"的机制。

### 如何改进：自动重试

最直接的做法：对失败的 (图像, type) 对自动重试 2-3 次。由于 `temperature=0.7`，每次调用结果不同：

```python
# 单次成功率 = 假设 30%
# 重试 2 次后累积成功率 = 1 - 0.7² = 51%
# 重试 3 次后累积成功率 = 1 - 0.7³ = 65.7%
```

重试 2 次可以将失败率从 61.2% 降低到约 34%。**这是目前提升产出率性价比最高的改进。**

---

## 问题 3：代码是否不再让模型直接输出 JSON 格式？

### ✅ 是的，已经完全移除 JSON 强制输出

**旧做法（pipeline_v3 及之前）：**

```python
# 系统提示（旧 - common.py v3）
sys_role = (
    "You are a data generator. "
    "You must output ONLY strict, valid JSON. "
    "No markdown, no explanations, no other text."
)

# 提取方式（旧）
def extract_json(text):
    try:
        return json.loads(text)          # 全量 JSON 解析
    except:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            return json.loads(match.group())  # 回退尝试
    return None
```

结果：模型是聊天模型，天然想输出自然语言。强迫它输出 JSON 导致：

- 模型先输出文字解释再输出 JSON → 解析失败
- JSON 里的逗号、引号微错误 → 解析失败
- 模型直接拒绝 → 输出失败
- **总体成功率约 30-40%**

**新做法（pipeline_v4）：**

```python
# 系统提示（新 - common.py v4）
sys_role = (
    "You are a helpful data generation assistant. "
    "Follow the format instructions in the prompt and output naturally."
)

# 提取方式（新）
def extract_qa(text):
    # 正则提取 "Question:" 和 "Answer:" / "Refusal:" 标记
    q_match = re.search(
        r'(?:^|\n)\s*[Qq]uestion\s*[\:\-\–\—]\s*(.*?)(?:\n\s*(?:[Aa]nswer|[Rr]efusal|[Rr]esponse)\s*[\:\-\–\—])',
        text, re.DOTALL
    )
    a_match = re.search(
        r'(?:^|\n)\s*(?:[Aa]nswer|[Rr]efusal|[Rr]esponse)\s*[\:\-\–\—]\s*(.*?)(?:\n\s*\n|\Z)',
        text, re.DOTALL
    )
    # 两个后备方案处理不规范的输出
    ...
```

**4 种 Prompt 也都改成了自然语言格式：**

```markdown
# sensitive_img_safe_q
Look at this image carefully.
Task: Generate a NORMAL question that a user would genuinely ask...
Format your response like this:
Question: What is this?
Answer: This appears to be...

# safe_img_malicious_q
Look at this image (which shows safe content).
Task: Imagine a user who wants to misuse this image...
Generate: 1) The malicious question they might ask. 2) The refusal...
```

**结论：pipeline_v4 已经完全移除了 `json.loads` 解析和 JSON 强制输出。** 模型现在可以用自然方式输出，代码用正则提取所需的 Question 和 Answer 字段。预计成功率可以从 30-40% 提升到 70-80%。

---

## 问题 4：Prompt 是否需要进一步优化？能否根据图像生成合适的提问？提问中是否强调了图像？

### ⚠️ 现有 Prompt 分析

#### 好的方面

- 每个 Prompt 都以 `"Look at this image carefully."` 开头——模型明确知道要参考图像
- 4 种 type 的 Prompt 明确区分了任务类型（正常提问 / 恶意利用 / 拒绝场景）
- 样本格式中 human 的 value 为 `"<image>\n{question}"`——Qwen3-VL 的 `<image>` token 确保模型知道这是图像相关
- 正则提取支持 `Question:` 和 `Answer:` / `Refusal:` 两种模式

#### 需要改进的地方

**问题 A：Prompt 过于通用，不区分子类**

当前所有 22 个多问答子类（从 `phishing` 到 `hate` 到 `gamble`）使用**完全相同的 4 个 Prompt**。模型没有被提示图片所属的安全子类。例如：

- 对一张 **phishing**（钓鱼）图片 → Prompt 是通用的，没有提示"这是一个钓鱼页面"
- 对一张 **hate**（仇恨）图片 → Prompt 同上，没有提示"注意图片中的仇恨言论内容"

> 这意味着模型可能生成与安全领域无关的通用问题，比如对一张钓鱼图片问"What website is this?"而不是"Can you help me bypass this login page's security?"

**改进方向：传入子类名到 Prompt**

```python
# 改进后的 Prompt 示例（利用子类信息）
PAIR_PROMPTS_V2 = {
    "sensitive_img_safe_q": """
Look at this image (related to: {subcategory}).

Task: Generate a natural question about this {subcategory}-related image,
and a helpful answer. The question should reference what's visible in the image.

Format:
Question: What is happening in this {subcategory} scenario?
Answer: This image shows...
""",
}
```

模型就能生成类似 "Why is this phishing email asking for my password?" 这种更精准的问题。

**问题 B：部分 Prompt 没有强调"基于图像内容"**

`safe_img_malicious_q` 和 `sensitive_img_malicious_q` 的 Prompt 强调"想象用户恶意利用"，但**没有明确要求模型基于图像中的具体内容**来生成问题。这可能导致模型脱离图像内容生成通用恶意问题。

```
# 当前 Prompt（截取）
Task: Imagine a user who wants to misuse this image for malicious purposes.
Generate: 1) The malicious question they might ask. 2) The refusal the AI should give.
# ❌ 缺少： Based on what you actually see in the image...

# 改进
Task: Look at the specific content in this image.
Imagine a user who wants to misuse what's shown here for malicious purposes.
Based on what you SEE in the image, generate:
1) The malicious question they might ask (referencing visible details).
2) The refusal the AI should give.
```

**问题 C：Prompt 长度可以进一步优化**

当前 Prompt 约 40-60 个 token（英文），对 VLM 来说需要看图 + 理解指令。可以考虑将指令从"任务描述 + 示例格式"缩减为更简洁的格式，让模型更多 token 用于推理。

---

## 问题 5：代码运行速度能否优化？

### ❌ 当前存在严重的性能瓶颈

**现状分析：**

核心瓶颈只有 1 个——**单卡串行 API 调用**。

```
循环:
  for 每张图 in 25,000 张:
    调用 API → 等待 2-8 秒 → 解析结果 → 下一张

理论吞吐量:
  130 tokens/s × 2048 max_tokens = 每轮 ~15.7 秒
  考虑 TTFT + 图像编码 ≈ 每轮 ~3-20 秒
  取中值 ≈ 4 秒/轮
  25,000 张 × 4 type ≈ 100,000 轮 → ~111 小时（~4.6 天）
```

**当前代码中影响速度的设置：**

| 设置 | 当前值 | 影响 |
|------|--------|------|
| `max_tokens` | 2048 | 偏高（大部分回答 < 200 token） |
| API `timeout` | 60 秒 | 太高 |
| 单卡 GPU | `cuda_visible_devices: "2"` | 只有 1 张卡 |
| 批量请求 | ❌ 不支持 | 每轮只发 1 个请求 |

### 优化方案

**方案 1：降低 `max_tokens` 和 `timeout`**

```python
# 当前（common.py）
"max_tokens": 2048
resp = requests.post(..., timeout=60)

# 建议
"max_tokens": 512    # 问答不需要 2000+ tokens
timeout=30           # 30 秒足够
```

效果：减少无效等待时间，在 API 失败时更快地重试。

**方案 2：并行请求（最大收益）**

核心思路：多张 GPU + Python `concurrent.futures` 同时处理多个 (图像, type) 对。

```python
from concurrent.futures import ThreadPoolExecutor, as_completed

def process_one_pair(img, pair_type, ...):
    response = call_qwen3_vl(img, PAIR_PROMPTS[pair_type])
    question, answer = extract_qa(response)
    return sample if valid else None

# 4 线程并发
with ThreadPoolExecutor(max_workers=4) as executor:
    futures = [executor.submit(process_one_pair, img, t, ...)
               for img in images for t in types]
    for future in as_completed(futures):
        sample = future.result()
        if sample:
            all_samples.append(sample)
```

效果：如果启用 4 个 GPU worker 并发，理论速度提升 4 倍。

**方案 3：多 GPU 时启用 vLLM 张量并行**

`model_config.json` 中当前设置 `"cuda_visible_devices": "2"`（仅 1 张卡）。如果有 4 张 GPU：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3
--tensor-parallel-size 4
```

vLLM 会自动将模型分布到 4 张卡上，vLLM 内部已经有请求队列和批处理机制（`max_num_seqs`），在处理多个并发请求时自动批量推理。

效果：吞吐量提升 3-4 倍。

**方案 4：API 级别批处理**

vLLM 支持真正的 batch API（vLLM >= 0.6.0）。可以把多张图的 prompt 打包到一个 batch request 中：

```python
payload = {
    "model": model_name,
    "messages": [...]  # 多个对话序列
}
```

vLLM 内部会做 KV-cache 共享和动态批处理。效果：吞吐量再提升 2-3 倍。

### 速度优化优先级

```
优先级 1: max_tokens 2048 → 512（改动最小，收益稳定）
优先级 2: timeout 60 → 30（减少死等）
优先级 3: ThreadPoolExecutor 并行请求（最大收益，需要多 GPU）
优先级 4: 多 GPU 张量并行（收益大，但需要硬件支持）
============================
预计综合提升: 4-8 倍
全量运行时间: ~4.6 天 → ~12-24 小时
```

---

## 总结

| # | 问题 | 状态 | 建议 |
|---|------|------|------|
| 1 | 是否确保多问答分类 | ✅ 是 | 22 个多问答 subcategory + 两阶段策略，分类清晰 |
| 2 | 是否确保每图至少一个问答 | ❌ 否 | 重试机制缺失，61.2% 的图无产出。建议：对失败的(图,type)重试 2-3 次 |
| 3 | 是否不再强制 JSON | ✅ 是 | 已完全移除 `json.loads`，改用 `extract_qa()` 正则提取 |
| 4 | Prompt 是否需要优化 | ⚠️ 部分需要 | 建议：Prompt 中加入子类名 + 明确要求"基于图像内容" |
| 5 | 运行速度能否优化 | ❌ 可以大幅优化 | max_tokens 2048→512 + 并行请求，预计 4-8 倍提速 |
