# 热线机器人 NLP 模型选型与推理加速基准报告（Benchmark Report）

## 1. Phase 2：意图分类三维模型对比

| 组别 | 候选模型 | Macro-F1 | Weighted-F1 | Accuracy | 高危意图 Recall | ASR 噪声集衰减 | 单条 P99 (ms) | Batch=16 QPS | 峰值显存 (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 对照组 1 | `hfl/chinese-roberta-wwm-ext` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 对照组 2 | `hfl/chinese-macbert-base` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 对照组 3 | `iic/nlp_deberta_rex-uninlu_chinese-base` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 跨范式 4a | `Qwen2.5-7B-Instruct (Zero-shot)` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 跨范式 4b | `Qwen2.5-7B-Instruct (QLoRA 4-bit)` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## 2. Phase 3：槽位抽取（NER）Span-F1 对比

| 模型 | 单号 Span-F1 | 手机号码 Span-F1 | 收件人 Span-F1 | 发件人 Span-F1 | 整体 Span-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `hfl/chinese-roberta-wwm-ext` | TBD | TBD | TBD | TBD | TBD |
| `iic/nlp_deberta_rex-uninlu_chinese-base` | TBD | TBD | TBD | TBD | TBD |

## 3. Phase 4：冠军模型推理加速对比（PyTorch vs FP16 vs ONNX Runtime）

- 精度对齐：`max_logits_abs_diff < 1e-3`，`label_agreement > 99.8%`

| Batch Size | PyTorch FP32 (QPS / P99) | PyTorch FP16 (QPS / P99) | ONNX Runtime CUDA (QPS / P99) |
| :--- | ---: | ---: | ---: |
| 1 | TBD | TBD | TBD |
| 8 | TBD | TBD | TBD |
| 16 | TBD | TBD | TBD |
| 32 | TBD | TBD | TBD |
