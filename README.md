# Hotline NLP Engine (`hotline-nlp`)

生产级物流/快递呼叫中心热线机器人 NLP 引擎（意图识别 + 槽位提取），基于 `FastAPI`、`PyTorch`、`ONNX Runtime` 与无锁动态攒批队列构建。

## 目录结构

- `configs/`：YAML 配置与 Prometheus 抓取配置
- `data_pipeline/`：Phase 1 离线数据工程（PII 隐私脱敏、EDA 体检与冲突清洗、防泄露分层切分 + ASR 噪声构造）
- `benchmarks/`：Phase 2~4 模型对比微调（RoBERTa / MacBERT / DeBERTa-v2 / Qwen2.5-7B）、NER 微调、ONNX 导出压测与 HTTP 高并发压测
- `src/hotline_nlp/`：Phase 5 生产级推理引擎、无锁动态攒批队列、后处理与物流规则引擎、FastAPI 服务及加固版训练调度服务
- `tests/`：全量单元测试与高并发队列隔离测试
- `docs/`：EDA 报告、模型选型基准报告、六大踩坑实录手册

## 快速开始

### 1. 本地开发与单测（CPU）

```bash
# 运行全量单测
pytest tests/ -v

# 启动本地开发服务（默认 mock 后端，无需 GPU 即可联调接口与监控）
PYTHONPATH=src uvicorn hotline_nlp.api.app:create_app --factory --host 127.0.0.1 --port 9042
```

### 2. 云端 GPU（AutoDL / PAI）环境初始化

```bash
export MODELSCOPE_CACHE=/root/autodl-tmp/modelscope_cache
export HF_HOME=/root/autodl-tmp/hf_cache
pip install -e ".[train,gpu,dev]"
```

### 3. 数据工程流水线（本地离线执行）

```bash
python data_pipeline/desensitize.py --input data/raw/intent.jsonl --output data/desensitized/intent.jsonl
python data_pipeline/eda_and_clean.py --input data/desensitized/intent.jsonl --output data/desensitized/intent_clean.jsonl --report docs/eda_report.md
python data_pipeline/build_splits.py --input data/desensitized/intent_clean.jsonl --output-dir data/splits/intent
```
