#!/usr/bin/env bash
# AutoDL / Cloud GPU one-click runner for Phase 2 -> Phase 3 -> Phase 4
# Usage:
#   bash scripts/run_cloud_benchmarks.sh              # Run Phase 2 encoders + Phase 3 NER + Phase 4 ONNX
#   bash scripts/run_cloud_benchmarks.sh --with-qwen  # Also run Qwen2.5-7B-Instruct Zero-shot baseline

set -euo pipefail

WITH_QWEN="${1:-}"

# 1. Point HF / ModelScope caches to AutoDL data disk if present
if [ -d "/root/autodl-tmp" ]; then
  export MODELSCOPE_CACHE="/root/autodl-tmp/modelscope_cache"
  export HF_HOME="/root/autodl-tmp/hf_cache"
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  mkdir -p "$MODELSCOPE_CACHE" "$HF_HOME"
fi

echo "=== [Phase 0] GPU & Environment Check ==="
nvidia-smi || true
python3 -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

INTENT_DIR="data/splits/intent"
SLOT_DIR="data/splits/slot"
OUT_DIR="outputs"
mkdir -p "$OUT_DIR"

echo "=== [Phase 2] Intent Classification Encoder Benchmarks ==="
python3 benchmarks/train_intent_encoder.py \
  --model-name hfl/chinese-roberta-wwm-ext \
  --train-file "$INTENT_DIR/train.jsonl" \
  --dev-file "$INTENT_DIR/dev.jsonl" \
  --test-file "$INTENT_DIR/test.jsonl" \
  --asr-test-file "$INTENT_DIR/test_asr_noise.jsonl" \
  --output-dir "$OUT_DIR/intent_roberta" \
  --epochs 5 --batch-size 32 --lr 2e-5 --fp16

python3 benchmarks/train_intent_encoder.py \
  --model-name hfl/chinese-macbert-base \
  --train-file "$INTENT_DIR/train.jsonl" \
  --dev-file "$INTENT_DIR/dev.jsonl" \
  --test-file "$INTENT_DIR/test.jsonl" \
  --asr-test-file "$INTENT_DIR/test_asr_noise.jsonl" \
  --output-dir "$OUT_DIR/intent_macbert" \
  --epochs 5 --batch-size 32 --lr 2e-5 --fp16

python3 benchmarks/train_intent_encoder.py \
  --model-name iic/nlp_deberta_rex-uninlu_chinese-base \
  --train-file "$INTENT_DIR/train.jsonl" \
  --dev-file "$INTENT_DIR/dev.jsonl" \
  --test-file "$INTENT_DIR/test.jsonl" \
  --asr-test-file "$INTENT_DIR/test_asr_noise.jsonl" \
  --output-dir "$OUT_DIR/intent_deberta" \
  --epochs 5 --batch-size 32 --lr 2e-5 --fp16

if [ "$WITH_QWEN" = "--with-qwen" ]; then
  echo "=== [Phase 2b] Qwen2.5-7B-Instruct Zero-shot Cross-Paradigm Baseline ==="
  python3 benchmarks/eval_qwen_llm.py \
    --model-name Qwen/Qwen2.5-7B-Instruct \
    --test-file "$INTENT_DIR/test.jsonl" \
    --output-file "$OUT_DIR/qwen_zeroshot.json" \
    --load-in-4bit
fi

echo "=== [Phase 3] Slot Extraction (NER) Encoder Benchmarks ==="
python3 benchmarks/train_slot_ner.py \
  --model-name hfl/chinese-roberta-wwm-ext \
  --train-file "$SLOT_DIR/train.jsonl" \
  --dev-file "$SLOT_DIR/dev.jsonl" \
  --test-file "$SLOT_DIR/test.jsonl" \
  --output-dir "$OUT_DIR/slot_roberta" \
  --epochs 8 --batch-size 32 --lr 3e-5 --fp16

python3 benchmarks/train_slot_ner.py \
  --model-name iic/nlp_deberta_rex-uninlu_chinese-base \
  --train-file "$SLOT_DIR/train.jsonl" \
  --dev-file "$SLOT_DIR/dev.jsonl" \
  --test-file "$SLOT_DIR/test.jsonl" \
  --output-dir "$OUT_DIR/slot_deberta" \
  --epochs 8 --batch-size 32 --lr 3e-5 --fp16

echo "=== [Phase 4] Dynamic-Axis ONNX Export & Benchmark (Best Intent Model) ==="
BEST_MODEL_DIR=$(python3 -c '
import json
from pathlib import Path
candidates = [
    Path("outputs/intent_roberta"),
    Path("outputs/intent_macbert"),
    Path("outputs/intent_deberta"),
]
best_dir, best_f1 = candidates[0], -1.0
for c in candidates:
    r = c / "eval_report.json"
    if r.exists():
        f1 = json.loads(r.read_text())["test_metrics"]["macro_f1"]
        if f1 > best_f1:
            best_f1, best_dir = f1, c
print(best_dir / "best_model")
')

echo "Champion intent model selected: $BEST_MODEL_DIR"
python3 benchmarks/export_onnx_bench.py \
  --model-dir "$BEST_MODEL_DIR" \
  --onnx-path "$OUT_DIR/champion_intent.onnx" \
  --output-report "$OUT_DIR/onnx_bench.json"

echo "=== [Summary] Generating docs/benchmark_report.md ==="
python3 benchmarks/summarize_reports.py --outputs-dir "$OUT_DIR" --report-path docs/benchmark_report.md

echo "=== ALL DONE! Copy models & docs/benchmark_report.md back to local ==="
