"""Phase 2: Unified multi-backbone intent classification trainer & evaluator.

Supports RoBERTa-wwm-ext, MacBERT-base, DeBERTa-v2 (RexUniNLU), etc.
Evaluates Macro-F1, Weighted-F1, Accuracy, high-risk Recall, ASR noise drop,
Top-10 confusion pairs, P50/P99 latency, Batch=16 QPS, and peak GPU memory.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def compute_intent_metrics(
    y_true: list[int],
    y_pred: list[int],
    id2label: dict[int, str],
    high_risk_keywords: tuple[str, ...] = ("转人工", "投诉"),
) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, f1_score, recall_score

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))

    # High-risk intent recall
    high_risk_recall: dict[str, float] = {}
    per_class_recall = recall_score(
        y_true, y_pred, labels=sorted(id2label.keys()), average=None, zero_division=0
    )
    for idx, label_id in enumerate(sorted(id2label.keys())):
        name = id2label[label_id]
        if any(kw in name for kw in high_risk_keywords):
            high_risk_recall[name] = round(float(per_class_recall[idx]), 4)

    # Top-10 confusion pairs
    confusions = Counter(
        (id2label[t], id2label[p]) for t, p in zip(y_true, y_pred) if t != p
    )
    top10_confusions = [
        {"true": t, "pred": p, "count": cnt}
        for (t, p), cnt in confusions.most_common(10)
    ]

    return {
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "accuracy": round(acc, 4),
        "high_risk_recall": high_risk_recall,
        "top10_confusions": top10_confusions,
    }


def benchmark_inference_speed(
    model: Any,
    tokenizer: Any,
    sample_texts: list[str],
    device: Any,
    max_seq_length: int = 128,
) -> dict[str, float]:
    import torch

    model.eval()
    # Warmup
    with torch.inference_mode():
        for _ in range(5):
            enc = tokenizer(sample_texts[:1], padding=True, truncation=True, max_length=max_seq_length, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            _ = model(**enc)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    # Single-sample latency
    latencies_ms: list[float] = []
    with torch.inference_mode():
        for text in sample_texts[:100]:
            enc = tokenizer([text], padding=True, truncation=True, max_length=max_seq_length, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            t0 = time.perf_counter()
            _ = model(**enc)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # Batch=16 throughput
    batch_texts = (sample_texts * 16)[:16]
    enc16 = tokenizer(batch_texts, padding=True, truncation=True, max_length=max_seq_length, return_tensors="pt")
    enc16 = {k: v.to(device) for k, v in enc16.items()}
    iters = 50
    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(iters):
            _ = model(**enc16)
        if device.type == "cuda":
            torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    qps_b16 = (iters * 16) / max(total_s, 1e-6)

    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        if device.type == "cuda"
        else 0.0
    )

    return {
        "single_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "single_p99_ms": round(float(np.percentile(latencies_ms, 99)), 2),
        "batch16_qps": round(float(qps_b16), 2),
        "peak_gpu_mem_mb": round(float(peak_mem_mb), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate intent classification encoder.")
    parser.add_argument("--model-name", type=str, required=True, help="HF/ModelScope model name or local path")
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--dev-file", type=Path, required=True)
    parser.add_argument("--test-file", type=Path, required=True)
    parser.add_argument("--asr-test-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    train_rows = load_jsonl(args.train_file)
    dev_rows = load_jsonl(args.dev_file)
    test_rows = load_jsonl(args.test_file)

    labels = sorted({r["label"] for r in train_rows})
    label2id = {lbl: idx for idx, lbl in enumerate(labels)}
    id2label = {idx: lbl for idx, lbl in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def _to_dataset(rows: list[dict[str, Any]]) -> Dataset:
        ds = Dataset.from_list(
            [{"text": r["text"], "label": label2id[r["label"]]} for r in rows if r["label"] in label2id]
        )
        return ds.map(
            lambda batch: tokenizer(batch["text"], truncation=True, max_length=args.max_seq_length),
            batched=True,
        )

    train_ds = _to_dataset(train_rows)
    dev_ds = _to_dataset(dev_rows)
    test_ds = _to_dataset(test_rows)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    def _compute_eval(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        logits, y_true = eval_pred
        y_pred = np.argmax(logits, axis=-1).tolist()
        metrics = compute_intent_metrics(y_true.tolist(), y_pred, id2label)
        return {
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "accuracy": metrics["accuracy"],
        }

    train_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.grad_accum_steps,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        fp16=args.fp16 and torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        seed=args.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        tokenizer=tokenizer,
        compute_metrics=_compute_eval,
    )

    trainer.train()
    trainer.save_model(str(args.output_dir / "best_model"))
    tokenizer.save_pretrained(str(args.output_dir / "best_model"))

    # Evaluate on clean test set
    test_out = trainer.predict(test_ds)
    test_preds = np.argmax(test_out.predictions, axis=-1).tolist()
    test_metrics = compute_intent_metrics(test_out.label_ids.tolist(), test_preds, id2label)

    report: dict[str, Any] = {
        "model_name": args.model_name,
        "test_metrics": test_metrics,
    }

    # Evaluate on ASR noise test set if provided
    if args.asr_test_file and args.asr_test_file.exists():
        asr_rows = load_jsonl(args.asr_test_file)
        asr_ds = _to_dataset(asr_rows)
        asr_out = trainer.predict(asr_ds)
        asr_preds = np.argmax(asr_out.predictions, axis=-1).tolist()
        asr_metrics = compute_intent_metrics(asr_out.label_ids.tolist(), asr_preds, id2label)
        report["asr_metrics"] = asr_metrics
        report["asr_macro_f1_drop"] = round(test_metrics["macro_f1"] - asr_metrics["macro_f1"], 4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    report["performance"] = benchmark_inference_speed(
        model, tokenizer, [r["text"] for r in test_rows], device, args.max_seq_length
    )

    report_path = args.output_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
