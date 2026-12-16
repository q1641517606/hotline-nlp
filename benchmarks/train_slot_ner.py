"""Phase 3: Unified multi-backbone BIO Slot Extraction (NER) fine-tuning & seqeval Span-F1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

ENTITY_TYPES = ["单号", "手机号码", "收件人", "发件人"]


def build_bio_label_list(entity_types: list[str] = ENTITY_TYPES) -> list[str]:
    labels = ["O"]
    for ent in entity_types:
        labels.append(f"B-{ent}")
        labels.append(f"I-{ent}")
    return labels


def char_spans_to_bio(text: str, entities: list[dict[str, Any]]) -> list[str]:
    """Convert character-level entity spans into per-character BIO tags."""
    tags = ["O"] * len(text)
    for ent in entities:
        start, end, ent_type = int(ent["start"]), int(ent["end"]), str(ent["type"])
        if 0 <= start < end <= len(text):
            tags[start] = f"B-{ent_type}"
            for i in range(start + 1, end):
                tags[i] = f"I-{ent_type}"
    return tags


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate BIO Slot Extraction NER model.")
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--dev-file", type=Path, required=True)
    parser.add_argument("--test-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from seqeval.metrics import classification_report, f1_score
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
    )

    label_list = build_bio_label_list()
    label2id = {lbl: idx for idx, lbl in enumerate(label_list)}
    id2label = {idx: lbl for idx, lbl in enumerate(label_list)}

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def _encode_rows(rows: list[dict[str, Any]]) -> Dataset:
        processed = []
        for r in rows:
            text = r["text"]
            char_tags = char_spans_to_bio(text, r.get("entities", []))
            enc = tokenizer(
                text,
                truncation=True,
                max_length=args.max_seq_length,
                return_offsets_mapping=True,
            )
            offsets = enc.pop("offset_mapping")
            token_labels = []
            for start, end in offsets:
                if start == end or start >= len(char_tags):
                    token_labels.append(-100)
                else:
                    tag = char_tags[start]
                    token_labels.append(label2id.get(tag, 0))
            enc["labels"] = token_labels
            processed.append(enc)
        return Dataset.from_list(processed)

    train_ds = _encode_rows(load_jsonl(args.train_file))
    dev_ds = _encode_rows(load_jsonl(args.dev_file))
    test_ds = _encode_rows(load_jsonl(args.test_file))

    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=len(label_list),
        id2label=id2label,
        label2id=label2id,
    )

    def _compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        true_seqs, pred_seqs = [], []
        for p_seq, l_seq in zip(preds, labels):
            t_tags, p_tags = [], []
            for p_id, l_id in zip(p_seq, l_seq):
                if l_id != -100:
                    t_tags.append(id2label[int(l_id)])
                    p_tags.append(id2label[int(p_id)])
            true_seqs.append(t_tags)
            pred_seqs.append(p_tags)
        return {"span_f1": round(float(f1_score(true_seqs, pred_seqs)), 4)}

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        fp16=args.fp16 and torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="span_f1",
        greater_is_better=True,
        seed=args.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=_compute_metrics,
    )

    trainer.train()
    trainer.save_model(str(args.output_dir / "best_model"))
    tokenizer.save_pretrained(str(args.output_dir / "best_model"))

    test_out = trainer.predict(test_ds)
    preds = np.argmax(test_out.predictions, axis=-1)
    true_seqs, pred_seqs = [], []
    for p_seq, l_seq in zip(preds, test_out.label_ids):
        t_tags, p_tags = [], []
        for p_id, l_id in zip(p_seq, l_seq):
            if l_id != -100:
                t_tags.append(id2label[int(l_id)])
                p_tags.append(id2label[int(p_id)])
        true_seqs.append(t_tags)
        pred_seqs.append(p_tags)

    seqeval_report = classification_report(true_seqs, pred_seqs, output_dict=True)
    report_path = args.output_dir / "ner_eval_report.json"
    report_path.write_text(json.dumps(seqeval_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(seqeval_report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
