"""Phase 6 (Pitfall #5): Scientific Unknown threshold trade-off scanner.

Scans unknown_max_prob across [0.40, 0.80] and reports:
- Rejection rate (% predicted as Unknown)
- Accepted accuracy (accuracy on non-Unknown predictions)
- Coverage-accuracy trade-off table for docs/pitfalls_playbook.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def scan_thresholds(
    probs: np.ndarray,
    y_true: np.ndarray,
    thresholds: list[float] | None = None,
) -> list[dict[str, float]]:
    if thresholds is None:
        thresholds = [round(0.40 + 0.05 * i, 2) for i in range(9)]

    max_probs = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)
    total = len(y_true)
    results: list[dict[str, float]] = []

    for th in thresholds:
        accepted_mask = max_probs >= th
        n_accepted = int(np.sum(accepted_mask))
        rej_rate = (total - n_accepted) / max(total, 1)
        acc_on_accepted = (
            float(np.mean(preds[accepted_mask] == y_true[accepted_mask]))
            if n_accepted > 0
            else 0.0
        )
        results.append(
            {
                "threshold": th,
                "rejection_rate_pct": round(rej_rate * 100.0, 2),
                "coverage_pct": round((1.0 - rej_rate) * 100.0, 2),
                "accepted_accuracy_pct": round(acc_on_accepted * 100.0, 2),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan Unknown threshold trade-off curve on dev set.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dev-file", type=Path, required=True)
    parser.add_argument("--max-seq-length", type=int, default=128)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rows = [json.loads(line) for line in args.dev_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(args.model_dir)).to(device).eval()
    label2id = {str(v): int(k) for k, v in model.config.id2label.items()}

    valid_rows = [r for r in rows if r["label"] in label2id]
    texts = [r["text"] for r in valid_rows]
    y_true = np.array([label2id[r["label"]] for r in valid_rows], dtype=np.int64)

    all_probs = []
    with torch.inference_mode():
        for i in range(0, len(texts), 32):
            enc = tokenizer(
                texts[i : i + 32],
                padding=True,
                truncation=True,
                max_length=args.max_seq_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            all_probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())

    probs = np.concatenate(all_probs, axis=0)
    table = scan_thresholds(probs, y_true)
    print("| Threshold | 拒识拦截率 (%) | 自动化覆盖率 (%) | 非 Unknown 准确率 (%) |")
    print("| ---: | ---: | ---: | ---: |")
    for row in table:
        print(
            f"| {row['threshold']:.2f} | {row['rejection_rate_pct']:.2f}% | "
            f"{row['coverage_pct']:.2f}% | {row['accepted_accuracy_pct']:.2f}% |"
        )


if __name__ == "__main__":
    main()
