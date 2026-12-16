"""Phase 1: Exploratory Data Analysis (EDA), conflict arbitration, and deduplication."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Strip zero-width characters and collapse abnormal whitespace."""
    cleaned = ZERO_WIDTH_RE.sub("", text)
    cleaned = MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


@dataclass
class EDASummary:
    total_raw: int
    total_cleaned: int
    empty_dropped: int
    exact_duplicates_removed: int
    conflict_texts_count: int
    conflict_tie_dropped: int
    num_classes: int
    tail_classes: list[tuple[str, int]] = field(default_factory=list)
    length_p50: float = 0.0
    length_p95: float = 0.0
    length_p99: float = 0.0
    length_max: int = 0
    over_max_seq_pct: float = 0.0
    conflict_examples: list[dict[str, Any]] = field(default_factory=list)
    label_counts: dict[str, int] = field(default_factory=dict)


def analyze_and_clean(
    records: list[dict[str, Any]],
    *,
    text_key: str = "text",
    label_key: str = "label",
    max_seq_length: int = 128,
    tail_threshold: int = 30,
    drop_ties: bool = True,
) -> tuple[list[dict[str, Any]], EDASummary]:
    """Normalize text, detect/arbitrate conflicting labels, deduplicate, and compute EDA stats."""
    total_raw = len(records)
    empty_dropped = 0
    text_to_labels: dict[str, list[str]] = defaultdict(list)

    for rec in records:
        norm = normalize_text(str(rec.get(text_key, "")))
        label = str(rec.get(label_key, "")).strip()
        if not norm or not label:
            empty_dropped += 1
            continue
        text_to_labels[norm].append(label)

    cleaned: list[dict[str, Any]] = []
    exact_duplicates_removed = 0
    conflict_texts_count = 0
    conflict_tie_dropped = 0
    conflict_examples: list[dict[str, Any]] = []

    for norm_text, labels in text_to_labels.items():
        counter = Counter(labels)
        if len(counter) == 1:
            label = labels[0]
            exact_duplicates_removed += len(labels) - 1
            cleaned.append({text_key: norm_text, label_key: label})
        else:
            conflict_texts_count += 1
            most_common = counter.most_common()
            if len(conflict_examples) < 10:
                conflict_examples.append({"text": norm_text, "labels": dict(counter)})
            # Majority vote arbitration
            if len(most_common) >= 2 and most_common[0][1] == most_common[1][1]:
                if drop_ties:
                    conflict_tie_dropped += 1
                    continue
            winner = most_common[0][0]
            exact_duplicates_removed += len(labels) - 1
            cleaned.append({text_key: norm_text, label_key: winner})

    lengths = np.array([len(r[text_key]) for r in cleaned], dtype=np.int32) if cleaned else np.array([0])
    label_counter = Counter(r[label_key] for r in cleaned)
    tail_classes = sorted(
        [(lbl, cnt) for lbl, cnt in label_counter.items() if cnt < tail_threshold],
        key=lambda x: x[1],
    )

    summary = EDASummary(
        total_raw=total_raw,
        total_cleaned=len(cleaned),
        empty_dropped=empty_dropped,
        exact_duplicates_removed=exact_duplicates_removed,
        conflict_texts_count=conflict_texts_count,
        conflict_tie_dropped=conflict_tie_dropped,
        num_classes=len(label_counter),
        tail_classes=tail_classes,
        length_p50=float(np.percentile(lengths, 50)),
        length_p95=float(np.percentile(lengths, 95)),
        length_p99=float(np.percentile(lengths, 99)),
        length_max=int(np.max(lengths)),
        over_max_seq_pct=float(np.mean(lengths > max_seq_length) * 100.0) if cleaned else 0.0,
        conflict_examples=conflict_examples,
        label_counts=dict(label_counter.most_common()),
    )
    return cleaned, summary


def render_eda_markdown(summary: EDASummary, max_seq_length: int = 128) -> str:
    """Render EDA summary into a Markdown report."""
    lines = [
        "# 数据体检与清洗报告（EDA Report）",
        "",
        "## 1. 数据清洗总览",
        "",
        "| 指标 | 数值 |",
        "| :--- | ---: |",
        f"| 原始样本总量 | {summary.total_raw} |",
        f"| 空文本/空标签丢弃 | {summary.empty_dropped} |",
        f"| 重复样本去重数 | {summary.exact_duplicates_removed} |",
        f"| 同句异标冲突句数 | {summary.conflict_texts_count} |",
        f"| 平票无法仲裁丢弃 | {summary.conflict_tie_dropped} |",
        f"| 清洗后唯一有效样本 | {summary.total_cleaned} |",
        f"| 类别总数 | {summary.num_classes} |",
        "",
        "## 2. 文本长度分布",
        "",
        f"- **P50**: {summary.length_p50:.1f} 字符",
        f"- **P95**: {summary.length_p95:.1f} 字符",
        f"- **P99**: {summary.length_p99:.1f} 字符",
        f"- **Max**: {summary.length_max} 字符",
        f"- **超过 `max_seq_length={max_seq_length}` 比例**: {summary.over_max_seq_pct:.2f}%",
        "",
        "## 3. 长尾类别统计（样本数 < 30）",
        "",
    ]
    if summary.tail_classes:
        lines.append("| 类别 | 样本数 |")
        lines.append("| :--- | ---: |")
        for lbl, cnt in summary.tail_classes:
            lines.append(f"| {lbl} | {cnt} |")
    else:
        lines.append("无长尾冷门类别。")

    lines.extend(["", "## 4. 同句异标冲突示例（Top 10）", ""])
    if summary.conflict_examples:
        lines.append("| 文本 | 冲突标注分布 |")
        lines.append("| :--- | :--- |")
        for ex in summary.conflict_examples:
            lines.append(f"| {ex['text']} | `{ex['labels']}` |")
    else:
        lines.append("未检测到同句异标冲突。")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA, deduplication, and conflict cleaning.")
    parser.add_argument("--input", type=Path, required=True, help="Desensitized input JSONL path")
    parser.add_argument("--output", type=Path, required=True, help="Cleaned output JSONL path")
    parser.add_argument("--report", type=Path, default=Path("docs/eda_report.md"), help="EDA Markdown report path")
    parser.add_argument("--max-seq-length", type=int, default=128)
    args = parser.parse_args()

    records: list[dict[str, Any]] = []
    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    cleaned, summary = analyze_and_clean(records, max_seq_length=args.max_seq_length)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for rec in cleaned:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_eda_markdown(summary, args.max_seq_length), encoding="utf-8")
    print(f"Cleaned {summary.total_raw} -> {summary.total_cleaned} records. Report saved to {args.report}")


if __name__ == "__main__":
    main()
