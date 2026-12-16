"""Phase 1: Leak-free stratified train/dev/test splitting + ASR noise test set builder."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

# Common Chinese logistics ASR homophone confusions
ASR_HOMOPHONE_MAP: dict[str, list[str]] = {
    "快递": ["快第", "快地"],
    "运单": ["云单", "韵单"],
    "单号": ["但号", "丹号"],
    "投诉": ["头诉", "投素"],
    "签收": ["千收", "前收"],
    "寄件": ["记件", "季件"],
    "收件": ["手件", "首件"],
    "派送": ["排送", "拍送"],
    "催促": ["吹促", "翠促"],
    "人工": ["人公", "任工"],
    "网点": ["往点", "王点"],
    "理赔": ["里赔", "礼赔"],
    "破损": ["坡损", "婆损"],
    "遗失": ["一失", "移失"],
    "地址": ["第址", "地止"],
}

PUNCT_RE = re.compile(r"[，。！？、；：,.!?;:]+")
SPOKEN_FILLERS = ["那个", "嗯", "就是", "呃"]


def inject_asr_noise(text: str, rng: random.Random) -> str:
    """Simulate ASR noise: strip punctuation, inject homophone typos and spoken fillers."""
    noisy = PUNCT_RE.sub("", text)

    # Apply 1-2 homophone substitutions if present
    candidates = [k for k in ASR_HOMOPHONE_MAP if k in noisy]
    if candidates:
        k = rng.choice(candidates)
        noisy = noisy.replace(k, rng.choice(ASR_HOMOPHONE_MAP[k]), 1)

    # Occasionally prepend a spoken filler or repeat a word
    if rng.random() < 0.35:
        filler = rng.choice(SPOKEN_FILLERS)
        noisy = f"{filler}{noisy}"

    return noisy


def stratified_split_leak_free(
    records: list[dict[str, Any]],
    *,
    text_key: str = "text",
    label_key: str = "label",
    train_ratio: float = 0.8,
    dev_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate by text first, then perform stratified train/dev/test split with zero leakage."""
    rng = random.Random(seed)

    # Strict deduplication by normalized text before splitting
    seen_texts: set[str] = set()
    unique_records: list[dict[str, Any]] = []
    for rec in records:
        txt = str(rec[text_key]).strip()
        if txt in seen_texts:
            continue
        seen_texts.add(txt)
        unique_records.append(rec)

    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in unique_records:
        by_label[str(rec[label_key])].append(rec)

    train: list[dict[str, Any]] = []
    dev: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []

    for label in sorted(by_label.keys()):
        items = list(by_label[label])
        rng.shuffle(items)
        n = len(items)
        if n == 1:
            train.extend(items)
        elif n == 2:
            train.append(items[0])
            test.append(items[1])
        else:
            n_train = max(1, int(round(n * train_ratio)))
            n_dev = max(1, int(round(n * dev_ratio)))
            if n_train + n_dev >= n:
                n_train = max(1, n - 2)
                n_dev = 1
            train.extend(items[:n_train])
            dev.extend(items[n_train : n_train + n_dev])
            test.extend(items[n_train + n_dev :])

    rng.shuffle(train)
    rng.shuffle(dev)
    rng.shuffle(test)

    # Zero-leakage invariant check
    train_set = {r[text_key] for r in train}
    dev_set = {r[text_key] for r in dev}
    test_set = {r[text_key] for r in test}
    assert not (train_set & dev_set), "Data leakage between train and dev!"
    assert not (train_set & test_set), "Data leakage between train and test!"
    assert not (dev_set & test_set), "Data leakage between dev and test!"

    return train, dev, test


def build_asr_noise_set(
    test_records: list[dict[str, Any]],
    *,
    text_key: str = "text",
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    noisy_records: list[dict[str, Any]] = []
    for rec in test_records:
        copy = dict(rec)
        copy["clean_text"] = rec[text_key]
        copy[text_key] = inject_asr_noise(str(rec[text_key]), rng)
        noisy_records.append(copy)
    return noisy_records


def _save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free train/dev/test splits and ASR noise test set.")
    parser.add_argument("--input", type=Path, required=True, help="Cleaned input JSONL path")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for splits")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records: list[dict[str, Any]] = []
    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    train, dev, test = stratified_split_leak_free(records, seed=args.seed)
    test_asr = build_asr_noise_set(test, seed=args.seed)

    _save_jsonl(train, args.output_dir / "train.jsonl")
    _save_jsonl(dev, args.output_dir / "dev.jsonl")
    _save_jsonl(test, args.output_dir / "test.jsonl")
    _save_jsonl(test_asr, args.output_dir / "test_asr_noise.jsonl")
    print(
        f"Splits built in {args.output_dir}: "
        f"train={len(train)}, dev={len(dev)}, test={len(test)}, test_asr={len(test_asr)}"
    )


if __name__ == "__main__":
    main()
