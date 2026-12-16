"""Phase 1: Local offline PII desensitization for hotline NLP datasets.

Replaces real customer PII (mainland China mobile numbers, 15-digit waybill
numbers, carrier-prefixed waybills, and person names) with format-preserving
synthetic random values before any data leaves the local machine.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

PHONE_PATTERN = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
WAYBILL_77_PATTERN = re.compile(r"(?<!\d)(77\d{13})(?!\d)")
CARRIER_WAYBILL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])((?:SF|YTO|YT|YD|ZTO|ZT|JT|JD|STO|EMS)\d{10,15})(?![A-Za-z0-9])",
    re.IGNORECASE,
)

SYNTHETIC_SURNAMES = [
    "张", "李", "王", "刘", "陈", "杨", "赵", "黄", "周", "吴",
    "徐", "孙", "胡", "朱", "高", "林", "何", "郭", "马", "罗",
]
SYNTHETIC_GIVEN_CHARS = [
    "伟", "芳", "娜", "敏", "静", "磊", "洋", "勇", "艳", "杰",
    "明", "霞", "强", "军", "平", "刚", "桂", "兰", "浩", "宇",
]

NAME_ENTITY_TYPES = {"收件人", "发件人", "PERSON", "NAME", "sender", "receiver"}


class PIIDesensitizer:
    """Format-preserving, deterministic PII desensitizer."""

    def __init__(
        self,
        seed: int = 42,
        forbidden_names: set[str] | None = None,
        forbidden_phones: set[str] | None = None,
        forbidden_waybills: set[str] | None = None,
    ) -> None:
        self._rng = random.Random(seed)
        self._phone_map: dict[str, str] = {}
        self._waybill_map: dict[str, str] = {}
        self._name_map: dict[str, str] = {}
        self._forbidden_names: set[str] = set(forbidden_names or ())
        self._forbidden_phones: set[str] = set(forbidden_phones or ())
        self._forbidden_waybills: set[str] = set(forbidden_waybills or ())

    def _fake_phone(self, original: str) -> str:
        if original in self._phone_map:
            return self._phone_map[original]
        while True:
            second = self._rng.choice("3456789")
            rest = "".join(self._rng.choices("0123456789", k=9))
            candidate = f"1{second}{rest}"
            if (
                candidate != original
                and candidate not in self._forbidden_phones
                and candidate not in self._phone_map.values()
            ):
                self._phone_map[original] = candidate
                return candidate

    def _fake_waybill(self, original: str) -> str:
        if original in self._waybill_map:
            return self._waybill_map[original]
        prefix_match = re.match(r"^([A-Za-z]+|77)(\d+)$", original)
        prefix = prefix_match.group(1) if prefix_match else "77"
        digits_len = len(prefix_match.group(2)) if prefix_match else max(len(original) - 2, 13)
        while True:
            digits = "".join(self._rng.choices("0123456789", k=digits_len))
            candidate = f"{prefix}{digits}"
            if (
                candidate != original
                and candidate not in self._forbidden_waybills
                and candidate not in self._waybill_map.values()
            ):
                self._waybill_map[original] = candidate
                return candidate

    def _fake_name(self, original: str) -> str:
        if original in self._name_map:
            return self._name_map[original]
        target_len = max(2, min(len(original), 3))
        while True:
            surname = self._rng.choice(SYNTHETIC_SURNAMES)
            given = "".join(self._rng.choices(SYNTHETIC_GIVEN_CHARS, k=target_len - 1))
            candidate = f"{surname}{given}"
            if candidate != original and candidate not in self._forbidden_names:
                self._name_map[original] = candidate
                return candidate

    def desensitize_text(self, text: str) -> str:
        """Replace phone numbers and waybills in plain text while preserving length/format."""
        result = WAYBILL_77_PATTERN.sub(lambda m: self._fake_waybill(m.group(1)), text)
        result = CARRIER_WAYBILL_PATTERN.sub(lambda m: self._fake_waybill(m.group(1)), result)
        result = PHONE_PATTERN.sub(lambda m: self._fake_phone(m.group(1)), result)
        return result

    def desensitize_record(self, record: dict[str, Any]) -> dict[str, Any]:
        """Desensitize a single JSONL record (supports intent & NER entity spans)."""
        out = dict(record)
        text = str(record.get("text", ""))
        entities = record.get("entities")

        if isinstance(entities, list) and entities:
            # First replace name entities using their exact character spans
            chars = list(text)
            new_entities: list[dict[str, Any]] = []
            # Sort by start offset descending to safely replace spans of different lengths
            indexed = sorted(enumerate(entities), key=lambda pair: pair[1]["start"], reverse=True)
            span_deltas: list[tuple[int, int, int]] = []  # (orig_start, orig_end, delta)

            working_text = text
            replaced_values: dict[int, str] = {}

            for idx, ent in indexed:
                ent_type = str(ent.get("type", ""))
                start = int(ent["start"])
                end = int(ent["end"])
                orig_val = working_text[start:end]
                if ent_type in NAME_ENTITY_TYPES and orig_val:
                    fake_val = self._fake_name(orig_val)
                    working_text = working_text[:start] + fake_val + working_text[end:]
                    replaced_values[idx] = fake_val
                    delta = len(fake_val) - (end - start)
                    if delta != 0:
                        span_deltas.append((start, end, delta))

            # Apply regex desensitization (length-preserving for phones & waybills)
            working_text = self.desensitize_text(working_text)

            # Recompute entity spans & values
            for idx, ent in enumerate(entities):
                start = int(ent["start"])
                end = int(ent["end"])
                shift_start = sum(d for s, e, d in span_deltas if e <= start)
                shift_end = sum(d for s, e, d in span_deltas if e <= end)
                if idx in replaced_values:
                    # This span itself changed length
                    own_delta = len(replaced_values[idx]) - (end - start)
                    new_start = start + shift_start
                    new_end = end + shift_start + own_delta
                else:
                    new_start = start + shift_start
                    new_end = end + shift_end

                ent_copy = dict(ent)
                ent_copy["start"] = new_start
                ent_copy["end"] = new_end
                ent_copy["value"] = working_text[new_start:new_end]
                new_entities.append(ent_copy)

            out["text"] = working_text
            out["entities"] = new_entities
        else:
            out["text"] = self.desensitize_text(text)

        return out


def verify_zero_leakage(
    raw_records: list[dict[str, Any]],
    desensitized_records: list[dict[str, Any]],
) -> dict[str, int]:
    """Audit desensitized records to verify zero raw phone/waybill/name PII remains."""
    raw_phones: set[str] = set()
    raw_waybills: set[str] = set()
    raw_names: set[str] = set()

    for rec in raw_records:
        text = str(rec.get("text", ""))
        raw_phones.update(PHONE_PATTERN.findall(text))
        raw_waybills.update(WAYBILL_77_PATTERN.findall(text))
        raw_waybills.update(CARRIER_WAYBILL_PATTERN.findall(text))
        for ent in rec.get("entities", []) or []:
            if str(ent.get("type", "")) in NAME_ENTITY_TYPES:
                val = str(ent.get("value") or text[ent["start"]:ent["end"]])
                if val:
                    raw_names.add(val)

    leaked_phones = 0
    leaked_waybills = 0
    leaked_names = 0

    for rec in desensitized_records:
        text = str(rec.get("text", ""))
        for p in PHONE_PATTERN.findall(text):
            if p in raw_phones:
                leaked_phones += 1
        for w in WAYBILL_77_PATTERN.findall(text) + CARRIER_WAYBILL_PATTERN.findall(text):
            if w in raw_waybills:
                leaked_waybills += 1
        for ent in rec.get("entities", []) or []:
            if str(ent.get("type", "")) in NAME_ENTITY_TYPES:
                val = str(ent.get("value") or text[ent["start"]:ent["end"]])
                if val in raw_names:
                    leaked_names += 1

    return {
        "leaked_phones": leaked_phones,
        "leaked_waybills": leaked_waybills,
        "leaked_names": leaked_names,
        "total_leaked": leaked_phones + leaked_waybills + leaked_names,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline PII desensitization for hotline NLP data.")
    parser.add_argument("--input", type=Path, required=True, help="Raw input JSONL path")
    parser.add_argument("--output", type=Path, required=True, help="Desensitized output JSONL path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    raw_records = load_jsonl(args.input)
    raw_phones: set[str] = set()
    raw_waybills: set[str] = set()
    raw_names: set[str] = set()
    for rec in raw_records:
        txt = str(rec.get("text", ""))
        raw_phones.update(PHONE_PATTERN.findall(txt))
        raw_waybills.update(WAYBILL_77_PATTERN.findall(txt))
        raw_waybills.update(CARRIER_WAYBILL_PATTERN.findall(txt))
        for ent in rec.get("entities", []) or []:
            if str(ent.get("type", "")) in NAME_ENTITY_TYPES:
                raw_names.add(str(ent.get("value") or txt[ent["start"] : ent["end"]]))

    desensitizer = PIIDesensitizer(
        seed=args.seed,
        forbidden_names=raw_names,
        forbidden_phones=raw_phones,
        forbidden_waybills=raw_waybills,
    )
    desensitized = [desensitizer.desensitize_record(r) for r in raw_records]
    audit = verify_zero_leakage(raw_records, desensitized)

    if audit["total_leaked"] > 0:
        raise RuntimeError(f"PII leakage detected after desensitization: {audit}")

    save_jsonl(desensitized, args.output)
    print(f"Desensitized {len(desensitized)} records -> {args.output} | Audit: {audit}")


if __name__ == "__main__":
    main()
