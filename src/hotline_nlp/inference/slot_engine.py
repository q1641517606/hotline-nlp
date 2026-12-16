"""Modular Slot Extraction (NER) engine + pure-function logistics post-processing pipeline.

Replaces the legacy monolithic post-processing script with 4 composable, unit-testable stages:
1. merge_bio_spans: BIO tag sequence -> character-offset entity spans
2. filter_low_confidence: remove noisy spans below threshold
3. expand_waybill_boundaries: complete contiguous digits & carrier prefixes (SF/YT/YD/ZT/JT/77...)
4. validate_and_disambiguate_slots: guard against ID-card misreads & phone/waybill confusion
"""

from __future__ import annotations

import logging
import re
from typing import Any, Sequence

from pydantic import BaseModel

from hotline_nlp.config import InferenceConfig, SlotModelConfig

logger = logging.getLogger(__name__)

# Logistics & PII regex patterns
ID_CARD_RE = re.compile(r"(?<!\d)([1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx])(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
CARRIER_WAYBILL_RE = re.compile(r"(?<![A-Za-z0-9])((?:SF|YTO|YT|YD|ZTO|ZT|JT|JD|STO|EMS)\d{10,15})(?![A-Za-z0-9])", re.IGNORECASE)
NUMERIC_WAYBILL_RE = re.compile(r"(?<!\d)((?:77|75|78|73|43|31|98)\d{10,15})(?!\d)")
GENERIC_LONG_WAYBILL_RE = re.compile(r"(?<!\d)(\d{12,16})(?!\d)")

WAYBILL_TYPES = {"单号", "运单号", "WAYBILL"}
PHONE_TYPES = {"手机号码", "手机号", "PHONE"}


class SlotEntity(BaseModel):
    type: str
    value: str
    start: int
    end: int
    confidence: float
    source: str = "model"  # "model" | "rule" | "model+rule"


def merge_bio_spans(
    text: str,
    offsets: Sequence[tuple[int, int]],
    tags: Sequence[str],
    scores: Sequence[float],
) -> list[SlotEntity]:
    """Stage 1: Merge token-level BIO tags into character-aligned SlotEntity spans."""
    spans: list[SlotEntity] = []
    cur_type: str | None = None
    cur_start: int = -1
    cur_end: int = -1
    cur_scores: list[float] = []

    def _flush() -> None:
        nonlocal cur_type, cur_start, cur_end, cur_scores
        if cur_type is not None and cur_start >= 0 and cur_end > cur_start:
            val = text[cur_start:cur_end]
            if val.strip():
                avg_score = sum(cur_scores) / max(len(cur_scores), 1)
                spans.append(
                    SlotEntity(
                        type=cur_type,
                        value=val,
                        start=cur_start,
                        end=cur_end,
                        confidence=round(float(avg_score), 6),
                        source="model",
                    )
                )
        cur_type = None
        cur_start = -1
        cur_end = -1
        cur_scores = []

    for (start, end), tag, score in zip(offsets, tags, scores):
        if start == end:
            # Special token (e.g. [CLS], [SEP], [PAD])
            _flush()
            continue

        if tag == "O" or "-" not in tag:
            _flush()
            continue

        prefix, ent_type = tag.split("-", 1)
        if prefix == "B":
            _flush()
            cur_type = ent_type
            cur_start = start
            cur_end = end
            cur_scores = [float(score)]
        elif prefix == "I" and cur_type == ent_type:
            cur_end = max(cur_end, end)
            cur_scores.append(float(score))
        else:
            # Orphan I- tag starts a new span gracefully
            _flush()
            cur_type = ent_type
            cur_start = start
            cur_end = end
            cur_scores = [float(score)]

    _flush()
    return spans


def filter_low_confidence(spans: Sequence[SlotEntity], min_confidence: float = 0.5) -> list[SlotEntity]:
    """Stage 2: Filter out low-confidence model predictions."""
    return [s for s in spans if s.confidence >= min_confidence]


def _is_inside_id_card(start: int, end: int, id_card_ranges: list[tuple[int, int]]) -> bool:
    return any(s <= start and end <= e for s, e in id_card_ranges)


def expand_waybill_boundaries(text: str, spans: Sequence[SlotEntity]) -> list[SlotEntity]:
    """Stage 3: Complete truncated waybill digits & carrier prefixes (e.g. SF/YT/77...)."""
    id_card_ranges = [(m.start(1), m.end(1)) for m in ID_CARD_RE.finditer(text)]
    expanded: list[SlotEntity] = []

    for span in spans:
        if span.type not in WAYBILL_TYPES:
            expanded.append(span)
            continue

        start, end = span.start, span.end
        # Expand right across contiguous digits
        while end < len(text) and text[end].isdigit():
            end += 1
        # Expand left across contiguous digits
        while start > 0 and text[start - 1].isdigit():
            start -= 1
        # Expand left across known 2-3 letter carrier prefixes immediately preceding digits
        prefix_window = text[max(0, start - 3) : start].upper()
        for prefix in ("YTO", "ZTO", "STO", "EMS", "SF", "YT", "YD", "ZT", "JT", "JD"):
            if prefix_window.endswith(prefix):
                start -= len(prefix)
                break

        if _is_inside_id_card(start, end, id_card_ranges):
            continue

        new_val = text[start:end]
        changed = (start != span.start) or (end != span.end)
        expanded.append(
            SlotEntity(
                type=span.type,
                value=new_val,
                start=start,
                end=end,
                confidence=span.confidence,
                source="model+rule" if changed else span.source,
            )
        )

    return expanded


def validate_and_disambiguate_slots(
    text: str,
    spans: Sequence[SlotEntity],
    *,
    extract_regex_fallbacks: bool = True,
) -> list[SlotEntity]:
    """Stage 4: Prevent ID-card misreads, disambiguate phones vs waybills, and deduplicate."""
    id_card_ranges = [(m.start(1), m.end(1)) for m in ID_CARD_RE.finditer(text)]
    cleaned: list[SlotEntity] = []

    for span in spans:
        if _is_inside_id_card(span.start, span.end, id_card_ranges):
            continue

        # Disambiguate: an exact 11-digit mainland mobile number should be 手机号码, not 单号
        if span.type in WAYBILL_TYPES and PHONE_RE.fullmatch(span.value):
            cleaned.append(
                SlotEntity(
                    type="手机号码",
                    value=span.value,
                    start=span.start,
                    end=span.end,
                    confidence=span.confidence,
                    source="model+rule",
                )
            )
            continue

        # Validate phone spans strictly
        if span.type in PHONE_TYPES and not PHONE_RE.fullmatch(span.value):
            # If it's actually a longer numeric waybill, reclassify
            if len(span.value) >= 12 and span.value.isdigit():
                cleaned.append(
                    SlotEntity(
                        type="单号",
                        value=span.value,
                        start=span.start,
                        end=span.end,
                        confidence=span.confidence,
                        source="model+rule",
                    )
                )
            continue

        cleaned.append(span)

    if extract_regex_fallbacks:
        existing_ranges = [(s.start, s.end) for s in cleaned]

        def _overlaps(a: int, b: int) -> bool:
            return any(not (b <= s or a >= e) for s, e in existing_ranges)

        # 1. Carrier-prefixed waybills (SF/YT/YTO/YD/ZT/JT/JD/STO/EMS)
        for m in CARRIER_WAYBILL_RE.finditer(text):
            s, e = m.start(1), m.end(1)
            if not _overlaps(s, e) and not _is_inside_id_card(s, e, id_card_ranges):
                cleaned.append(
                    SlotEntity(type="单号", value=m.group(1), start=s, end=e, confidence=0.95, source="rule")
                )
                existing_ranges.append((s, e))

        # 2. Pure numeric waybills (e.g. 77xxxxxxxxxxxxx)
        for m in NUMERIC_WAYBILL_RE.finditer(text):
            s, e = m.start(1), m.end(1)
            if not _overlaps(s, e) and not _is_inside_id_card(s, e, id_card_ranges):
                cleaned.append(
                    SlotEntity(type="单号", value=m.group(1), start=s, end=e, confidence=0.90, source="rule")
                )
                existing_ranges.append((s, e))

        # 3. Mainland China mobile numbers
        for m in PHONE_RE.finditer(text):
            s, e = m.start(1), m.end(1)
            if not _overlaps(s, e) and not _is_inside_id_card(s, e, id_card_ranges):
                cleaned.append(
                    SlotEntity(type="手机号码", value=m.group(1), start=s, end=e, confidence=0.95, source="rule")
                )
                existing_ranges.append((s, e))

    # Deduplicate & sort by start position
    deduped: list[SlotEntity] = []
    seen: set[tuple[str, int, int]] = set()
    for span in sorted(cleaned, key=lambda x: (x.start, -x.confidence)):
        key = (span.type, span.start, span.end)
        if key not in seen:
            seen.add(key)
            deduped.append(span)

    return deduped


def run_slot_postprocess_pipeline(
    text: str,
    raw_spans: Sequence[SlotEntity],
    *,
    min_confidence: float = 0.50,
    enable_logistics_rules: bool = True,
) -> list[SlotEntity]:
    """Execute the full modular slot post-processing pipeline."""
    spans = filter_low_confidence(raw_spans, min_confidence=min_confidence)
    if enable_logistics_rules:
        spans = expand_waybill_boundaries(text, spans)
        spans = validate_and_disambiguate_slots(text, spans, extract_regex_fallbacks=True)
    return spans


class SlotEngine:
    """Slot Extraction (NER) engine with modular logistics rule post-processing."""

    def __init__(
        self,
        inference_config: InferenceConfig,
        slot_config: SlotModelConfig,
    ) -> None:
        self.inference_config = inference_config
        self.slot_config = slot_config
        self.backend = inference_config.backend.lower()

        self._tokenizer: Any = None
        self._torch_model: Any = None
        self._torch_device: Any = None
        self._id2label: dict[int, str] = {}
        self._load()

    def _load(self) -> None:
        if self.backend == "mock":
            logger.info("Loaded Mock SlotEngine (rule-backed)")
            return
        if self.backend == "pytorch":
            import torch
            from transformers import AutoModelForTokenClassification, AutoTokenizer

            device_str = self.inference_config.device
            if device_str == "auto":
                device_str = "cuda" if torch.cuda.is_available() else "cpu"
            self._torch_device = torch.device(device_str)
            self._tokenizer = AutoTokenizer.from_pretrained(self.slot_config.model_path)
            self._torch_model = AutoModelForTokenClassification.from_pretrained(self.slot_config.model_path)
            self._torch_model.to(self._torch_device)
            self._torch_model.eval()
            self._id2label = {int(k): str(v) for k, v in self._torch_model.config.id2label.items()}
            logger.info("Loaded PyTorch SlotEngine on %s", self._torch_device)
        else:
            logger.info("SlotEngine falling back to rule-backed mock for backend=%s", self.backend)

    def extract(
        self,
        text: str,
        *,
        target_slot_types: Sequence[str] | None = None,
    ) -> list[SlotEntity]:
        raw_spans: list[SlotEntity] = []

        if self.backend == "pytorch" and self._torch_model is not None:
            import torch

            encoded = self._tokenizer(
                text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=self.inference_config.max_seq_length,
                return_tensors="pt",
            )
            offsets = encoded.pop("offset_mapping")[0].tolist()
            encoded = {k: v.to(self._torch_device) for k, v in encoded.items()}
            with torch.inference_mode():
                logits = self._torch_model(**encoded).logits[0]
                probs = torch.softmax(logits.float(), dim=-1)
                scores, pred_ids = torch.max(probs, dim=-1)

            tags = [self._id2label[int(i)] for i in pred_ids.cpu().tolist()]
            score_list = scores.cpu().tolist()
            raw_spans = merge_bio_spans(text, [tuple(o) for o in offsets], tags, score_list)

        entities = run_slot_postprocess_pipeline(
            text,
            raw_spans,
            min_confidence=self.slot_config.min_confidence,
            enable_logistics_rules=self.slot_config.enable_logistics_rules,
        )

        if target_slot_types:
            allowed = set(target_slot_types)
            entities = [e for e in entities if e.type in allowed]

        return entities
