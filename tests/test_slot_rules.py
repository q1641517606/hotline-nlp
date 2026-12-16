"""Unit tests for modular Slot Extraction BIO merging & logistics rule engine."""

from __future__ import annotations

from hotline_nlp.inference.slot_engine import (
    SlotEntity,
    expand_waybill_boundaries,
    filter_low_confidence,
    merge_bio_spans,
    run_slot_postprocess_pipeline,
    validate_and_disambiguate_slots,
)


def test_merge_bio_spans_with_special_tokens() -> None:
    text = "收件人张三"
    offsets = [(0, 0), (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 0)]
    tags = ["O", "O", "O", "O", "B-收件人", "I-收件人", "O"]
    scores = [1.0, 0.9, 0.9, 0.9, 0.92, 0.88, 1.0]

    spans = merge_bio_spans(text, offsets, tags, scores)
    assert len(spans) == 1
    assert spans[0].type == "收件人"
    assert spans[0].value == "张三"
    assert spans[0].start == 3
    assert spans[0].end == 5
    assert abs(spans[0].confidence - 0.90) < 1e-5


def test_expand_waybill_boundaries_prefix_and_digits() -> None:
    text = "我的顺丰单号是SF1234567890123请帮查一下"
    # Simulate model truncating SF prefix and last 2 digits
    truncated = [
        SlotEntity(type="单号", value="12345678901", start=9, end=20, confidence=0.85, source="model")
    ]
    expanded = expand_waybill_boundaries(text, truncated)
    assert len(expanded) == 1
    assert expanded[0].value == "SF1234567890123"
    assert expanded[0].source == "model+rule"


def test_id_card_not_misread_as_phone_or_waybill() -> None:
    text = "我的身份证号是110105199003071234，请帮我核实一下"
    # Even if a model mistakenly tags part of the ID card as 单号 or 手机号码
    wrong_spans = [
        SlotEntity(type="单号", value="110105199003071234", start=7, end=25, confidence=0.80),
    ]
    result = run_slot_postprocess_pipeline(text, wrong_spans, min_confidence=0.5)
    assert result == []


def test_phone_and_waybill_disambiguation() -> None:
    text = "手机13812345678，单号771234567890123"
    # Swap types intentionally to verify disambiguation
    swapped = [
        SlotEntity(type="单号", value="13812345678", start=2, end=13, confidence=0.88),
        SlotEntity(type="手机号码", value="771234567890123", start=16, end=31, confidence=0.86),
    ]
    result = validate_and_disambiguate_slots(text, swapped, extract_regex_fallbacks=False)
    by_type = {e.type: e.value for e in result}
    assert by_type["手机号码"] == "13812345678"
    assert by_type["单号"] == "771234567890123"


def test_regex_fallback_extracts_phone_and_carrier_waybill() -> None:
    text = "联系13900112233查一下YT9876543210123"
    result = run_slot_postprocess_pipeline(text, [], min_confidence=0.5, enable_logistics_rules=True)
    by_type = {e.type: e.value for e in result}
    assert by_type["手机号码"] == "13900112233"
    assert by_type["单号"] == "YT9876543210123"


def test_filter_low_confidence() -> None:
    spans = [
        SlotEntity(type="收件人", value="李四", start=0, end=2, confidence=0.40),
        SlotEntity(type="收件人", value="王五", start=3, end=5, confidence=0.85),
    ]
    filtered = filter_low_confidence(spans, min_confidence=0.50)
    assert len(filtered) == 1
    assert filtered[0].value == "王五"
