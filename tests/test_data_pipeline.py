"""Unit tests for Phase 1 data pipeline: PII desensitization, EDA/clean, leak-free splits."""

from __future__ import annotations

import re

from data_pipeline.build_splits import build_asr_noise_set, stratified_split_leak_free
from data_pipeline.desensitize import PIIDesensitizer, verify_zero_leakage
from data_pipeline.eda_and_clean import analyze_and_clean, normalize_text


def test_pii_desensitization_zero_leakage_and_span_alignment() -> None:
    raw = [
        {
            "text": "收件人欧阳修手机号13812345678单号771234567890123",
            "entities": [
                {"type": "收件人", "start": 3, "end": 6, "value": "欧阳修"},
                {"type": "手机号码", "start": 9, "end": 20, "value": "13812345678"},
                {"type": "单号", "start": 22, "end": 37, "value": "771234567890123"},
            ],
        },
        {
            "text": "顺丰SF123456789012电话13987654321",
        },
    ]

    desensitizer = PIIDesensitizer(seed=123)
    out = [desensitizer.desensitize_record(r) for r in raw]
    audit = verify_zero_leakage(raw, out)
    assert audit["total_leaked"] == 0

    # Verify entity spans still slice exact values in desensitized text
    rec0 = out[0]
    for ent in rec0["entities"]:
        assert rec0["text"][ent["start"] : ent["end"]] == ent["value"]
    phone_ent = [e for e in rec0["entities"] if e["type"] == "手机号码"][0]
    waybill_ent = [e for e in rec0["entities"] if e["type"] == "单号"][0]
    assert re.fullmatch(r"1[3-9]\d{9}", phone_ent["value"])
    assert re.fullmatch(r"77\d{13}", waybill_ent["value"])


def test_eda_and_clean_dedup_and_conflict_arbitration() -> None:
    assert normalize_text("查\u200b快递   到哪了 ") == "查快递 到哪了"

    records = [
        {"text": "查快递", "label": "查询物流轨迹"},
        {"text": "查\u200b快递", "label": "查询物流轨迹"},  # exact dup after normalize
        {"text": "太慢了", "label": "催促派送"},
        {"text": "太慢了", "label": "催促派送"},
        {"text": "太慢了", "label": "快件遗失投诉"},  # conflict -> majority wins (催促派送)
        {"text": "平票句子", "label": "A"},
        {"text": "平票句子", "label": "B"},  # tie -> dropped
        {"text": "   ", "label": "A"},  # empty -> dropped
    ]

    cleaned, summary = analyze_and_clean(records, tail_threshold=30, drop_ties=True)
    assert summary.total_raw == 8
    assert summary.empty_dropped == 1
    assert summary.conflict_texts_count == 2
    assert summary.conflict_tie_dropped == 1
    assert summary.total_cleaned == 2
    by_text = {r["text"]: r["label"] for r in cleaned}
    assert by_text["查快递"] == "查询物流轨迹"
    assert by_text["太慢了"] == "催促派送"


def test_stratified_split_leak_free_and_asr_noise() -> None:
    records = []
    for cls in ("查询物流轨迹", "催促派送", "快件遗失投诉"):
        for i in range(20):
            records.append({"text": f"{cls}，请帮我查一下快递第{i}条。", "label": cls})
    # Add intentional duplicates to confirm pre-split dedup
    records.extend(records[:10])

    train, dev, test = stratified_split_leak_free(records, seed=42)
    assert len(train) + len(dev) + len(test) == 60
    assert not ({r["text"] for r in train} & {r["text"] for r in test})
    assert not ({r["text"] for r in train} & {r["text"] for r in dev})

    asr_test = build_asr_noise_set(test, seed=42)
    assert len(asr_test) == len(test)
    assert all("，" not in r["text"] and "。" not in r["text"] for r in asr_test)
