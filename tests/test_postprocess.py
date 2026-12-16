"""Unit tests for Unknown rejection, target_labels filtering, and model-scoped fallback rules."""

from __future__ import annotations

import numpy as np

from hotline_nlp.config import IntentModelConfig
from hotline_nlp.inference.postprocess import postprocess_intent

ID2LABEL = {
    0: "查询物流轨迹",
    1: "催促派送",
    2: "转人工",
}


def test_unknown_rejection_low_confidence() -> None:
    cfg = IntentModelConfig(unknown_max_prob=0.60, unknown_margin=0.10)
    probs = np.array([0.45, 0.30, 0.25], dtype=np.float32)

    pred = postprocess_intent("测试话术", probs, ID2LABEL, cfg)
    assert pred.is_unknown is True
    assert pred.unknown_reason == "low_confidence"
    assert pred.label == "Unknown"
    assert pred.label_id == -1
    assert pred.raw_label == "查询物流轨迹"
    assert pred.raw_label_id == 0
    assert pred.top2_label == "催促派送"


def test_unknown_rejection_low_margin() -> None:
    cfg = IntentModelConfig(unknown_max_prob=0.50, unknown_margin=0.10)
    probs = np.array([0.52, 0.46, 0.02], dtype=np.float32)

    pred = postprocess_intent("测试话术", probs, ID2LABEL, cfg)
    assert pred.is_unknown is True
    assert pred.unknown_reason == "low_margin"
    assert pred.label == "Unknown"
    assert pred.raw_label == "查询物流轨迹"


def test_human_fallback_synchronously_updates_label_id_and_confidence() -> None:
    biz_cfg = IntentModelConfig(
        unknown_max_prob=0.55,
        unknown_margin=0.10,
        enable_human_fallback=True,
        human_fallback_label="转人工",
        human_fallback_keywords=["转人工", "找人工"],
    )
    # Model originally predicted 查询物流轨迹 with low confidence
    probs = np.array([0.45, 0.35, 0.20], dtype=np.float32)
    pred = postprocess_intent("别说了我要转人工", probs, ID2LABEL, biz_cfg)

    assert pred.is_unknown is False
    assert pred.unknown_reason is None
    assert pred.label == "转人工"
    assert pred.label_id == 2
    assert pred.confidence == 1.0
    assert pred.rule_applied == "human_fallback_keyword"
    # Raw model prediction must still be preserved for observability
    assert pred.raw_label == "查询物流轨迹"
    assert pred.raw_label_id == 0


def test_human_fallback_isolated_by_model_type() -> None:
    emotion_cfg = IntentModelConfig(
        unknown_max_prob=0.50,
        unknown_margin=0.05,
        enable_human_fallback=False,
        human_fallback_keywords=["转人工"],
    )
    emotion_labels = {0: "满意", 1: "中性", 2: "不满意"}
    probs = np.array([0.05, 0.15, 0.80], dtype=np.float32)

    pred = postprocess_intent("我要转人工", probs, emotion_labels, emotion_cfg)
    assert pred.label == "不满意"
    assert pred.rule_applied is None


def test_target_labels_empty_intersection_returns_unknown() -> None:
    cfg = IntentModelConfig()
    probs = np.array([0.8, 0.1, 0.1], dtype=np.float32)

    pred = postprocess_intent("查快递", probs, ID2LABEL, cfg, target_labels=["不存在的意图"])
    assert pred.is_unknown is True
    assert pred.unknown_reason == "no_valid_target_labels"
