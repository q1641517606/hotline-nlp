"""Concurrency & isolation tests for DynamicBatchQueue (fixes all 4 legacy P0 bugs)."""

from __future__ import annotations

import asyncio
import time

import numpy as np

from hotline_nlp.config import IntentModelConfig
from hotline_nlp.inference.batch_queue import DynamicBatchQueue
from hotline_nlp.inference.postprocess import postprocess_intent

ID2LABEL = {
    0: "查询物流轨迹",
    1: "催促派送",
    2: "快件遗失投诉",
    3: "修改收件地址",
    4: "转人工",
}


def _fake_predict_proba(texts: list[str]) -> np.ndarray:
    """Deterministic probability matrix simulating slight inference latency."""
    time.sleep(0.005)
    out = np.full((len(texts), len(ID2LABEL)), 0.05, dtype=np.float32)
    for i, t in enumerate(texts):
        if "查" in t:
            out[i] = [0.75, 0.10, 0.05, 0.05, 0.05]
        elif "催" in t:
            out[i] = [0.10, 0.72, 0.08, 0.05, 0.05]
        elif "丢" in t:
            out[i] = [0.05, 0.05, 0.80, 0.05, 0.05]
        elif "改地址" in t:
            out[i] = [0.05, 0.05, 0.05, 0.78, 0.07]
        else:
            out[i] = [0.22, 0.21, 0.20, 0.19, 0.18]
    return out


def test_50_concurrent_mixed_target_labels_zero_contamination() -> None:
    """50 concurrent requests with mixed target_labels & return_probabilities must never contaminate each other."""

    async def _run() -> None:
        cfg = IntentModelConfig(
            unknown_max_prob=0.50,
            unknown_margin=0.05,
            enable_human_fallback=False,
        )
        batch_sizes: list[int] = []
        queue = DynamicBatchQueue(
            predict_proba_fn=_fake_predict_proba,
            id2label=ID2LABEL,
            model_config=cfg,
            max_batch_size=8,
            max_wait_ms=10,
            on_batch_processed=lambda bs, _ms: batch_sizes.append(bs),
        )
        await queue.start()
        try:
            tasks = []
            specs = []
            for i in range(50):
                if i % 3 == 0:
                    text = "帮我查一下物流"
                    targets = ["查询物流轨迹", "催促派送"]
                    ret_prob = True
                elif i % 3 == 1:
                    text = "快件丢了怎么处理"
                    targets = ["快件遗失投诉", "修改收件地址"]
                    ret_prob = False
                else:
                    text = "帮我改地址"
                    targets = None
                    ret_prob = True
                specs.append((text, targets, ret_prob))
                tasks.append(
                    asyncio.create_task(
                        queue.submit(text, target_labels=targets, return_probabilities=ret_prob)
                    )
                )

            # Must complete without hanging even though 50 > max_batch_size (8)
            results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=5.0)
            assert len(results) == 50
            assert sum(batch_sizes) == 50

            for (text, targets, ret_prob), pred in zip(specs, results):
                if targets is not None:
                    assert pred.raw_label in targets
                if ret_prob:
                    assert pred.probabilities is not None
                    if targets is not None:
                        assert set(pred.probabilities.keys()) == set(targets)
                    else:
                        assert set(pred.probabilities.keys()) == set(ID2LABEL.values())
                else:
                    assert pred.probabilities is None
        finally:
            await queue.stop()

    asyncio.run(_run())


def test_queue_and_direct_mode_100_percent_field_alignment() -> None:
    """Queued mode and direct postprocess_intent() must produce identical fields."""

    async def _run() -> None:
        cfg = IntentModelConfig(
            unknown_max_prob=0.55,
            unknown_margin=0.10,
            enable_human_fallback=True,
            human_fallback_label="转人工",
            human_fallback_keywords=["转人工"],
        )
        queue = DynamicBatchQueue(
            predict_proba_fn=_fake_predict_proba,
            id2label=ID2LABEL,
            model_config=cfg,
            max_batch_size=4,
            max_wait_ms=5,
        )
        await queue.start()
        try:
            cases = [
                ("帮我查一下物流", None, True),
                ("随便说点什么听不懂", None, False),
                ("我要转人工", ["查询物流轨迹", "转人工"], True),
            ]
            for text, targets, ret_prob in cases:
                queued_pred = await queue.submit(
                    text, target_labels=targets, return_probabilities=ret_prob
                )
                direct_probs = _fake_predict_proba([text])[0]
                direct_pred = postprocess_intent(
                    text=text,
                    probabilities=direct_probs,
                    id2label=ID2LABEL,
                    model_config=cfg,
                    target_labels=targets,
                    return_probabilities=ret_prob,
                )
                assert queued_pred.model_dump() == direct_pred.model_dump()
        finally:
            await queue.stop()

    asyncio.run(_run())
