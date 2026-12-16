"""Prometheus metrics registry for Hotline NLP Engine."""

from __future__ import annotations

from prometheus_client import Counter, Histogram

INTENT_REQUESTS_TOTAL = Counter(
    "hotline_nlp_intent_requests_total",
    "Total intent classification requests",
    ["model_type", "is_unknown"],
)

INTENT_BATCH_SIZE = Histogram(
    "hotline_nlp_intent_batch_size",
    "Distribution of dynamic micro-batch sizes",
    ["model_type"],
    buckets=(1, 2, 4, 8, 16, 32, 64),
)

INTENT_BATCH_LATENCY_MS = Histogram(
    "hotline_nlp_intent_batch_inference_ms",
    "Model forward pass latency per micro-batch in milliseconds",
    ["model_type"],
    buckets=(1, 2, 5, 10, 20, 50, 100, 250, 500),
)

SLOT_REQUESTS_TOTAL = Counter(
    "hotline_nlp_slot_requests_total",
    "Total slot extraction requests",
    ["endpoint"],
)
