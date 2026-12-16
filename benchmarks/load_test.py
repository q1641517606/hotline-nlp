"""Phase 4 & 5: High-concurrency HTTP load test for Hotline NLP online service.

Measures QPS, P50/P95/P99 latency, error rate, and supports mixed target_labels stress testing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from typing import Any

import httpx
import numpy as np

SAMPLE_UTTERANCES = [
    "帮我查一下单号771234567890123到哪了",
    "快递三天没动静了能不能催一下派送",
    "我的快递丢了我要投诉",
    "麻烦帮我修改一下收件地址",
    "转人工客服谢谢",
    "寄个快递到上海大概多少钱",
]


async def run_load_test(
    url: str,
    concurrency: int,
    total_requests: int,
    mixed_targets: bool = False,
) -> dict[str, Any]:
    latencies_ms: list[float] = []
    errors = 0
    sem = asyncio.Semaphore(concurrency)

    target_sets = [
        None,
        ["查询物流轨迹", "催促派送"],
        ["快件遗失投诉", "转人工"],
        ["修改收件地址", "寄件咨询"],
    ]

    async def _one(client: httpx.AsyncClient, idx: int) -> None:
        nonlocal errors
        payload: dict[str, Any] = {
            "text": SAMPLE_UTTERANCES[idx % len(SAMPLE_UTTERANCES)],
            "model_type": "biz",
            "return_probabilities": (idx % 2 == 0),
        }
        if mixed_targets:
            payload["target_labels"] = target_sets[idx % len(target_sets)]

        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            except Exception:
                errors += 1

    limits = httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency)
    t_start = time.perf_counter()
    async with httpx.AsyncClient(timeout=30.0, limits=limits) as client:
        tasks = [asyncio.create_task(_one(client, i)) for i in range(total_requests)]
        await asyncio.gather(*tasks)
    elapsed_s = time.perf_counter() - t_start

    arr = np.array(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])
    return {
        "url": url,
        "concurrency": concurrency,
        "total_requests": total_requests,
        "succeeded": len(latencies_ms),
        "errors": errors,
        "elapsed_s": round(elapsed_s, 3),
        "qps": round(len(latencies_ms) / max(elapsed_s, 1e-6), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="HTTP concurrency load tester for Hotline NLP.")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:9042/classify")
    parser.add_argument("--concurrency", type=int, default=50)
    parser.add_argument("--requests", type=int, default=2000)
    parser.add_argument("--mixed-targets", action="store_true", help="Send mixed target_labels concurrently")
    args = parser.parse_args()

    result = asyncio.run(
        run_load_test(
            url=args.url,
            concurrency=args.concurrency,
            total_requests=args.requests,
            mixed_targets=args.mixed_targets,
        )
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
