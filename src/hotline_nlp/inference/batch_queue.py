"""Lock-free DynamicBatchQueue fixing all 4 legacy P0 concurrency bugs:

1. Dedicated background consumer coroutine (_worker_loop) backed by asyncio.Queue:
   model inference runs outside any lock in a worker thread (asyncio.to_thread).
2. Continuous draining loop: oversized bursts (> max_batch_size) never hang.
3. Zero cross-request parameter contamination: model computes full probabilities_batch,
   then each request independently applies its own target_labels & return_probabilities.
4. 100% response field alignment via shared postprocess_intent().
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from hotline_nlp.config import IntentModelConfig
from hotline_nlp.inference.postprocess import IntentPrediction, postprocess_intent

logger = logging.getLogger(__name__)


@dataclass
class BatchItem:
    text: str
    target_labels: Sequence[str] | None
    return_probabilities: bool
    future: asyncio.Future[IntentPrediction]
    enqueued_at: float = field(default_factory=time.monotonic)


class DynamicBatchQueue:
    """Async dynamic micro-batching queue for low-latency, high-throughput inference."""

    def __init__(
        self,
        predict_proba_fn: Callable[[list[str]], np.ndarray],
        id2label: dict[int, str],
        model_config: IntentModelConfig,
        *,
        max_batch_size: int = 16,
        max_wait_ms: int = 15,
        queue_max_size: int = 512,
        on_batch_processed: Callable[[int, float], None] | None = None,
    ) -> None:
        self._predict_proba_fn = predict_proba_fn
        self._id2label = id2label
        self._model_config = model_config
        self._max_batch_size = max(1, max_batch_size)
        self._max_wait_s = max(0.0, max_wait_ms / 1000.0)
        self._queue_max_size = max(1, queue_max_size)
        self._on_batch_processed = on_batch_processed

        self._queue: asyncio.Queue[BatchItem] | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running and self._worker_task is not None and not self._worker_task.done()

    @property
    def qsize(self) -> int:
        return self._queue.qsize() if self._queue is not None else 0

    async def start(self) -> None:
        if self.is_running:
            return
        self._queue = asyncio.Queue(maxsize=self._queue_max_size)
        self._running = True
        self._worker_task = asyncio.create_task(self._worker_loop(), name="dynamic-batch-worker")

    async def stop(self) -> None:
        self._running = False
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

        # Fail any remaining queued futures cleanly
        if self._queue is not None:
            while not self._queue.empty():
                try:
                    item = self._queue.get_nowait()
                    if not item.future.done():
                        item.future.set_exception(RuntimeError("DynamicBatchQueue stopped"))
                except asyncio.QueueEmpty:
                    break

    async def submit(
        self,
        text: str,
        *,
        target_labels: Sequence[str] | None = None,
        return_probabilities: bool = False,
    ) -> IntentPrediction:
        """Enqueue a single request and await its isolated postprocessed prediction."""
        if not self.is_running or self._queue is None:
            await self.start()
        assert self._queue is not None

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[IntentPrediction] = loop.create_future()
        item = BatchItem(
            text=text,
            target_labels=list(target_labels) if target_labels is not None else None,
            return_probabilities=return_probabilities,
            future=fut,
        )
        await self._queue.put(item)
        return await fut

    async def _collect_batch(self) -> list[BatchItem]:
        assert self._queue is not None
        first = await self._queue.get()
        batch = [first]

        if self._max_batch_size == 1:
            return batch

        deadline = time.monotonic() + self._max_wait_s
        while len(batch) < self._max_batch_size:
            # Drain immediately available items without waiting
            try:
                batch.append(self._queue.get_nowait())
                continue
            except asyncio.QueueEmpty:
                pass

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break

            try:
                next_item = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                batch.append(next_item)
            except asyncio.TimeoutError:
                break

        return batch

    async def _worker_loop(self) -> None:
        """Continuously collect micro-batches and run inference off the event loop."""
        while self._running:
            try:
                batch = await self._collect_batch()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Unexpected error collecting batch")
                continue

            texts = [item.text for item in batch]
            t0 = time.monotonic()
            try:
                # Run CPU/GPU forward pass outside the event loop & without holding any queue lock
                probs_batch = await asyncio.to_thread(self._predict_proba_fn, texts)
            except Exception as exc:
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(exc)
                continue

            elapsed_ms = (time.monotonic() - t0) * 1000.0
            if self._on_batch_processed is not None:
                try:
                    self._on_batch_processed(len(batch), elapsed_ms)
                except Exception:
                    logger.debug("Batch metrics callback error", exc_info=True)

            # Per-request isolated postprocessing (zero cross-request contamination)
            for idx, item in enumerate(batch):
                if item.future.done():
                    continue
                try:
                    pred = postprocess_intent(
                        text=item.text,
                        probabilities=probs_batch[idx],
                        id2label=self._id2label,
                        model_config=self._model_config,
                        target_labels=item.target_labels,
                        return_probabilities=item.return_probabilities,
                    )
                    item.future.set_result(pred)
                except Exception as exc:
                    item.future.set_exception(exc)
