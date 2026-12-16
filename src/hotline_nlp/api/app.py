"""FastAPI application factory with lifespan management, JSON logging, and Prometheus /metrics."""

from __future__ import annotations

import json
import logging
import sys
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from hotline_nlp.api.metrics import INTENT_BATCH_LATENCY_MS, INTENT_BATCH_SIZE
from hotline_nlp.api.routes_intent import router as intent_router
from hotline_nlp.api.routes_slot import router as slot_router
from hotline_nlp.config import AppConfig, load_config
from hotline_nlp.inference.batch_queue import DynamicBatchQueue
from hotline_nlp.inference.intent_engine import IntentEngine
from hotline_nlp.inference.slot_engine import SlotEngine

logger = logging.getLogger(__name__)


class _JsonLogFormatter(logging.Formatter):
    """Lightweight structured JSON log formatter writing to stdout."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_json_logging(level: str = "INFO") -> None:
    """Configure structured JSON logging to stdout (safe for multi-worker deployments)."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonLogFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))


def create_app(config: AppConfig | None = None) -> FastAPI:
    cfg = config or load_config()
    configure_json_logging(cfg.service.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.config = cfg
        app.state.intent_engines = {}
        app.state.intent_queues = {}

        intent_model_types = [k for k in ("biz", "route", "emotion", "tone") if k in cfg.models] or ["biz"]

        for model_type in intent_model_types:
            m_cfg = cfg.get_intent_model_config(model_type)
            engine = IntentEngine(model_type, cfg.inference, m_cfg)
            app.state.intent_engines[model_type] = engine

            if cfg.inference.enable_batch_queue:
                def _make_metrics_cb(mt: str):
                    def _cb(batch_size: int, elapsed_ms: float) -> None:
                        INTENT_BATCH_SIZE.labels(model_type=mt).observe(batch_size)
                        INTENT_BATCH_LATENCY_MS.labels(model_type=mt).observe(elapsed_ms)
                    return _cb

                queue = DynamicBatchQueue(
                    predict_proba_fn=engine.predict_proba_batch,
                    id2label=engine.id2label,
                    model_config=m_cfg,
                    max_batch_size=cfg.inference.max_batch_size,
                    max_wait_ms=cfg.inference.max_wait_ms,
                    queue_max_size=cfg.inference.queue_max_size,
                    on_batch_processed=_make_metrics_cb(model_type),
                )
                await queue.start()
                app.state.intent_queues[model_type] = queue

        app.state.slot_engine = SlotEngine(cfg.inference, cfg.get_slot_model_config())
        logger.info("Hotline NLP service started with backend=%s", cfg.inference.backend)
        try:
            yield
        finally:
            for queue in app.state.intent_queues.values():
                await queue.stop()
            logger.info("Hotline NLP service shut down cleanly")

    app = FastAPI(
        title="Hotline NLP Engine",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.include_router(intent_router)
    app.include_router(slot_router)

    # Optional Prometheus FastAPI Instrumentator if installed
    try:
        from prometheus_fastapi_instrumentator import Instrumentator

        Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)
    except ImportError:
        @app.get("/metrics", include_in_schema=False)
        async def metrics() -> Response:
            return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/health", tags=["system"])
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "backend": cfg.inference.backend,
            "loaded_intent_models": list(app.state.intent_engines.keys()),
            "batch_queue_enabled": cfg.inference.enable_batch_queue,
        }

    return app
