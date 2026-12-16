"""Strongly-typed configuration with YAML loading and environment variable overrides.

Designed so multi-worker / subprocess launches inherit configuration deterministically.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ServiceConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 9042
    log_level: str = "INFO"
    workers: int = 1


class InferenceConfig(BaseModel):
    backend: str = "mock"  # "pytorch" | "onnx" | "mock"
    device: str = "auto"
    max_seq_length: int = 128
    use_fp16: bool = True
    enable_batch_queue: bool = True
    max_batch_size: int = 16
    max_wait_ms: int = 15
    queue_max_size: int = 512


class IntentModelConfig(BaseModel):
    model_path: str = "models/intent_biz"
    onnx_path: str = "models/intent_biz/model.onnx"
    unknown_max_prob: float = 0.55
    unknown_margin: float = 0.10
    unknown_label: str = "Unknown"
    enable_human_fallback: bool = False
    human_fallback_label: str = "转人工"
    human_fallback_keywords: list[str] = Field(default_factory=list)


class SlotModelConfig(BaseModel):
    model_path: str = "models/slot_ner"
    min_confidence: float = 0.50
    enable_logistics_rules: bool = True


class TrainingConfig(BaseModel):
    allowed_scripts: list[str] = Field(
        default_factory=lambda: [
            "train_intent_encoder.py",
            "train_slot_ner.py",
            "eval_qwen_llm.py",
        ]
    )
    scripts_dir: str = "benchmarks"
    log_dir: str = "logs/training"
    max_concurrent_jobs: int = 1


class AppConfig(BaseModel):
    service: ServiceConfig = Field(default_factory=ServiceConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    models: dict[str, Any] = Field(default_factory=dict)
    training: TrainingConfig = Field(default_factory=TrainingConfig)

    def get_intent_model_config(self, model_type: str) -> IntentModelConfig:
        raw = self.models.get(model_type)
        if isinstance(raw, IntentModelConfig):
            return raw
        if isinstance(raw, dict):
            return IntentModelConfig(**raw)
        return IntentModelConfig()

    def get_slot_model_config(self) -> SlotModelConfig:
        raw = self.models.get("slot")
        if isinstance(raw, SlotModelConfig):
            return raw
        if isinstance(raw, dict):
            return SlotModelConfig(**raw)
        return SlotModelConfig()

    def export_env(self) -> dict[str, str]:
        """Serialize critical runtime settings to env vars for child workers/subprocesses."""
        return {
            "HOTLINE_NLP_BACKEND": self.inference.backend,
            "HOTLINE_NLP_DEVICE": self.inference.device,
            "HOTLINE_NLP_MAX_SEQ_LENGTH": str(self.inference.max_seq_length),
            "HOTLINE_NLP_LOG_LEVEL": self.service.log_level,
            "HOTLINE_NLP_ENABLE_BATCH_QUEUE": str(self.inference.enable_batch_queue).lower(),
            "HOTLINE_NLP_MAX_BATCH_SIZE": str(self.inference.max_batch_size),
            "HOTLINE_NLP_MAX_WAIT_MS": str(self.inference.max_wait_ms),
        }


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load YAML configuration and apply HOTLINE_NLP_* environment overrides."""
    resolved = config_path or os.environ.get("HOTLINE_NLP_CONFIG_PATH")
    data: dict[str, Any] = {}

    if resolved:
        path = Path(resolved)
        if path.exists():
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    else:
        default_path = Path("configs/default.yaml")
        if default_path.exists():
            data = yaml.safe_load(default_path.read_text(encoding="utf-8")) or {}

    cfg = AppConfig(**data)

    # Apply explicit environment variable overrides
    if backend := os.environ.get("HOTLINE_NLP_BACKEND"):
        cfg.inference.backend = backend
    if device := os.environ.get("HOTLINE_NLP_DEVICE"):
        cfg.inference.device = device
    if log_level := os.environ.get("HOTLINE_NLP_LOG_LEVEL"):
        cfg.service.log_level = log_level
    if max_seq := os.environ.get("HOTLINE_NLP_MAX_SEQ_LENGTH"):
        cfg.inference.max_seq_length = int(max_seq)
    if enable_q := os.environ.get("HOTLINE_NLP_ENABLE_BATCH_QUEUE"):
        cfg.inference.enable_batch_queue = enable_q.lower() in {"1", "true", "yes"}
    if max_bs := os.environ.get("HOTLINE_NLP_MAX_BATCH_SIZE"):
        cfg.inference.max_batch_size = int(max_bs)
    if max_wait := os.environ.get("HOTLINE_NLP_MAX_WAIT_MS"):
        cfg.inference.max_wait_ms = int(max_wait)

    return cfg
