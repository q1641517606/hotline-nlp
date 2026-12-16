"""Unified IntentEngine supporting PyTorch, ONNX Runtime, and local Mock backends.

Design guarantees:
- No torch.compile(mode="reduce-overhead") (incompatible with dynamic batch sizes).
- No torch.cuda.empty_cache() on the hot inference path.
- Unified postprocess_intent() for both direct and queued execution.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from hotline_nlp.config import InferenceConfig, IntentModelConfig
from hotline_nlp.inference.postprocess import IntentPrediction, postprocess_intent

logger = logging.getLogger(__name__)

DEFAULT_MOCK_LABELS: dict[str, dict[int, str]] = {
    "biz": {
        0: "查询物流轨迹",
        1: "催促派送",
        2: "快件遗失投诉",
        3: "修改收件地址",
        4: "转人工",
        5: "寄件咨询",
    },
    "route": {
        0: "业务咨询",
        1: "投诉建议",
        2: "转人工",
    },
    "emotion": {
        0: "满意",
        1: "中性",
        2: "不满意",
    },
    "tone": {
        0: "肯定",
        1: "中性",
        2: "否定",
    },
}

_MOCK_KEYWORDS: dict[str, list[str]] = {
    "查询物流轨迹": ["查", "物流", "到哪", "单号", "进度", "快递"],
    "催促派送": ["催", "快点", "派送", "还没到", "怎么还没"],
    "快件遗失投诉": ["丢", "遗失", "投诉", "破损", "少件"],
    "修改收件地址": ["改地址", "修改", "收件地址", "换地址"],
    "转人工": ["人工", "客服", "真人"],
    "寄件咨询": ["寄件", "运费", "多少钱", "上门取件"],
    "不满意": ["气死", "投诉", "太慢", "差劲", "垃圾"],
    "满意": ["谢谢", "很好", "辛苦", "满意"],
    "否定": ["不用", "不要", "算了", "不行", "没有"],
    "肯定": ["好的", "是的", "可以", "嗯", "对"],
}


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class IntentEngine:
    """Dual-backend (PyTorch / ONNX Runtime) + Mock intent classification engine."""

    def __init__(
        self,
        model_type: str,
        inference_config: InferenceConfig,
        model_config: IntentModelConfig,
    ) -> None:
        self.model_type = model_type
        self.inference_config = inference_config
        self.model_config = model_config
        self.backend = inference_config.backend.lower()

        self.id2label: dict[int, str] = {}
        self._tokenizer: Any = None
        self._torch_model: Any = None
        self._torch_device: Any = None
        self._ort_session: Any = None

        self._load()

    def _load(self) -> None:
        if self.backend == "mock":
            self.id2label = dict(DEFAULT_MOCK_LABELS.get(self.model_type, DEFAULT_MOCK_LABELS["biz"]))
            logger.info("Loaded Mock IntentEngine for model_type=%s (%d labels)", self.model_type, len(self.id2label))
            return

        if self.backend == "pytorch":
            self._load_pytorch()
        elif self.backend == "onnx":
            self._load_onnx()
        else:
            raise ValueError(f"Unsupported inference backend: {self.backend}")

    def _load_pytorch(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_dir = self.model_config.model_path
        device_str = self.inference_config.device
        if device_str == "auto":
            device_str = "cuda" if torch.cuda.is_available() else "cpu"
        self._torch_device = torch.device(device_str)

        self._tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self._torch_model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self._torch_model.to(self._torch_device)
        if self.inference_config.use_fp16 and self._torch_device.type == "cuda":
            self._torch_model.half()
        self._torch_model.eval()

        raw_id2label = getattr(self._torch_model.config, "id2label", {})
        self.id2label = {int(k): str(v) for k, v in raw_id2label.items()}
        logger.info(
            "Loaded PyTorch IntentEngine for model_type=%s on %s (%d labels)",
            self.model_type,
            self._torch_device,
            len(self.id2label),
        )

    def _load_onnx(self) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        model_dir = Path(self.model_config.model_path)
        onnx_path = Path(self.model_config.onnx_path)
        self._tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

        config_json = model_dir / "config.json"
        if config_json.exists():
            cfg_data = json.loads(config_json.read_text(encoding="utf-8"))
            self.id2label = {int(k): str(v) for k, v in cfg_data.get("id2label", {}).items()}
        else:
            self.id2label = dict(DEFAULT_MOCK_LABELS.get(self.model_type, DEFAULT_MOCK_LABELS["biz"]))

        available = ort.get_available_providers()
        if self.inference_config.device in {"auto", "cuda"} and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self._ort_session = ort.InferenceSession(str(onnx_path), providers=providers)
        logger.info(
            "Loaded ONNX IntentEngine for model_type=%s with providers=%s (%d labels)",
            self.model_type,
            providers,
            len(self.id2label),
        )

    def predict_proba_batch(self, texts: list[str]) -> np.ndarray:
        """Run batched forward pass and return float32 probabilities of shape (B, num_labels)."""
        if not texts:
            return np.zeros((0, len(self.id2label)), dtype=np.float32)

        if self.backend == "mock":
            return self._predict_mock(texts)
        if self.backend == "pytorch":
            return self._predict_pytorch(texts)
        if self.backend == "onnx":
            return self._predict_onnx(texts)
        raise ValueError(f"Unsupported backend: {self.backend}")

    def _predict_mock(self, texts: list[str]) -> np.ndarray:
        num_labels = len(self.id2label)
        logits = np.zeros((len(texts), num_labels), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            matched_any = False
            for label_id, label_name in self.id2label.items():
                kws = _MOCK_KEYWORDS.get(label_name, [])
                hits = sum(1 for kw in kws if kw in text)
                if hits > 0:
                    logits[row_idx, label_id] = 2.0 + 0.8 * hits
                    matched_any = True
            if not matched_any:
                # Near-uniform low confidence so Unknown rejection can trigger naturally
                logits[row_idx, :] = 0.0
        return _softmax(logits).astype(np.float32)

    def _predict_pytorch(self, texts: list[str]) -> np.ndarray:
        import torch

        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.inference_config.max_seq_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self._torch_device) for k, v in encoded.items()}
        with torch.inference_mode():
            outputs = self._torch_model(**encoded)
            probs = torch.softmax(outputs.logits.float(), dim=-1).cpu().numpy()
        return probs.astype(np.float32)

    def _predict_onnx(self, texts: list[str]) -> np.ndarray:
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.inference_config.max_seq_length,
            return_tensors="np",
        )
        input_names = {inp.name for inp in self._ort_session.get_inputs()}
        ort_inputs = {
            k: v.astype(np.int64) for k, v in encoded.items() if k in input_names
        }
        logits = self._ort_session.run(None, ort_inputs)[0]
        return _softmax(logits.astype(np.float64)).astype(np.float32)

    def classify(
        self,
        text: str,
        *,
        target_labels: Sequence[str] | None = None,
        return_probabilities: bool = False,
    ) -> IntentPrediction:
        probs = self.predict_proba_batch([text])[0]
        return postprocess_intent(
            text=text,
            probabilities=probs,
            id2label=self.id2label,
            model_config=self.model_config,
            target_labels=target_labels,
            return_probabilities=return_probabilities,
        )

    def classify_batch(
        self,
        texts: list[str],
        *,
        target_labels: Sequence[str] | None = None,
        return_probabilities: bool = False,
    ) -> list[IntentPrediction]:
        probs_batch = self.predict_proba_batch(texts)
        return [
            postprocess_intent(
                text=txt,
                probabilities=probs_batch[idx],
                id2label=self.id2label,
                model_config=self.model_config,
                target_labels=target_labels,
                return_probabilities=return_probabilities,
            )
            for idx, txt in enumerate(texts)
        ]
