"""Per-model-type isolated Unknown rejection, target_labels filtering, and fallback rules.

Guarantees 100% response field alignment between queued mode and direct mode,
and synchronously updates label, label_id, and confidence when a rule overrides output.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from pydantic import BaseModel

from hotline_nlp.config import IntentModelConfig


class IntentPrediction(BaseModel):
    label: str
    label_id: int
    confidence: float
    is_unknown: bool
    unknown_reason: str | None = None
    raw_label: str
    raw_label_id: int
    raw_confidence: float
    top2_label: str | None = None
    top2_label_id: int | None = None
    top2_confidence: float | None = None
    rule_applied: str | None = None
    probabilities: dict[str, float] | None = None


def postprocess_intent(
    text: str,
    probabilities: np.ndarray,
    id2label: dict[int, str],
    model_config: IntentModelConfig,
    *,
    target_labels: Sequence[str] | None = None,
    return_probabilities: bool = False,
) -> IntentPrediction:
    """Apply target_labels filtering, Unknown rejection, and model-scoped fallback rules.

    This function is completely stateless and side-effect free on `probabilities`,
    making it safe to execute per-request after a shared batched forward pass.
    """
    label2id = {lbl: idx for idx, lbl in id2label.items()}
    probs = np.asarray(probabilities, dtype=np.float64)

    # Determine candidate label indices (per-request isolation)
    if target_labels:
        candidate_ids = [label2id[lbl] for lbl in target_labels if lbl in label2id]
        if not candidate_ids:
            # No valid target labels matched; return Unknown safely
            return IntentPrediction(
                label=model_config.unknown_label,
                label_id=-1,
                confidence=0.0,
                is_unknown=True,
                unknown_reason="no_valid_target_labels",
                raw_label=model_config.unknown_label,
                raw_label_id=-1,
                raw_confidence=0.0,
                probabilities={} if return_probabilities else None,
            )
    else:
        candidate_ids = sorted(id2label.keys())

    # Rank candidates by probability descending
    cand_probs = [(idx, float(probs[idx])) for idx in candidate_ids]
    cand_probs.sort(key=lambda item: item[1], reverse=True)

    raw_label_id, raw_conf = cand_probs[0]
    raw_label = id2label[raw_label_id]

    if len(cand_probs) >= 2:
        top2_label_id, top2_conf = cand_probs[1]
        top2_label = id2label[top2_label_id]
    else:
        top2_label_id, top2_conf, top2_label = None, None, None

    # Unknown rejection checks
    is_unknown = False
    unknown_reason: str | None = None

    if raw_conf < model_config.unknown_max_prob:
        is_unknown = True
        unknown_reason = "low_confidence"
    elif top2_conf is not None and (raw_conf - top2_conf) < model_config.unknown_margin:
        is_unknown = True
        unknown_reason = "low_margin"

    final_label = model_config.unknown_label if is_unknown else raw_label
    final_label_id = -1 if is_unknown else raw_label_id
    final_confidence = raw_conf
    rule_applied: str | None = None

    # Model-type-isolated human fallback rule (e.g., enabled for `biz`, disabled for `emotion`/`tone`)
    if model_config.enable_human_fallback and model_config.human_fallback_keywords:
        target_allows_fallback = (
            not target_labels or model_config.human_fallback_label in target_labels
        )
        if target_allows_fallback and any(kw in text for kw in model_config.human_fallback_keywords):
            fallback_label = model_config.human_fallback_label
            fallback_id = label2id.get(fallback_label, -1)
            # Synchronously update label, label_id, and confidence
            final_label = fallback_label
            final_label_id = fallback_id
            final_confidence = 1.0
            is_unknown = False
            unknown_reason = None
            rule_applied = "human_fallback_keyword"

    prob_dict: dict[str, float] | None = None
    if return_probabilities:
        prob_dict = {id2label[idx]: round(float(probs[idx]), 6) for idx in candidate_ids}

    return IntentPrediction(
        label=final_label,
        label_id=final_label_id,
        confidence=round(final_confidence, 6),
        is_unknown=is_unknown,
        unknown_reason=unknown_reason,
        raw_label=raw_label,
        raw_label_id=raw_label_id,
        raw_confidence=round(raw_conf, 6),
        top2_label=top2_label,
        top2_label_id=top2_label_id,
        top2_confidence=round(top2_conf, 6) if top2_conf is not None else None,
        rule_applied=rule_applied,
        probabilities=prob_dict,
    )
