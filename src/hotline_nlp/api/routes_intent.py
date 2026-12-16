"""Intent classification API routes: /classify and /classify_batch."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from hotline_nlp.api.metrics import INTENT_REQUESTS_TOTAL
from hotline_nlp.inference.postprocess import IntentPrediction

router = APIRouter(tags=["intent"])


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input utterance text")
    model_type: str = Field(default="biz", description="Model type: biz | route | emotion | tone")
    target_labels: list[str] | None = Field(default=None, description="Optional subset of candidate labels")
    return_probabilities: bool = Field(default=False, description="Whether to return candidate probabilities")
    use_queue: bool = Field(default=True, description="Use DynamicBatchQueue if enabled in service config")


class ClassifyBatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, description="List of input utterances")
    model_type: str = Field(default="biz", description="Model type: biz | route | emotion | tone")
    target_labels: list[str] | None = Field(default=None, description="Optional subset of candidate labels")
    return_probabilities: bool = Field(default=False, description="Whether to return candidate probabilities")


class ClassifyBatchResponse(BaseModel):
    results: list[IntentPrediction]


@router.post("/classify", response_model=IntentPrediction)
async def classify(payload: ClassifyRequest, request: Request) -> IntentPrediction:
    engines = request.app.state.intent_engines
    queues = request.app.state.intent_queues
    cfg = request.app.state.config

    if payload.model_type not in engines:
        raise HTTPException(status_code=404, detail=f"Unknown model_type: {payload.model_type}")

    if cfg.inference.enable_batch_queue and payload.use_queue and payload.model_type in queues:
        pred = await queues[payload.model_type].submit(
            payload.text,
            target_labels=payload.target_labels,
            return_probabilities=payload.return_probabilities,
        )
    else:
        pred = engines[payload.model_type].classify(
            payload.text,
            target_labels=payload.target_labels,
            return_probabilities=payload.return_probabilities,
        )

    INTENT_REQUESTS_TOTAL.labels(
        model_type=payload.model_type,
        is_unknown=str(pred.is_unknown).lower(),
    ).inc()
    return pred


@router.post("/classify_batch", response_model=ClassifyBatchResponse)
async def classify_batch(payload: ClassifyBatchRequest, request: Request) -> ClassifyBatchResponse:
    engines = request.app.state.intent_engines
    if payload.model_type not in engines:
        raise HTTPException(status_code=404, detail=f"Unknown model_type: {payload.model_type}")

    preds = engines[payload.model_type].classify_batch(
        payload.texts,
        target_labels=payload.target_labels,
        return_probabilities=payload.return_probabilities,
    )
    for pred in preds:
        INTENT_REQUESTS_TOTAL.labels(
            model_type=payload.model_type,
            is_unknown=str(pred.is_unknown).lower(),
        ).inc()

    return ClassifyBatchResponse(results=preds)
