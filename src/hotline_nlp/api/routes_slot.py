"""Slot extraction API routes: /extract and /extract_dynamic."""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from hotline_nlp.api.metrics import SLOT_REQUESTS_TOTAL
from hotline_nlp.inference.slot_engine import SlotEntity

router = APIRouter(tags=["slot"])


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input utterance text")


class ExtractDynamicRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input utterance text")
    slot_types: list[str] = Field(..., min_length=1, description="Target slot types to extract")


class ExtractResponse(BaseModel):
    text: str
    entities: list[SlotEntity]


@router.post("/extract", response_model=ExtractResponse)
async def extract_slots(payload: ExtractRequest, request: Request) -> ExtractResponse:
    slot_engine = request.app.state.slot_engine
    entities = slot_engine.extract(payload.text)
    SLOT_REQUESTS_TOTAL.labels(endpoint="extract").inc()
    return ExtractResponse(text=payload.text, entities=entities)


@router.post("/extract_dynamic", response_model=ExtractResponse)
async def extract_slots_dynamic(payload: ExtractDynamicRequest, request: Request) -> ExtractResponse:
    slot_engine = request.app.state.slot_engine
    entities = slot_engine.extract(payload.text, target_slot_types=payload.slot_types)
    SLOT_REQUESTS_TOTAL.labels(endpoint="extract_dynamic").inc()
    return ExtractResponse(text=payload.text, entities=entities)
