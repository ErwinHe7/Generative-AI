"""Request and response models (they also drive the interactive docs at /docs)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .config import MAX_BATCH, MAX_HEADLINE_CHARS

Mode = Literal["auto", "knn_baseline", "zero_shot", "few_shot_rag", "fine_tuned"]
Label = Literal["bearish", "bullish", "neutral"]

EXAMPLE = "$NVDA beats on revenue and raises full-year guidance"


class AnalyzeRequest(BaseModel):
    headline: str = Field(..., min_length=3, max_length=MAX_HEADLINE_CHARS, examples=[EXAMPLE])
    mode: Mode = Field("auto", description="auto = fine_tuned when an adapter is loaded, else few_shot_rag")
    explain: bool = Field(False, description="Also generate a one-sentence plain-English reason (slower)")
    k: int = Field(6, ge=0, le=12, description="How many precedents to retrieve")


class BatchRequest(BaseModel):
    headlines: list[str] = Field(..., min_length=1, max_length=MAX_BATCH,
                                 examples=[[EXAMPLE, "Fed signals rates will stay higher for longer"]])
    mode: Mode = "auto"


class CompareRequest(BaseModel):
    headline: str = Field(..., min_length=3, max_length=MAX_HEADLINE_CHARS, examples=[EXAMPLE])


class BriefRequest(BaseModel):
    headlines: list[str] = Field(..., min_length=1, max_length=MAX_BATCH,
                                 examples=[[EXAMPLE, "Oil slides 4% as OPEC+ agrees to lift output",
                                            "Apple to hold product event on September 9"]])
    audience: Literal["trader", "non_technical"] = "trader"


class FeedbackRequest(BaseModel):
    headline: str = Field(..., min_length=3, max_length=MAX_HEADLINE_CHARS)
    expert_label: Label
    analyst: str | None = Field(None, max_length=80)
    prediction_id: int | None = Field(None, description="id returned by /analyze, if correcting a prediction")


class SecondOpinionRequest(BaseModel):
    headline: str = Field(..., min_length=3, max_length=MAX_HEADLINE_CHARS)


class Evidence(BaseModel):
    text: str
    label: str
    similarity: float


class AnalyzeResponse(BaseModel):
    headline: str
    label: Label
    confidence: float
    probabilities: dict[str, float]
    mode: str
    evidence: list[Evidence]
    explanation: str | None = None
    latency_ms: float
    prediction_id: int | None = None
