# ============================================
# api/schemas.py - 요청/응답 스키마
# ============================================

from typing import List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., description="ok | loading | error")
    model_loaded: bool
    classes_count: int
    device: str


class ClassesResponse(BaseModel):
    classes: List[str]
    count: int


class Prediction(BaseModel):
    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    top_k: List[Prediction]
    inference_ms: float
    audio_seconds: Optional[float] = None
    truncated: bool = Field(False, description="입력이 5초 초과로 잘렸는지")


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody
