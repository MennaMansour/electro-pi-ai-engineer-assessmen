"""
Request/response models, kept separate from route handlers so validation
rules are visible in one place.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8000)
    max_new_tokens: int = Field(default=128, ge=1, le=512)


class GenerateResponse(BaseModel):
    text: str
    latency_seconds: float
    backend: str


class HealthResponse(BaseModel):
    status: str
    backend: str
    model: str


class ErrorResponse(BaseModel):
    error: str
    detail: str
