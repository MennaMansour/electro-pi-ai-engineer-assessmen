"""
API-level tests using FastAPI's TestClient against the dummy backend --
no GPU, no model download, no network. Exercises the real app, real
dependency injection, and real request validation.

Run:
    MODEL_BACKEND=dummy pytest test_app.py -q
"""

from __future__ import annotations

import os

os.environ.setdefault("MODEL_BACKEND", "dummy")

from fastapi.testclient import TestClient

from app import app


def test_health_reports_dummy_backend():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["backend"] == "dummy"


def test_generate_returns_text_and_latency():
    with TestClient(app) as client:
        resp = client.post("/generate", json={"prompt": "hi", "max_new_tokens": 5})
        assert resp.status_code == 200
        body = resp.json()
        assert body["backend"] == "dummy"
        assert body["latency_seconds"] >= 0
        assert len(body["text"].split()) == 5


def test_generate_rejects_empty_prompt():
    with TestClient(app) as client:
        resp = client.post("/generate", json={"prompt": "", "max_new_tokens": 5})
        assert resp.status_code == 422  # Pydantic validation, min_length=1


def test_generate_rejects_max_new_tokens_over_ceiling():
    with TestClient(app) as client:
        resp = client.post("/generate", json={"prompt": "hi", "max_new_tokens": 10_000})
        assert resp.status_code == 422  # Pydantic validation, le=512


def test_generate_stream_emits_done_sentinel():
    with TestClient(app) as client:
        with client.stream(
            "POST", "/generate/stream", json={"prompt": "hi", "max_new_tokens": 3}
        ) as resp:
            body = b"".join(resp.iter_bytes()).decode()
        assert "[DONE]" in body
