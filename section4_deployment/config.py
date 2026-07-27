"""
Service configuration, centralized as a validated Pydantic Settings
object instead of scattered `os.getenv` calls across `app.py`.
"""

from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class ServiceSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    model_backend: Literal["transformers", "dummy"] = "dummy"
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"

    # Dummy backend tuning (only used when model_backend="dummy") -- lets
    # load_test.py exercise a realistic-shaped latency profile without a
    # GPU/model download.
    dummy_ttft_seconds: float = 0.15
    dummy_per_token_seconds: float = 0.02
    dummy_max_tokens_cap: int = 40

    default_max_new_tokens: int = 128
    request_max_new_tokens_ceiling: int = 512


def get_settings() -> ServiceSettings:
    return ServiceSettings()
