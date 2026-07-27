"""
Configuration for the LiveKit voice agent, centralized in one place so
`session.py` doesn't scatter `os.getenv` calls next to provider wiring.
"""

from __future__ import annotations

from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class AgentConfig:
    """Provider/model choices for the voice pipeline. Change these -- not
    `session.py`'s structure -- to swap models within the same providers.
    Swapping *providers* (e.g. Deepgram -> another STT vendor) is a
    `session.py` change; see its module docstring / README Task 1.2.
    """

    stt_model: str = "nova-3"
    llm_model: str = "gpt-4o-mini"
    tts_voice: str = "alloy"
    persona_name: str = "Nour"
    product_name: str = "Yalla Eats"


DEFAULT_CONFIG = AgentConfig()
