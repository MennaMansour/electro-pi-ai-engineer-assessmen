"""
Session wiring + LiveKit worker entrypoint.

This is the ONLY module in the whole agent that imports a vendor plugin
(Deepgram/OpenAI/Silero/Cartesia/...). `agent.py` and `tools.py` never
import a provider directly -- see README Task 1.2 for exactly what
changes here to swap a provider.

Run:
    python session.py dev
"""

from __future__ import annotations

import logging

from livekit.agents import AgentSession, JobContext, WorkerOptions, cli

from agent import FoodDeliverySupportAgent
from config import DEFAULT_CONFIG, AgentConfig

logger = logging.getLogger("food-delivery-agent.session")
logging.basicConfig(level=logging.INFO)


def build_voice_session(config: AgentConfig = DEFAULT_CONFIG) -> AgentSession:
    """Builds the real, full-duplex STT -> LLM -> TTS session used for an
    actual LiveKit room/call. Requires DEEPGRAM_API_KEY + OPENAI_API_KEY
    (or CARTESIA_API_KEY for TTS) to be set -- see .env.example.
    """
    from livekit.plugins import deepgram, openai, silero

    return AgentSession(
        vad=silero.VAD.load(),
        stt=deepgram.STT(model=config.stt_model),
        llm=openai.LLM(model=config.llm_model),
        tts=openai.TTS(voice=config.tts_voice),
    )


async def entrypoint(ctx: JobContext) -> None:
    """LiveKit worker entrypoint: connects to the room, starts the agent
    session, and greets the caller.
    """
    await ctx.connect()

    try:
        session = build_voice_session()
        await session.start(room=ctx.room, agent=FoodDeliverySupportAgent())
        await session.generate_reply(
            instructions=(
                f"Greet the user as {DEFAULT_CONFIG.persona_name} from "
                f"{DEFAULT_CONFIG.product_name} and ask how you can help."
            )
        )
    except Exception:
        # A failure here would otherwise kill the worker process silently
        # from the caller's perspective (dead air). Log loudly so an
        # operator sees it in worker logs, then re-raise so LiveKit's
        # own job-failure handling (retry/alerting) still takes over.
        logger.exception("Failed to start agent session for room %s", ctx.room.name)
        raise


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
