"""
Offline / simulated test for the food-delivery voice agent.

This does NOT require a running LiveKit room, microphone, or speakers.
It uses livekit-agents' built-in testing utilities (`AgentSession.run`)
to drive the agent with text turns and inspect the resulting event
stream -- this is the same mechanism LiveKit's own test suite uses.

Only a real LLM key is required (OPENAI_API_KEY). STT/TTS are not
exercised here since `session.run()` operates on text, which is exactly
the "simulated session" the test brief asks for.

(Note: this file's `session` variable is a `livekit.agents.AgentSession`
instance from the SDK -- unrelated to this project's own `session.py`
module, which builds the *real* voice `AgentSession` for live calls.)

Run:
    export OPENAI_API_KEY=sk-...
    python test_agent.py
"""

from __future__ import annotations

import asyncio
import logging

from dotenv import load_dotenv
from livekit.agents import AgentSession
from livekit.plugins import openai

from agent import FoodDeliverySupportAgent

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("test-agent")


async def main() -> None:
    llm = openai.LLM(model="gpt-4o-mini")

    async with AgentSession(llm=llm) as session:
        await session.start(FoodDeliverySupportAgent())

        # --- Turn 1: should trigger get_order_status -------------------
        result = await session.run(
            user_input="Hi, can you check on order A1001 for me?"
        )
        print("\n=== Turn 1: order status lookup ===")
        for event in result.events:
            print(f"  [{event.type}] {getattr(event, 'item', event)}")

        # --- Turn 2: unknown order -> tool returns a graceful "not found"
        result = await session.run(user_input="What about order Z9999?")
        print("\n=== Turn 2: unknown order (graceful failure) ===")
        for event in result.events:
            print(f"  [{event.type}] {getattr(event, 'item', event)}")

        # --- Turn 3: should trigger request_refund ----------------------
        result = await session.run(
            user_input=(
                "That was delivered cold and late, I want a refund for A1003."
            )
        )
        print("\n=== Turn 3: refund request ===")
        for event in result.events:
            print(f"  [{event.type}] {getattr(event, 'item', event)}")


if __name__ == "__main__":
    asyncio.run(main())
