"""
Section 1 - LiveKit Agents (Real-time Voice AI)
=================================================

`FoodDeliverySupportAgent` holds the persona (instructions) and the
tools the LLM is allowed to call. It is intentionally decoupled from any
specific STT/LLM/TTS vendor -- those are only wired together in
`session.py`, via the `AgentSession(...)` constructor. Swapping a
provider means changing `session.py`, not this file (see README Task 1.2).

Run as a real LiveKit worker with:      python session.py dev
Run the simulated/offline test with:    python test_agent.py
"""

from __future__ import annotations

import logging

from livekit.agents import Agent, RunContext
from livekit.agents.llm import function_tool

from config import DEFAULT_CONFIG, AgentConfig
from tools import OrdersBackend, RefundServiceError, format_order_status

logger = logging.getLogger("food-delivery-agent")


class FoodDeliverySupportAgent(Agent):
    """A support assistant for a food delivery app.

    Holds the persona (instructions) and the tools the LLM is allowed to
    call. Nothing here is provider-specific -- this class works unchanged
    regardless of which STT/LLM/TTS is plugged into the AgentSession.
    """

    def __init__(
        self,
        config: AgentConfig = DEFAULT_CONFIG,
        orders_backend: OrdersBackend | None = None,
    ) -> None:
        super().__init__(
            instructions=(
                f"You are {config.persona_name}, a friendly, concise support "
                f"assistant for a food delivery app called '{config.product_name}'. "
                "Help users track orders and, when appropriate, process refunds. "
                "Always use the provided tools to look up real data instead of "
                "guessing an order's status. Keep responses short and "
                "conversational, suitable for being read aloud over voice. If a "
                "tool call fails or an order isn't found, apologize and ask the "
                "user to double check the order number."
            )
        )
        # Injected rather than imported directly, so tests can swap in a
        # fake backend without touching this class.
        self._orders = orders_backend or OrdersBackend()

    # ------------------------------------------------------------------
    # Tool #1 (required): order status lookup
    # ------------------------------------------------------------------
    @function_tool
    async def get_order_status(self, context: RunContext, order_id: str) -> str:
        """Look up the current status of a food delivery order.

        Args:
            order_id: The order identifier, e.g. "A1001".
        """
        logger.info("tool_call get_order_status(order_id=%s)", order_id)
        order = self._orders.get(order_id)
        return format_order_status(order, order_id.strip().upper())

    # ------------------------------------------------------------------
    # Tool #2 (extra, demonstrates a second tool + failure handling)
    # ------------------------------------------------------------------
    @function_tool
    async def request_refund(
        self, context: RunContext, order_id: str, reason: str
    ) -> str:
        """Request a refund for a delivered or problematic order.

        Args:
            order_id: The order identifier, e.g. "A1001".
            reason: A short reason for the refund request.
        """
        logger.info("tool_call request_refund(order_id=%s, reason=%s)", order_id, reason)
        normalized_id = order_id.strip().upper()
        order = self._orders.get(normalized_id)
        if order is None:
            # Explicit, structured failure -> the LLM gets a clear signal
            # instead of a stack trace, and can relay it to the user.
            return f"ERROR: order {normalized_id} does not exist, cannot refund."

        try:
            result = self._orders.request_refund(normalized_id, reason)
        except RefundServiceError as exc:
            logger.warning("refund service failed for %s: %s", normalized_id, exc)
            return (
                "ERROR: the refund service is temporarily unavailable. "
                "Please tell the user we'll email them once it's processed."
            )
        return result.message
