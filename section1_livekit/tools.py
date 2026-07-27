"""
Tool implementations + the mock backend they call.

Kept separate from `agent.py` so the *logic* the LLM can invoke (lookup,
refund) is unit-testable independently of the `Agent`/`AgentSession`
plumbing, and so a real backend integration later only touches this file.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("food-delivery-agent.tools")


class RefundServiceError(Exception):
    """Raised when the (simulated) refund backend is unreachable."""


@dataclass
class RefundResult:
    approved: bool
    reference: str
    message: str


@dataclass
class Order:
    order_id: str
    status: str
    eta_minutes: int
    courier: Optional[str]


class OrdersBackend:
    """Stand-in for a real orders microservice / DB client.

    Isolated behind this class (rather than a bare module-level dict) so
    a real HTTP/DB-backed implementation can be swapped in later with the
    same interface, and so tests can inject a fake backend without
    touching tool/agent code.
    """

    def __init__(self) -> None:
        self._orders = {
            "A1001": Order("A1001", "out_for_delivery", 12, "Ahmed"),
            "A1002": Order("A1002", "preparing", 25, None),
            "A1003": Order("A1003", "delivered", 0, "Sara"),
        }

    def get(self, order_id: str) -> Optional[Order]:
        return self._orders.get(order_id.strip().upper())

    def request_refund(self, order_id: str, reason: str) -> RefundResult:
        """Simulates a real payments/refund call, including an occasional
        transient failure so the tool's error-handling path is genuinely
        exercised (not just written and never hit).
        """
        logger.debug("refund backend call order_id=%s reason=%s", order_id, reason)
        if random.random() < 0.1:
            raise RefundServiceError("timeout contacting payments service")
        ref = f"RF-{order_id}-{random.randint(1000, 9999)}"
        return RefundResult(
            approved=True,
            reference=ref,
            message=f"Refund approved for order {order_id}. Reference: {ref}.",
        )


def format_order_status(order: Optional[Order], order_id: str) -> str:
    """Pure formatting logic for `get_order_status`, split out so it can be
    unit tested without a running AgentSession.
    """
    if order is None:
        return (
            f"No order found with id {order_id}. Please double check the "
            "order number and try again."
        )
    if order.status == "delivered":
        return f"Order {order_id} has already been delivered."
    courier_note = f" Your courier is {order.courier}." if order.courier else ""
    return (
        f"Order {order_id} is currently '{order.status}', estimated in "
        f"{order.eta_minutes} minutes.{courier_note}"
    )
