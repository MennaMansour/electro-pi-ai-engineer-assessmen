"""
Unit tests for the pure logic in tools.py -- deliberately independent of
livekit-agents, AgentSession, or any LLM call, so these run instantly
and without any API key.

Run:
    pip install pytest
    pytest test_tools.py -q
"""

from __future__ import annotations

from tools import OrdersBackend, format_order_status


def test_get_order_status_known_in_progress_order():
    backend = OrdersBackend()
    order = backend.get("a1001")  # lowercase/whitespace input is normalized
    message = format_order_status(order, "A1001")
    assert "out_for_delivery" in message
    assert "Ahmed" in message


def test_get_order_status_delivered_order_has_no_eta():
    backend = OrdersBackend()
    order = backend.get("A1003")
    message = format_order_status(order, "A1003")
    assert message == "Order A1003 has already been delivered."


def test_get_order_status_unknown_order_is_graceful_not_an_exception():
    backend = OrdersBackend()
    order = backend.get("Z9999")
    message = format_order_status(order, "Z9999")
    assert order is None
    assert "No order found" in message


def test_request_refund_eventually_succeeds_or_raises_typed_error():
    """The simulated backend has a ~10% transient failure rate; over many
    calls we should see both outcomes, and never an untyped exception.
    """
    backend = OrdersBackend()
    successes = 0
    for _ in range(50):
        try:
            result = backend.request_refund("A1003", "arrived cold")
            assert result.approved
            assert result.reference.startswith("RF-A1003-")
            successes += 1
        except Exception as exc:
            from tools import RefundServiceError

            assert isinstance(exc, RefundServiceError)
    assert successes > 0
