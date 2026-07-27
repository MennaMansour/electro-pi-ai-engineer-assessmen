"""
Section 4 - basic load/latency test
=====================================

Fires N concurrent requests at the running service and reports, per
request and aggregated:
  - time-to-first-token (TTFT), measured against /generate/stream
  - total request latency, measured against /generate

Usage:
    python app.py &                 # or: uvicorn app:app --port 8000 &
    python load_test.py --n 10 --url http://localhost:8000
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time

import httpx

PROMPT = "Explain what a REST API is to a complete beginner in 3 sentences."


async def one_streaming_request(client: httpx.AsyncClient, url: str) -> float:
    """Returns time-to-first-token in seconds."""
    t0 = time.perf_counter()
    ttft = None
    async with client.stream(
        "POST",
        f"{url}/generate/stream",
        json={"prompt": PROMPT, "max_new_tokens": 64},
        timeout=60,
    ) as response:
        async for chunk in response.aiter_bytes():
            if chunk and ttft is None:
                ttft = time.perf_counter() - t0
                break
    return ttft if ttft is not None else time.perf_counter() - t0


async def one_full_request(client: httpx.AsyncClient, url: str) -> float:
    """Returns total end-to-end latency in seconds (non-streaming)."""
    t0 = time.perf_counter()
    resp = await client.post(
        f"{url}/generate",
        json={"prompt": PROMPT, "max_new_tokens": 64},
        timeout=60,
    )
    resp.raise_for_status()
    return time.perf_counter() - t0


def summarize(label: str, samples: list[float]) -> None:
    samples_sorted = sorted(samples)
    p50 = statistics.median(samples_sorted)
    p95 = samples_sorted[min(int(len(samples_sorted) * 0.95), len(samples_sorted) - 1)]
    print(
        f"{label}: n={len(samples)}  "
        f"min={min(samples):.3f}s  p50={p50:.3f}s  p95={p95:.3f}s  "
        f"max={max(samples):.3f}s  mean={statistics.mean(samples):.3f}s"
    )


async def main(n: int, url: str) -> None:
    async with httpx.AsyncClient() as client:
        # sanity check the service is up before hammering it
        health = await client.get(f"{url}/health", timeout=10)
        health.raise_for_status()
        print(f"Service reachable: {health.json()}\n")

        print(f"Firing {n} concurrent streaming requests (measuring TTFT)...")
        ttft_results = await asyncio.gather(
            *[one_streaming_request(client, url) for _ in range(n)]
        )
        summarize("Time-to-first-token", ttft_results)

        print(f"\nFiring {n} concurrent non-streaming requests (measuring total latency)...")
        latency_results = await asyncio.gather(
            *[one_full_request(client, url) for _ in range(n)]
        )
        summarize("Total latency", latency_results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--url", type=str, default="http://localhost:8000")
    args = parser.parse_args()
    asyncio.run(main(args.n, args.url))
