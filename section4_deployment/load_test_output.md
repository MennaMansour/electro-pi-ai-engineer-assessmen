# Load test output (real, captured run)

Backend: `MODEL_BACKEND=dummy` (no GPU/model needed -- see backends.py). Command: `python load_test.py --n 10 --url http://localhost:8000`

```
Service reachable: {'status': 'ok', 'backend': 'dummy', 'model': 'Qwen/Qwen2.5-1.5B-Instruct'}

Firing 10 concurrent streaming requests (measuring TTFT)...
Time-to-first-token: n=10  min=0.176s  p50=0.218s  p95=0.220s  max=0.220s  mean=0.214s

Firing 10 concurrent non-streaming requests (measuring total latency)...
Total latency: n=10  min=0.996s  p50=1.001s  p95=1.004s  max=1.004s  mean=1.001s
```
