# Mini LLM inference service
#
# Two ways to build/run, controlled by MODEL_BACKEND at runtime:
#
#   Real GPU inference (needs `docker run --gpus all ...`):
#     docker build -t mini-llm-service .
#     docker run --gpus all -p 8000:8000 -e MODEL_BACKEND=transformers mini-llm-service
#
#   CPU-only / no-GPU smoke test of the API + streaming + Docker plumbing
#   (uses the dummy backend, same image, just a different env var):
#     docker run -p 8000:8000 -e MODEL_BACKEND=dummy mini-llm-service
#
# Base image includes CUDA runtime so bitsandbytes/torch GPU ops work
# when a GPU is actually passed in; the dummy backend works fine even
# without a GPU attached.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    MODEL_BACKEND=dummy

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY app.py config.py backends.py schemas.py .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["python3", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
