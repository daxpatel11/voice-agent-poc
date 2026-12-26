# Generic container image (any container host: Render via render.yaml, Cloud Run, ECS, Azure Container Apps, Fly, k8s).
# Hosts that inject $PORT (Render, Cloud Run) override the default below.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api ./api
COPY voice_agent ./voice_agent
COPY data ./data
COPY public ./public

RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health')"
# Secrets (LLM_API_KEY, STATE_SECRET, ...) come from the platform's env vars / secret store, never the image.
CMD ["sh", "-c", "uvicorn api.index:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
