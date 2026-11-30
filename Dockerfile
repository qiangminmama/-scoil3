FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    SF_PORT=18090 \
    SF_DATA_DIR=/app/data

WORKDIR /app

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir fastapi "uvicorn[standard]" paramiko python-multipart httpx pillow pydantic

COPY app ./app
COPY industrial_cad ./industrial_cad
COPY tools ./tools
COPY worker ./worker
COPY frontend/dist ./frontend/dist
COPY web ./web
COPY run_docker.py ./run_docker.py

RUN mkdir -p /app/data /app/generated-views

EXPOSE 18090
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD curl -fs http://127.0.0.1:18090/api/health || exit 1

CMD ["python", "run_docker.py"]
