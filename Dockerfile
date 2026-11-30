# syntax=docker/dockerfile:1
FROM node:22.16.0-bookworm-slim@sha256:048ed02c5fd52e86fda6fbd2f6a76cf0d4492fd6c6fee9e2c463ed5108da0e34 AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --registry=https://registry.npmjs.org --replace-registry-host=always --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 SF_DATA_DIR=/data
WORKDIR /srv/scoil3
COPY requirements-container.txt .
RUN python -m pip install --no-cache-dir -r requirements-container.txt \
    && python -m pip check \
    && useradd --uid 10001 --create-home scoil3 \
    && install -d -o scoil3 -g scoil3 /data

COPY app/ app/
COPY industrial_cad/ industrial_cad/
COPY worker/ worker/
COPY tools/gen_views_sdxl.py tools/omvs_to_glb.py tools/
COPY web/ web/
COPY --from=frontend /build/dist/ frontend/dist/
COPY --from=frontend /build/node_modules/three/ frontend/node_modules/three/
USER scoil3
EXPOSE 8016
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8016"]
