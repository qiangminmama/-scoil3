# syntax=docker/dockerfile:1
# Backend for the server deployment: the FastAPI app and the queue runner.
#
# Derived from the Dockerfile at the repository root, with three differences:
#   * no frontend stage: on this server nginx serves the React build from its own container;
#   * tools/seva/run_a.py is included: the runner uploads it to the GPU host for 24-view jobs;
#   * packages come from the Aliyun PyPI mirror, the only one this server reaches.
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 SF_DATA_DIR=/data
WORKDIR /srv/scoil3

COPY requirements-container.txt .
RUN python -m pip install --no-cache-dir --disable-pip-version-check \
        --index-url https://mirrors.aliyun.com/pypi/simple/ -r requirements-container.txt \
    && python -m pip check \
    && useradd --uid 10001 --create-home scoil3 \
    && install -d -o scoil3 -g scoil3 /data

# app.local_reconstruction imports tools.omvs_to_glb; the runner uploads run_a.py,
# and image generation uploads gen_views_sdxl.py.
COPY app/ app/
COPY industrial_cad/ industrial_cad/
COPY worker/ worker/
COPY tools/omvs_to_glb.py tools/gen_views_sdxl.py tools/
COPY tools/seva/run_a.py tools/seva/run_a.py
COPY web/ web/

USER scoil3
EXPOSE 8016
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8016"]
