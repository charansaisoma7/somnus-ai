# syntax=docker/dockerfile:1.7
# SomnusAI API + worker image (one image, two commands). Build from the repo root:
#   docker build -f backend/Dockerfile -t somnus-api .
# Inference uses ONNX Runtime on CPU; PyTorch is not installed.

ARG PYTHON_VERSION=3.11

# ---- build: resolve and install dependencies into a virtualenv ---------------
FROM python:${PYTHON_VERSION}-slim AS build
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /src
COPY ml/pyproject.toml ml/README.md ml/
COPY ml/somnus ml/somnus
COPY backend/pyproject.toml backend/
COPY backend/app backend/app
# `somnus` core (numpy/scipy/mne, no torch) and the API's dependencies. The API
# package itself runs from source in the final image (it reads its demo files
# and the model relative to the repo layout), so its installed copy is removed.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install ./ml "./backend[redis]" \
 && pip uninstall -y somnus-api

# ---- runtime -----------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SOMNUS_ENV=production \
    SOMNUS_WORK_DIR=/data/work
RUN useradd --create-home --uid 10001 somnus \
 && mkdir -p /data/work \
 && chown somnus:somnus /data/work
COPY --from=build /opt/venv /opt/venv

# Same layout as the repository, so default paths resolve to /app/ml/models etc.
WORKDIR /app
COPY ml/models/somnus.onnx ml/models/model.json ml/models/
COPY reports/metrics.json reports/
COPY backend/app backend/app

USER somnus
WORKDIR /app/backend
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=2)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
