# Multi-stage. "runtime" serves the API on CPU with the `fake` diarizer/ASR
# backends, so the whole stack builds and boots for $0 with no model weights.
# "gpu" adds the torch/pyannote/NeMo/CTranslate2 stack for real transcription.
FROM python:3.11-slim AS runtime

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install "fastapi>=0.111" "uvicorn[standard]>=0.30" "pydantic>=2.7" \
    "pydantic-settings>=2.3" "python-multipart>=0.0.9" "numpy>=1.26" \
    "redis>=5.0" "sqlalchemy>=2.0" "orjson>=3.10"

COPY pyproject.toml README.md ./
COPY src ./src

# Weight-free backends: the runtime image must boot with no HF token, no
# download and no GPU. Real models are the `gpu` target.
ENV CCS_MODELS__DIARIZER=fake \
    CCS_MODELS__ASR=fake \
    CCS_MODELS__SUMMARIZER=extractive \
    CCS_MODELS__DEVICE=cpu

RUN pip install -e . --no-deps
EXPOSE 8000
HEALTHCHECK CMD python -c "import httpx; httpx.get('http://localhost:8000/healthz').raise_for_status()"

# create_app is a factory, so uvicorn needs --factory rather than an import path
# to a module-level app object.
CMD ["uvicorn", "--factory", "ctcspeech.api:create_app", "--host", "0.0.0.0", "--port", "8000"]

# ---- real-model image: diarization + ASR + summarisation ----
FROM runtime AS gpu
RUN pip install "torch>=2.3" --index-url https://download.pytorch.org/whl/cpu
RUN pip install "pyannote.audio>=3.3" "faster-whisper>=1.0" "ctranslate2>=4.3"
ENV CCS_MODELS__DIARIZER=pyannote \
    CCS_MODELS__ASR=faster_whisper \
    CCS_MODELS__DEVICE=auto
CMD ["uvicorn", "--factory", "ctcspeech.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
