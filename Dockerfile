FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface

# Docling needs poppler for PDF rendering; tesseract for the OCR fallback path.
# libgl1 + libglib2.0-0 are opencv-python runtime deps used by docling's table model.
RUN apt-get update && apt-get install -y --no-install-recommends \
        poppler-utils \
        tesseract-ocr \
        libgomp1 \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --upgrade pip \
 && pip install -r requirements.txt

COPY prism/  ./prism/
COPY eval/   ./eval/
COPY api/    ./api/
COPY ui/     ./ui/
COPY BUILD_PLAN.md README.md ./

RUN mkdir -p /app/chroma_db /app/figure_crops /root/.cache/huggingface

EXPOSE 8000 8501

# Default target = API. docker-compose overrides `command` for the UI service.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
