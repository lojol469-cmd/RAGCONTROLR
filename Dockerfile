FROM python:3.12-slim

# install system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    ffmpeg \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# copy requirements and install
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r /app/requirements.txt

# copy application code
COPY . /app

ENV MODEL_DIR=/app/models \
    VISUAL_RAG_BASE=/app \
    DATA_DIR=/app/data \
    CACHE_DIR=/app/cache

RUN mkdir -p /app/data /app/cache /app/models

EXPOSE 8899

CMD ["uvicorn", "app.rag_server:app", "--host", "0.0.0.0", "--port", "8899"]
