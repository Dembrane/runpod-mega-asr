FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH="/app/venv/bin:$PATH"

WORKDIR /app

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3.10 \
        python3.10-venv \
        python3.10-dev \
        ca-certificates \
        curl \
        git \
        pkg-config \
        build-essential \
        && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

# Copy FFmpeg binaries
COPY --from=mwader/static-ffmpeg:7.1.1 /ffmpeg /ffprobe /usr/local/bin/
RUN chmod +x /usr/local/bin/ffmpeg /usr/local/bin/ffprobe

# Create venv and install python dependencies
RUN python3.10 -m venv venv && \
    pip install --upgrade pip setuptools wheel

COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy source code before download/materialization so we can run the script
COPY src/ ./src/
COPY download_weights.py .

# Preload weights and pre-materialize LoRA checkpoint on CPU
RUN python download_weights.py

# Create non-root user
RUN useradd --create-home --shell /bin/bash --uid 1000 appuser && \
    chown -R appuser:appuser /app
USER appuser

COPY --chown=appuser:appuser handler.py .

STOPSIGNAL SIGINT
CMD ["python", "-u", "handler.py"]
