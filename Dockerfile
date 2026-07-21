# =============================================================================
# Lane & Object Detection — production image
#
# This base image is CPU-only and works anywhere. For GPU-accelerated
# inference on a cloud server with an NVIDIA GPU, build with:
#   docker build --build-arg BASE_IMAGE=nvidia/cuda:12.1.0-runtime-ubuntu22.04 \
#                 --build-arg PYTHON_INSTALL=1 -t lane-object-detection:gpu .
# and run via `docker run --gpus all ...` (see docker-compose.yml gpu profile).
# =============================================================================
ARG BASE_IMAGE=python:3.10-slim
FROM ${BASE_IMAGE}

# System packages required by OpenCV (video I/O, image codecs) even in
# "headless" mode, plus ffmpeg for broad video-container/codec support.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first so Docker layer caching skips this step when
# only application code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY . .

RUN mkdir -p uploads output

# Pre-download the YOLOv8n weights at build time so the first request in
# production doesn't pay a cold-start download penalty.
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

ENV FLASK_DEBUG=0 \
    HOST=0.0.0.0 \
    PORT=5000 \
    PYTHONUNBUFFERED=1

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')" || exit 1

# Single worker process (see app.py note on why), multiple threads for
# concurrent upload + webcam requests within that process.
CMD ["gunicorn", "-w", "1", "--threads", "8", "--timeout", "120", "-b", "0.0.0.0:5000", "app:app"]
