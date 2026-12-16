# ASD gait - pace (PACE-ASD) model server
#   docker build -t diag/gait-pace .
#   docker run -p 8003:8000 -v /path/to/PACE-ASD:/models:ro diag/gait-pace
# /models is a PACE-ASD folder: the legacy build from gait_api_dgx/PACE-ASD (src/inference_engine.py,
# configs/config.yaml, models_fullbody/) or the public 1.2.0 release (src/inference_api.py, models/release/).
# MediaPipe + OpenCV are included so the release engine can also take walking videos.
# CPU-only image: --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
ARG TORCH_INDEX=
RUN pip install "torch==2.5.1" ${TORCH_INDEX:+--index-url $TORCH_INDEX}
# Versions follow PACE-ASD's requirements.txt (NumPy 1.26 is what its checkpoints and MediaPipe 0.10.14 expect).
RUN pip install "numpy==1.26.4" "scipy==1.11.4" "scikit-learn==1.3.2" "pandas==2.1.4" "pyyaml==6.0.1" \
        "matplotlib==3.8.2" "mediapipe==0.10.14" "opencv-contrib-python==4.11.0.86" joblib tqdm \
        "fastapi>=0.110" "uvicorn[standard]>=0.29" python-multipart

WORKDIR /app
COPY app.py minds_model.py ./
RUN useradd --create-home --uid 1000 app
USER app
ENV MODEL_DIR=/models PORT=8000 MPLCONFIGDIR=/tmp/mpl
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/livez', timeout=4)" || exit 1
CMD ["python", "app.py"]
