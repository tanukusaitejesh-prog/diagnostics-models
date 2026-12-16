# ASD gait - skeletal (Explainable-ASD-Gait, MS-G3D) model server
#   docker build -t diag/gait-skeletal .
#   docker run -p 8004:8000 -v /path/to/explainable-asd-gait:/models:ro diag/gait-skeletal
# /models is the explainable-asd-gait folder (backend/, v40_artifacts/, optionally ms-g3d/).
# A copy of MS-G3D is baked in at /opt/ms-g3d in case the mounted folder lacks it.
# CPU-only image: --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 libgomp1 \
    && git clone --depth 1 https://github.com/kenziyuliu/MS-G3D.git /opt/ms-g3d \
    && rm -rf /opt/ms-g3d/.git && apt-get purge -y git && apt-get autoremove -y && rm -rf /var/lib/apt/lists/*
ARG TORCH_INDEX=
RUN pip install "torch==2.5.1" ${TORCH_INDEX:+--index-url $TORCH_INDEX}
# Same packages the Colab server installed for this model (do NOT add the PyPI package `utils`:
# it shadows MS-G3D's utils.py).
# v40_artifacts/*.joblib were saved with scikit-learn 1.6.1 and hold an InterpretML EBM.
RUN pip install numpy scipy pyyaml "scikit-learn==1.6.1" lightgbm xgboost joblib catboost interpret pandas \
        "mediapipe>=0.10" opencv-python-headless \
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
