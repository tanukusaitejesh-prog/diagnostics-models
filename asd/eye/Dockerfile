# ASD eye tracking (GazeTrack) model server
#   docker build -t diag/asd-eye .
#   docker run -p 8005:8000 diag/asd-eye
# The model code and frozen_model.joblib (200 KB) are baked into the image.
# To try another artifact without rebuilding, mount a folder holding frozen_model.joblib at /models.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# frozen_model.joblib was saved with scikit-learn 1.6.1.
RUN pip install numpy pandas "scikit-learn==1.6.1" joblib \
        "fastapi>=0.110" "uvicorn[standard]>=0.29" python-multipart

WORKDIR /app
COPY app.py minds_model.py inference.py feature_engineering.py report.py frozen_model.joblib ./
RUN useradd --create-home --uid 1000 app
USER app
ENV CODE_DIR=/app MODEL_DIR=/models PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/livez', timeout=4)" || exit 1
CMD ["python", "app.py"]
