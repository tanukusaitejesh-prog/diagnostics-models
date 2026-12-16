# SchizoEye model server (scikit-learn only, no GPU needed)
#   docker build -t diag/schizoeye .
#   docker run -p 8002:8000 -v /path/to/schizoeye:/models:ro diag/schizoeye
# /models holds model.pkl, label_encoder.pkl, feature_names.pkl (MODEL_FILE picks another model file).
# Pin scikit-learn to the version the pickles were saved with: --build-arg SKLEARN_VERSION=1.x.y
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
ARG SKLEARN_VERSION=
# model.pkl is an XGBoost classifier, so xgboost must be installed to unpickle it.
RUN pip install "scikit-learn${SKLEARN_VERSION:+==$SKLEARN_VERSION}" xgboost numpy pandas joblib \
        "fastapi>=0.110" "uvicorn[standard]>=0.29"

WORKDIR /app
COPY app.py minds_model.py ./
RUN useradd --create-home --uid 1000 app
USER app
ENV MODEL_DIR=/models PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/livez', timeout=4)" || exit 1
CMD ["python", "app.py"]
