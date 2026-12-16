# Depression - speech model server
#   docker build -t diag/depression-speech .
#   docker run -p 8001:8000 -v /path/to/depression-artifacts:/models:ro diag/depression-speech
# /models holds fold_1_schnet.pth, depression_model_v11.pkl, fusion_model_v1.pkl
# (depression_models_colab.zip) and optionally clinical_bert_local/. Without it, Bio_ClinicalBERT
# (~420 MB) is downloaded from Hugging Face at every cold start.
# CPU-only image: --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
ARG TORCH_INDEX=
# torch >= 2.6 is required: transformers refuses to torch.load Bio_ClinicalBERT's pytorch_model.bin on
# older torch (CVE-2025-32434). torchaudio must match torch exactly.
RUN pip install "torch==2.6.0" "torchaudio==2.6.0" ${TORCH_INDEX:+--index-url $TORCH_INDEX}
# The pickles were written with scikit-learn 1.6.1 and NumPy 2.x: other versions fail to load them or warn.
RUN pip install "scikit-learn==1.6.1" "numpy>=2,<3" "transformers>=4.40,<5" vaderSentiment soundfile \
        "fastapi>=0.110" "uvicorn[standard]>=0.29" python-multipart

WORKDIR /app
COPY app.py minds_model.py ./
RUN useradd --create-home --uid 1000 app && mkdir -p /tmp/hf && chown app /tmp/hf
USER app
ENV MODEL_DIR=/models PORT=8000 HF_HOME=/tmp/hf
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/livez', timeout=4)" || exit 1
CMD ["python", "app.py"]
