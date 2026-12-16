# ASD MRI model server (Fusion 0.7664: resting-state fMRI + structural MRI)
#   docker build -t diag/asd-mri .
#   docker run -p 8006:8000 -v <runtime>/mri-fusion:/models:ro diag/asd-mri
# The model package is not in the image: mount the unzipped Fusion package (with atlas-data/, which
# setup.cmd fetches) read-only at /models.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# The package checks for scikit-learn 1.9.1 exactly when it loads.
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && rm /tmp/requirements.txt

WORKDIR /app
COPY app.py minds_model.py ./
RUN useradd --create-home --uid 1000 app
USER app
ENV MODEL_DIR=/models PORT=8000 MPLCONFIGDIR=/tmp/mpl
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/livez', timeout=4)" || exit 1
CMD ["python", "app.py"]
