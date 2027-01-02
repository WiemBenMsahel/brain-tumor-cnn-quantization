# Image légère CPU-only pour le déploiement Edge du modèle TorchScript INT8
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/cnn_int8_cpu.pt \
    MODEL_VARIANT="INT8 (CPU)" \
    CPU_THREADS=4 \
    ALLOW_DEMO_MODE=false

# Dépendances Python de l'API (sans GPU)
COPY app/requirements-api.txt /app/requirements-api.txt
# torch : même version que l'export Kaggle (results/environment.json), un fichier TorchScript
# n'étant pas garanti lisible par une version de PyTorch plus ancienne.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 \
    && pip install --no-cache-dir -r /app/requirements-api.txt

# Code applicatif + dossier modèles (monté en volume par docker-compose)
COPY app /app/app
COPY results/model_metrics.json /app/results/model_metrics.json
RUN mkdir -p /app/models && useradd --no-create-home --uid 10001 edge
USER edge

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
