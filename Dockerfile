# Image légère CPU-only pour le déploiement Edge du modèle TorchScript INT8
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/cnn_int8_cpu.pt \
    MODEL_VARIANT="INT8 (CPU)" \
    CPU_THREADS=4 \
    ALLOW_DEMO_MODE=true

# Dépendances Python de l'API (sans GPU)
COPY app/requirements-api.txt /app/requirements-api.txt
RUN pip install --no-cache-dir -r /app/requirements-api.txt \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.4.1

# Code applicatif + dossier modèles (monté en volume par docker-compose)
COPY app /app/app
RUN mkdir -p /app/models

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
