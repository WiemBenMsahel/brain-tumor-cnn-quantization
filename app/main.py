"""Service d'inférence Edge (FastAPI + TorchScript INT8 CPU) instrumenté pour Prometheus.

Endpoints :
- POST /predict          : prédiction sur une image IRM (upload multipart `file`)
- POST /feedback/recall  : mise à jour du recall par classe après relecture expert
- GET  /health           : état du service (liveness)
- GET  /ready            : disponibilité du modèle (readiness)
- GET  /model-info       : métadonnées du modèle actif et du cahier des charges
- GET  /metrics          : exposition des métriques Prometheus
"""

from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict

import numpy as np
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.metrics import (
    END_TO_END_DURATION_S,
    EXPERT_REVIEW_RECALL_PCT,
    INFERENCE_DURATION_S,
    INFERENCE_ERRORS_TOTAL,
    INFERENCES_TOTAL,
    INPUT_INTENSITY_MEAN,
    INPUT_INTENSITY_STD,
    LOW_CONFIDENCE_TOTAL,
    MODEL_INFO,
    MODEL_SIZE_BYTES,
    PREDICTION_CONFIDENCE,
    PREPROCESS_DURATION_S,
    SLA_LATENCY_P95_MS,
    SLA_MEMORY_MB,
    SLA_RECALL_MIN_PCT,
    VALIDATION_ACCURACY_PCT,
    VALIDATION_RECALL_MIN_PCT,
    init_series,
    refresh_system_metrics,
)
from app.preprocess import CLASS_NAMES, IMG_SIZE, preprocess_image_bytes

logger = logging.getLogger("edge-api")

# Configuration via variables d'environnement (modifiables dans docker-compose.yml)
MODEL_PATH = Path(os.getenv("MODEL_PATH", "/app/models/cnn_int8_cpu.pt"))
MODEL_VARIANT = os.getenv("MODEL_VARIANT", "INT8 (CPU)")
CPU_THREADS = int(os.getenv("CPU_THREADS", "4"))
LOW_CONF_THRESHOLD = float(os.getenv("LOW_CONF_THRESHOLD", "0.60"))
ALLOW_DEMO_MODE = os.getenv("ALLOW_DEMO_MODE", "false").lower() in ("1", "true", "yes")
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "10")) * 1_000_000)
# Résultats du benchmark : source unique des valeurs de référence exposées à Prometheus
MODEL_METRICS_PATH = Path(
    os.getenv("MODEL_METRICS_PATH", str(Path(__file__).resolve().parents[1] / "results" / "model_metrics.json"))
)

# Seuils du cahier des charges Edge (cf. notebook §1)
SLA_LATENCY_THRESHOLD_MS = float(os.getenv("SLA_LATENCY_THRESHOLD_MS", "20.0"))
SLA_MEMORY_THRESHOLD_MB = float(os.getenv("SLA_MEMORY_THRESHOLD_MB", "60.0"))
SLA_RECALL_MIN_THRESHOLD_PCT = float(os.getenv("SLA_RECALL_MIN_THRESHOLD_PCT", "80.0"))


class ModelRunner:
    """Encapsule le modèle TorchScript réel ou un mode simulation transparent pour la démo."""

    def __init__(self) -> None:
        self.model = None
        self.torch = None
        self.mode = "unloaded"
        self.model_size_bytes = 0
        self.format = "TorchScript"
        self.device = "cpu"
        # Une inférence à la fois : chacune utilise déjà CPU_THREADS threads, les exécuter
        # en parallèle surchargerait le CPU et fausserait la latence mesurée.
        self.lock = threading.Lock()

    def load(self) -> None:
        if MODEL_PATH.exists():
            import torch

            torch.set_num_threads(CPU_THREADS)
            if "INT8" in MODEL_VARIANT.upper():
                # fbgemm/x86 : serveurs x86 ; qnnpack : ARM (Raspberry Pi, Jetson) ; onednn : Windows
                supported = torch.backends.quantized.supported_engines
                engine = next((e for e in ("fbgemm", "x86", "qnnpack", "onednn") if e in supported), None)
                if engine is None:
                    raise RuntimeError(f"Aucun moteur INT8 disponible dans ce build PyTorch : {supported}")
                torch.backends.quantized.engine = engine
            self.torch = torch
            self.model = torch.jit.load(str(MODEL_PATH), map_location="cpu").eval()
            self.model_size_bytes = MODEL_PATH.stat().st_size
            self.mode = "real"
            # Chauffe (évite un pic de latence sur la première requête réelle)
            dummy = torch.randn(1, 1, IMG_SIZE, IMG_SIZE)
            with torch.no_grad():
                for _ in range(5):
                    self.model(dummy)
        elif ALLOW_DEMO_MODE:
            # Mode simulation honnête : permet de démarrer Prometheus + Grafana même sans le fichier .pt Kaggle
            self.mode = "simulation"
            self.model_size_bytes = 446_000  # Taille de cnn_int8_cpu.pt mesurée sur Kaggle (0.446 Mo)
        else:
            raise RuntimeError(
                f"Modèle introuvable : {MODEL_PATH}. Copiez cnn_int8_cpu.pt dans models/ "
                "ou activez ALLOW_DEMO_MODE=true pour une démonstration."
            )

    def predict_proba(self, tensor_np: np.ndarray, intensity_mean: float) -> np.ndarray:
        """Retourne les probabilités softmax sur les 4 classes."""
        if self.mode == "real":
            t = self.torch.from_numpy(tensor_np)
            with self.torch.no_grad():
                logits = self.model(t)
                probs = self.torch.softmax(logits, dim=1)[0].cpu().numpy()
            return probs

        # Mode simulation : reproduit la latence réelle INT8 CPU (~3.68 ms p50, ~4.08 ms p95)
        # et des probabilités cohérentes avec le benchmark Kaggle
        sim_ms = max(2.5, random.gauss(3.68, 0.24))
        if random.random() < 0.04:
            sim_ms += random.uniform(2.0, 6.0)
        time.sleep(sim_ms / 1000.0)

        # Répartition réaliste (légèrement sensible à la luminosité pour illustrer la dérive)
        if intensity_mean > 0.55 or intensity_mean < 0.08:
            # Cas dérive image -> confiances plus faibles
            raw = np.array([0.38, 0.27, 0.20, 0.15]) + np.random.uniform(0.0, 0.12, size=4)
        else:
            cls_idx = random.choices([0, 1, 2, 3], weights=[0.24, 0.26, 0.26, 0.24])[0]
            raw = np.random.uniform(0.01, 0.08, size=4)
            raw[cls_idx] = random.uniform(0.68, 0.99)
        return raw / raw.sum()


runner = ModelRunner()


def publish_reference_metrics() -> None:
    """Publie accuracy / recall de test lus dans results/model_metrics.json."""
    if not MODEL_METRICS_PATH.exists():
        logger.warning("Métriques de référence absentes : %s", MODEL_METRICS_PATH)
        return
    ref = json.loads(MODEL_METRICS_PATH.read_text(encoding="utf-8"))
    if ref["classes"] != CLASS_NAMES:
        raise RuntimeError(f"Ordre des classes incohérent : {ref['classes']} != {CLASS_NAMES}")
    for name, values in ref["variants"].items():
        VALIDATION_ACCURACY_PCT.labels(model_variant=name).set(values["accuracy_pct"])
        VALIDATION_RECALL_MIN_PCT.labels(model_variant=name).set(values["recall_min_pct"])
    # Valeur initiale = recall de test ; remplacée ensuite via /feedback/recall
    for cls, val in ref["recall_per_class"].get(MODEL_VARIANT, {}).items():
        EXPERT_REVIEW_RECALL_PCT.labels(class_name=cls).set(val)


@asynccontextmanager
async def lifespan(app: FastAPI):
    runner.load()
    MODEL_SIZE_BYTES.labels(model_variant=MODEL_VARIANT).set(runner.model_size_bytes)
    MODEL_INFO.labels(
        model_variant=MODEL_VARIANT,
        device=runner.device,
        format=runner.format,
        mode=runner.mode,
    ).set(1)
    SLA_LATENCY_P95_MS.set(SLA_LATENCY_THRESHOLD_MS)
    SLA_MEMORY_MB.set(SLA_MEMORY_THRESHOLD_MB)
    SLA_RECALL_MIN_PCT.set(SLA_RECALL_MIN_THRESHOLD_PCT)

    init_series(CLASS_NAMES, MODEL_VARIANT, runner.mode)
    publish_reference_metrics()
    refresh_system_metrics()
    yield


app = FastAPI(
    title="P02 - Edge CNN MRI Inference API",
    description="Service d'inférence TorchScript INT8 CPU pour classification d'IRM cérébrales avec monitoring Prometheus/Grafana.",
    version="1.0.0",
    lifespan=lifespan,
)


class RecallFeedback(BaseModel):
    class_name: str = Field(..., description="Nom de la classe (glioma, meningioma, notumor, pituitary)")
    recall_percent: float = Field(..., ge=0.0, le=100.0, description="Recall mesuré par l'expert (%)")


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "mode": runner.mode, "variant": MODEL_VARIANT}


@app.get("/ready")
def ready() -> Dict[str, object]:
    if runner.mode == "unloaded":
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    return {"ready": True, "mode": runner.mode, "model_path": str(MODEL_PATH)}


@app.get("/model-info")
def model_info() -> Dict[str, object]:
    return {
        "model_variant": MODEL_VARIANT,
        "format": runner.format,
        "device": runner.device,
        "mode": runner.mode,
        "model_path": str(MODEL_PATH),
        "model_exists": MODEL_PATH.exists(),
        "model_size_mb": round(runner.model_size_bytes / 1e6, 3),
        "img_size": IMG_SIZE,
        "classes": CLASS_NAMES,
        "cpu_threads": CPU_THREADS,
        "sla": {
            "max_p95_latency_ms": SLA_LATENCY_THRESHOLD_MS,
            "max_memory_mb": SLA_MEMORY_THRESHOLD_MB,
            "min_class_recall_pct": SLA_RECALL_MIN_THRESHOLD_PCT,
            "low_confidence_threshold": LOW_CONF_THRESHOLD,
        },
        "note": (
            "Inférence réelle TorchScript."
            if runner.mode == "real"
            else "Mode simulation actif (copiez models/cnn_int8_cpu.pt depuis Kaggle puis redémarrez pour l'inférence réelle)."
        ),
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)) -> Dict[str, object]:
    # Fonction synchrone : FastAPI l'exécute dans un thread, /health et /metrics restent donc
    # disponibles pendant une inférence.
    t_total_start = time.perf_counter()

    try:
        raw_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            INFERENCE_ERRORS_TOTAL.labels(error_type="file_too_large").inc()
            raise HTTPException(status_code=413, detail=f"Image trop lourde (max {MAX_UPLOAD_BYTES / 1e6:g} Mo).")
        if not raw_bytes:
            INFERENCE_ERRORS_TOTAL.labels(error_type="empty_file").inc()
            raise HTTPException(status_code=400, detail="Fichier image vide.")
    except HTTPException:
        raise
    except Exception as exc:
        INFERENCE_ERRORS_TOTAL.labels(error_type="read_error").inc()
        raise HTTPException(status_code=400, detail=f"Lecture impossible : {exc}")

    # 1. Prétraitement (identique à eval_tf du notebook)
    t_pre_start = time.perf_counter()
    try:
        tensor_np, intensity_mean, intensity_std = preprocess_image_bytes(raw_bytes, IMG_SIZE)
    except Exception as exc:
        INFERENCE_ERRORS_TOTAL.labels(error_type="invalid_image").inc()
        raise HTTPException(status_code=400, detail=f"Image invalide : {exc}")
    pre_s = time.perf_counter() - t_pre_start

    # 2. Inférence
    try:
        with runner.lock:  # l'attente éventuelle compte dans le bout-en-bout, pas dans l'inférence
            t_inf_start = time.perf_counter()
            probs = runner.predict_proba(tensor_np, intensity_mean)
            inf_s = time.perf_counter() - t_inf_start
    except Exception as exc:
        INFERENCE_ERRORS_TOTAL.labels(error_type="inference_error").inc()
        logger.exception("Échec de l'inférence")  # le détail reste dans les logs, pas dans la réponse
        raise HTTPException(status_code=500, detail="Erreur d'inférence.") from exc
    total_s = time.perf_counter() - t_total_start

    pred_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])

    # 3. Enregistrement des métriques Prometheus
    PREPROCESS_DURATION_S.observe(pre_s)
    INFERENCE_DURATION_S.labels(model_variant=MODEL_VARIANT, mode=runner.mode).observe(inf_s)
    END_TO_END_DURATION_S.labels(model_variant=MODEL_VARIANT, mode=runner.mode).observe(total_s)
    INFERENCES_TOTAL.labels(predicted_class=pred_class, model_variant=MODEL_VARIANT, mode=runner.mode).inc()
    PREDICTION_CONFIDENCE.labels(predicted_class=pred_class).observe(confidence)
    INPUT_INTENSITY_MEAN.observe(intensity_mean)
    INPUT_INTENSITY_STD.observe(intensity_std)

    needs_review = confidence < LOW_CONF_THRESHOLD
    if needs_review:
        LOW_CONFIDENCE_TOTAL.labels(predicted_class=pred_class).inc()

    return {
        "predicted_class": pred_class,
        "confidence": round(confidence, 4),
        "needs_expert_review": needs_review,
        "probabilities": {cls: round(float(p), 4) for cls, p in zip(CLASS_NAMES, probs)},
        "latency_ms": {
            "preprocess": round(pre_s * 1000, 3),
            "inference": round(inf_s * 1000, 3),
            "end_to_end": round(total_s * 1000, 3),
        },
        "input_stats": {
            "intensity_mean": round(intensity_mean, 4),
            "intensity_std": round(intensity_std, 4),
        },
        "model_variant": MODEL_VARIANT,
        "mode": runner.mode,
    }


@app.post("/feedback/recall")
def update_expert_recall(feedback: RecallFeedback) -> Dict[str, object]:
    """Met à jour le recall par classe après audit humain (médecin/expert)."""
    if feedback.class_name not in CLASS_NAMES:
        raise HTTPException(status_code=400, detail=f"Classe inconnue. Valeurs valides : {CLASS_NAMES}")
    EXPERT_REVIEW_RECALL_PCT.labels(class_name=feedback.class_name).set(feedback.recall_percent)
    return {
        "updated": True,
        "class_name": feedback.class_name,
        "recall_percent": feedback.recall_percent,
        "below_sla": feedback.recall_percent < SLA_RECALL_MIN_THRESHOLD_PCT,
    }


@app.get("/metrics")
def metrics() -> Response:
    refresh_system_metrics()
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
