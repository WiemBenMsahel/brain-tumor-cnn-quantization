"""Définition des métriques Prometheus pour le monitoring du déploiement Edge P02.

Couvre les 4 axes recommandés par le guide Architectures de l'IA :
1. Performance / SLA (latence p50/p95/p99, prétraitement, bout-en-bout, débit, erreurs)
2. Ressources (RAM RSS vs seuil 60 Mo, CPU %, taille modèle sur disque)
3. Qualité modèle & données (classes prédites, confiance, prédictions incertaines, dérive d'intensité)
4. Suivi métier (accuracy / recall min de validation, recall expert par classe via /feedback/recall)
"""

from __future__ import annotations

import os
from typing import Iterable

import psutil
from prometheus_client import Counter, Gauge, Histogram

# Buckets fins autour de 1 ms -> 50 ms pour mesurer précisément p50/p95/p99 CPU INT8 & prétraitement
LATENCY_BUCKETS_S = (
    0.0005, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.010,
    0.012, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050, 0.075, 0.100, 0.250, 0.500,
)
CONFIDENCE_BUCKETS = (0.25, 0.35, 0.45, 0.55, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.99, 1.0)
INTENSITY_BUCKETS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.75, 0.90, 1.0)

INFERENCE_DURATION_S = Histogram(
    "edge_inference_duration_seconds",
    "Temps d'inférence pur du modèle (hors prétraitement), en secondes",
    ["model_variant", "mode"],
    buckets=LATENCY_BUCKETS_S,
)
PREPROCESS_DURATION_S = Histogram(
    "edge_preprocess_duration_seconds",
    "Temps de prétraitement de l'image (décodage + gris + resize + normalisation)",
    buckets=LATENCY_BUCKETS_S,
)
END_TO_END_DURATION_S = Histogram(
    "edge_end_to_end_duration_seconds",
    "Temps total bout-en-bout (prétraitement + inférence)",
    ["model_variant", "mode"],
    buckets=LATENCY_BUCKETS_S,
)

INFERENCES_TOTAL = Counter(
    "edge_inferences_total",
    "Nombre total d'inférences réussies par classe prédite",
    ["predicted_class", "model_variant", "mode"],
)
INFERENCE_ERRORS_TOTAL = Counter(
    "edge_inference_errors_total",
    "Nombre total d'erreurs d'inférence",
    ["error_type"],
)
LOW_CONFIDENCE_TOTAL = Counter(
    "edge_low_confidence_predictions_total",
    "Nombre de prédictions sous le seuil de confiance (à relire par un expert)",
    ["predicted_class"],
)

PREDICTION_CONFIDENCE = Histogram(
    "edge_prediction_confidence",
    "Distribution des scores de confiance softmax (0 à 1)",
    ["predicted_class"],
    buckets=CONFIDENCE_BUCKETS,
)
INPUT_INTENSITY_MEAN = Histogram(
    "edge_input_intensity_mean",
    "Distribution de la luminosité moyenne des images entrantes (détection de dérive)",
    buckets=INTENSITY_BUCKETS,
)
INPUT_INTENSITY_STD = Histogram(
    "edge_input_intensity_std",
    "Distribution du contraste (écart-type) des images entrantes (détection de dérive)",
    buckets=INTENSITY_BUCKETS,
)

PROCESS_MEMORY_BYTES = Gauge(
    "edge_process_memory_bytes",
    "Mémoire RAM résidente (RSS) du service d'inférence, en octets",
)
PROCESS_CPU_PERCENT = Gauge(
    "edge_process_cpu_percent",
    "Utilisation CPU du service d'inférence (%)",
)
MODEL_SIZE_BYTES = Gauge(
    "edge_model_size_bytes",
    "Taille du fichier modèle déployé sur disque, en octets",
    ["model_variant"],
)
MODEL_INFO = Gauge(
    "edge_model_info",
    "Métadonnées du modèle actif (valeur toujours égale à 1)",
    ["model_variant", "device", "format", "mode"],
)

SLA_LATENCY_P95_MS = Gauge(
    "edge_sla_latency_p95_threshold_ms",
    "Seuil SLA cahier des charges : latence p95 maximale (ms)",
)
SLA_MEMORY_MB = Gauge(
    "edge_sla_memory_threshold_mb",
    "Seuil SLA cahier des charges : mémoire RAM maximale (Mo)",
)
SLA_RECALL_MIN_PCT = Gauge(
    "edge_sla_recall_min_threshold_percent",
    "Seuil SLA cahier des charges : recall minimal par classe (%)",
)

VALIDATION_ACCURACY_PCT = Gauge(
    "edge_validation_accuracy_percent",
    "Accuracy de référence mesurée sur le jeu de test (Kaggle)",
    ["model_variant"],
)
VALIDATION_RECALL_MIN_PCT = Gauge(
    "edge_validation_recall_min_percent",
    "Recall minimal par classe mesuré sur le jeu de test (Kaggle)",
    ["model_variant"],
)
EXPERT_REVIEW_RECALL_PCT = Gauge(
    "edge_expert_review_recall_percent",
    "Recall par classe mesuré sur un échantillon relu par un expert (feedback MLOps)",
    ["class_name"],
)

ERROR_TYPES = ("empty_file", "file_too_large", "read_error", "invalid_image", "inference_error")


def init_series(class_names: Iterable[str], model_variant: str, mode: str) -> None:
    """Crée les compteurs à 0 dès le démarrage.

    Sans cela, une série absente rend l'expression PromQL vide : l'alerte sur le taux d'erreurs
    ne se déclencherait pas si toutes les requêtes échouaient depuis le démarrage.
    """
    for cls in class_names:
        INFERENCES_TOTAL.labels(predicted_class=cls, model_variant=model_variant, mode=mode)
        LOW_CONFIDENCE_TOTAL.labels(predicted_class=cls)
    for error_type in ERROR_TYPES:
        INFERENCE_ERRORS_TOTAL.labels(error_type=error_type)


_PROC = psutil.Process(os.getpid())
_PROC.cpu_percent(interval=None)  # amorce la mesure CPU


def refresh_system_metrics() -> None:
    """Met à jour les jauges système (RAM RSS et CPU %) avant chaque scrape Prometheus."""
    PROCESS_MEMORY_BYTES.set(_PROC.memory_info().rss)
    PROCESS_CPU_PERCENT.set(_PROC.cpu_percent(interval=None))
