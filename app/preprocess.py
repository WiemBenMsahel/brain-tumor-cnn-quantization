"""Prétraitement strictement identique à eval_tf du notebook P02.

Étapes : niveaux de gris (1 canal) -> redimensionnement 128x128 -> [0, 1] -> normalisation [-1, 1].
Calcule aussi les statistiques d'intensité utilisées pour détecter une dérive de données (data drift).
"""

from __future__ import annotations

import io
from typing import Tuple

import numpy as np
from PIL import Image

IMG_SIZE = 128
MAX_PIXELS = 25_000_000  # refuse les images qui satureraient la RAM une fois décompressées
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


def preprocess_image_bytes(raw_bytes: bytes, img_size: int = IMG_SIZE) -> Tuple[np.ndarray, float, float]:
    """Convertit des octets image (JPEG/PNG) en tenseur NCHW float32 (1, 1, H, W).

    Retourne : (tensor_np, intensity_mean, intensity_std) où mean/std sont calculés sur [0, 1]
    afin d'être directement lisibles dans Prometheus/Grafana pour la détection de dérive.
    """
    with Image.open(io.BytesIO(raw_bytes)) as img:
        if img.width * img.height > MAX_PIXELS:
            raise ValueError(f"dimensions trop grandes ({img.width}x{img.height})")
        # RGB puis L : même enchaînement que ImageFolder + transforms.Grayscale à l'entraînement
        gray = img.convert("RGB").convert("L").resize((img_size, img_size), Image.Resampling.BILINEAR)
        arr_01 = np.asarray(gray, dtype=np.float32) / 255.0

    intensity_mean = float(arr_01.mean())
    intensity_std = float(arr_01.std())

    # Normalisation identique à transforms.Normalize([0.5], [0.5]) -> plage [-1, 1]
    norm = (arr_01 - 0.5) / 0.5
    tensor_np = norm[np.newaxis, np.newaxis, :, :]  # (1, 1, H, W)
    return tensor_np, intensity_mean, intensity_std
