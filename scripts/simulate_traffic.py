"""Générateur de trafic synthétique pour tester l'API Edge et alimenter Prometheus/Grafana.

Exemples :
    python scripts/simulate_traffic.py --url http://localhost:8000 --rate 3.0
    python scripts/simulate_traffic.py --url http://localhost:8000 --images-dir ./sample_mris --count 100
    python scripts/simulate_traffic.py --url http://localhost:8000 --drift-demo
"""

from __future__ import annotations

import argparse
import io
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import requests
from PIL import Image


def make_synthetic_mri(drift: bool = False) -> bytes:
    """Crée une petite image en niveaux de gris ressemblant schématiquement à une coupe IRM."""
    size = 128
    yy, xx = np.ogrid[:size, :size]
    cx, cy = size / 2, size / 2
    # Fond sombre + ellipse "crâne/cerveau"
    dist = ((xx - cx) / 42.0) ** 2 + ((yy - cy) / 50.0) ** 2
    base = np.where(dist < 1.0, 0.42 + 0.14 * np.sin(xx / 6.0) * np.cos(yy / 6.0), 0.04)
    noise = np.random.normal(0.0, 0.04, (size, size))
    arr = np.clip(base + noise, 0.0, 1.0)

    if drift:
        # Simule une dérive d'acquisition (IRM surexposée / faible contraste)
        arr = np.clip(arr * 0.65 + 0.52, 0.0, 1.0)

    img = Image.fromarray((arr * 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description="Générateur de trafic pour l'API Edge P02")
    parser.add_argument("--url", default="http://localhost:8000", help="URL de base de l'API FastAPI")
    parser.add_argument("--rate", type=float, default=3.0, help="Requêtes par seconde")
    parser.add_argument("--count", type=int, default=0, help="Nombre total de requêtes (0 = infini)")
    parser.add_argument("--images-dir", type=Path, default=None, help="Dossier d'images IRM réelles (optionnel)")
    parser.add_argument("--drift-demo", action="store_true", help="Envoie uniquement des images en dérive (par défaut : 10 images sur 50)")
    args = parser.parse_args()

    files_pool = []
    if args.images_dir:
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        files_pool = [p for p in args.images_dir.rglob("*") if p.suffix.lower() in exts]
        if not files_pool:
            parser.error(f"Aucune image trouvée dans {args.images_dir}")
        print(f"Chargé {len(files_pool)} images réelles depuis {args.images_dir}")

    predict_url = args.url.rstrip("/") + "/predict"
    interval = 1.0 / max(args.rate, 0.1)
    sent = 0
    print(f"Envoi de trafic vers {predict_url} ({args.rate:.1f} req/s)...")

    while args.count == 0 or sent < args.count:
        t0 = time.perf_counter()
        use_drift = args.drift_demo or (sent > 0 and (sent % 50) >= 40)

        if files_pool:
            p = random.choice(files_pool)
            payload = p.read_bytes()
            fname = p.name
        else:
            payload = make_synthetic_mri(drift=use_drift)
            fname = "drift_mri.png" if use_drift else "synthetic_mri.png"

        try:
            r = requests.post(predict_url, files={"file": (fname, payload, "image/png")}, timeout=5.0)
            sent += 1
            if r.status_code == 200:
                d = r.json()
                if sent % 10 == 1:
                    print(
                        f"[{sent:5d}] pred={d['predicted_class']:10s} conf={d['confidence']:.2f} "
                        f"inf={d['latency_ms']['inference']:.2f}ms pre={d['latency_ms']['preprocess']:.2f}ms "
                        f"mode={d['mode']}"
                    )
            else:
                print(f"[{sent:5d}] HTTP {r.status_code}: {r.text[:120]}")
        except Exception as exc:
            print(f"Erreur connexion ({predict_url}) : {exc}")
            time.sleep(2.0)

        elapsed = time.perf_counter() - t0
        sleep_s = interval - elapsed
        if sleep_s > 0:
            time.sleep(sleep_s)

    print(f"Terminé : {sent} requêtes envoyées.")


if __name__ == "__main__":
    main()
