# P02 – Quantification d'un CNN pour déploiement Edge

Projet du cours **Architectures de l'IA** (ESEO Paris-Vélizy), réalisé en binôme.

> **Objectif.** Entraîner un petit CNN de référence (**FP32**) sur des IRM cérébrales, comparer des variantes **FP16 (GPU)** et **INT8 (CPU)** selon un cahier des charges Edge explicite, puis déployer et superviser le modèle avec **TorchScript, Docker, Prometheus et Grafana**.

![Pipeline expérimental](docs/architecture_pipeline.png)

## 1. Contenu du dépôt

```
brain-tumor-cnn-quantization/
├── README.md
├── requirements.txt
├── docker-compose.yml                          # Stack Edge API + Prometheus + Grafana (+ générateur de trafic)
├── Dockerfile                                  # Conteneur CPU-only léger pour edge-api
├── LICENSE
├── notebooks/
│   └── P02_Quantification_CNN_Edge.ipynb       # Notebook exécuté de bout en bout (sorties réelles conservées)
├── app/
│   ├── main.py                                 # API FastAPI (/predict, /feedback/recall, /metrics, /health)
│   ├── metrics.py                              # Métriques Prometheus (latence, confiance, dérive, RAM, recall SLA)
│   ├── preprocess.py                           # Prétraitement identique au notebook (128×128 gris, [-1, 1])
│   └── requirements-api.txt                    # Dépendances légères de l'API
├── monitoring/
│   ├── prometheus/
│   │   ├── prometheus.yml                      # Scrape edge-api:8000/metrics toutes les 5 s
│   │   └── alerts.yml                          # 6 règles d'alerte SLA (latence, recall glioma, dérive, erreurs)
│   └── grafana/
│       ├── provisioning/                       # Datasource Prometheus + chargement auto du dashboard
│       └── dashboards/p02_edge_monitoring.json # Dashboard Grafana complet (21 panels)
├── scripts/
│   └── simulate_traffic.py                     # Générateur de trafic IRM (réel ou synthétique + dérive)
├── tests/                                      # Tests pytest (API, prétraitement, INT8 réel, monitoring)
├── results/                                    # Résultats réels extraits du notebook (CSV, PNG, JSON, MD)
├── docs/
│   ├── architecture_pipeline.png               # Schéma du pipeline expérimental
│   ├── architecture_deploiement.png            # Schéma conceptuel de déploiement
│   ├── architecture_monitoring.png             # Schéma Docker + Prometheus + Grafana
│   ├── CHECKLIST_LIVRABLES.md                  # Suivi guide / barème
│   ├── rapport.md                              # Rapport complet
│   └── rapport.html                            # Rapport mis en page (imprimable en PDF via Ctrl+P)
└── models/                                     # Déposer cnn_int8_cpu.pt ici (non versionné Git)
```

## 2. Cahier des charges Edge

| Contrainte | Seuil SLA |
|---|---|
| Perte d'accuracy maximale vs FP32 | ≤ 1.0 point |
| Recall minimal par classe | ≥ 80.0 % |
| Latence p95 (1 image, batch=1) | ≤ 20.0 ms |
| Taille du modèle | ≤ 5.0 Mo |
| Mémoire CPU maximale (lot de 64) | ≤ 60.0 Mo |
| Appareil cible | **CPU** |

## 3. Protocole : pourquoi FP32 (GPU & CPU), FP16 (GPU) et INT8 (CPU) ?

- **FP32** est mesuré sur **GPU et CPU** pour servir de baseline sur **chaque** appareil (comparer la précision numérique sans mélanger l'effet du matériel).
- **FP16** est testé sur **GPU** car le Tesla T4 dispose de **Tensor Cores (SM75)** dédiés ; un CPU x86 sans AVX-512 FP16 émule le FP16 en FP32 et devient généralement plus lent.
- **INT8 (`fbgemm`)** est testé sur **CPU**, moteur quantifié PyTorch optimisé pour x86 (AVX2/VNNI).

## 4. Résultats réels (Kaggle – Brain Tumor MRI Dataset)

Machine : `Intel Xeon @ 2.00 GHz` (4 cœurs / 4 threads), `2× Tesla T4` (`cuda:0` utilisé), `PyTorch 2.11.0+cu130`, `SEED=42`.  
Jeu de test : **1 600 images** (400 par classe : `glioma`, `meningioma`, `notumor`, `pituitary`).

| Variante | Appareil | Accuracy (%) | Macro-F1 (%) | Recall min (%) | Taille (Mo) | Latence p50 / p95 (ms) | Bout-en-bout p50* | Débit bs64 (img/s) | Mémoire bs64 / bs1 (Mo) | Conforme SLA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| FP32 (GPU) | GPU | 88.44 | 88.22 | 73.25 | 1.571 | 0.916 / 1.032 | 4.07 ms | 5 137.2 | 351.33 / 23.95 | ❌ (`glioma`) |
| FP16 (GPU) | GPU | 88.38 | 88.17 | 73.50 | 0.790 | 1.015 / 1.170 | 4.17 ms | 8 225.3 | 172.00 / 21.30 | ❌ (`glioma`) |
| FP32 (CPU) | CPU | 88.44 | 88.22 | 73.25 | 1.571 (TS: 1.615) | 6.602 / 7.331 | 9.75 ms | 100.7 | 57.95 / 29.64 | ❌ (`glioma`) |
| **INT8 (CPU)** | **CPU** | **88.44** | **88.20** | **72.25** | **0.409 (TS: 0.446)** | **3.685 / 4.083** | **6.83 ms** | **328.0** | **45.83 / 17.25** | ❌ (`glioma`) |

*\*Inclut le prétraitement médian mesuré séparément (**3.15 ms / image**).*  
*Test complémentaire FP16 GPU `channels_last` (NHWC) : latence p50 = `1.013 ms` | p95 = `1.168 ms`.*

**Gains relatifs (même appareil) :**
- **INT8 (CPU) vs FP32 (CPU) :** taille **÷3.84** (TorchScript : 1.615 → **0.446 Mo**, concordance **100.00 %** sur 320 images), latence p50 **×1.79**, débit **×3.26**, mémoire bs64 **÷1.26**, Δ accuracy **0.00 pt** (23 prédictions différentes sur 1 600).
- **FP16 (GPU) vs FP32 (GPU) :** taille **÷1.99**, latence p50 **×0.90** (plus lent à batch=1), débit **×1.60**, mémoire bs64 **÷2.04**, Δ accuracy **−0.06 pt** (3 prédictions différentes sur 1 600).

**Décision finale :** Aucune variante ne passe le seuil `Recall min ≥ 80 %` (`glioma` : 73.25 % FP32 / 72.25 % INT8, malgré une précision de 95.7 % sur `glioma` et 100 % de recall sur `notumor`). **`INT8 (CPU)` (TorchScript `cnn_int8_cpu.pt`)** est la **meilleure candidate technique** (la plus rapide et la plus légère sur CPU ; `FP32 (CPU)` respecte aussi latence, taille et mémoire, mais de justesse pour la RAM : 57.95 Mo pour 60 Mo), mais elle **n'est pas validée pour production** avant amélioration du recall sur `glioma`.

![Courbes de compromis](results/courbes_compromis.png)

## 5. Lancer le monitoring Prometheus + Grafana (Docker)

![Architecture de déploiement et monitoring](docs/architecture_monitoring.png)

1. *(Optionnel – mode réel)* Copiez votre fichier `cnn_int8_cpu.pt` dans `models/`. Sans ce fichier, l'API démarre en mode **`simulation`** transparent (~3.68 ms) pour tester immédiatement la stack.
2. Démarrez tous les services + le générateur de trafic de démonstration :
   ```bash
   docker compose --profile demo up --build
   ```
3. Ouvrez les interfaces :
   - **API FastAPI (Swagger)** : http://localhost:8000/docs
   - **Métriques Prometheus** : http://localhost:8000/metrics
   - **Prometheus (alertes)** : http://localhost:9090
   - **Grafana (dashboard pré-chargé)** : http://localhost:3000 (`admin` / `admin`)

Sans modèle, les prédictions du mode `simulation` sont **aléatoires** : la réponse de `/predict` l'indique dans le champ `mode`. Pour interdire ce mode, lancez avec `ALLOW_DEMO_MODE=false`. Le mot de passe Grafana se change avec `GRAFANA_ADMIN_PASSWORD`. Prometheus et Grafana ne sont accessibles que depuis la machine hôte.

## 6. Tests

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r app/requirements-api.txt pytest httpx pyyaml
python -m pytest
```

## 7. Auteurs et licence

Binôme : **Wiem Ben M'sahel** et **Mohamed Hamza Allani** – ESEO Paris-Vélizy – 2026-2027. Code sous licence MIT (`LICENSE`).  
*Avertissement : projet pédagogique, ce modèle n'est pas un dispositif médical.*
