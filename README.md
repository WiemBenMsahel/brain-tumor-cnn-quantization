# P02 – Quantification d'un CNN pour déploiement Edge

Projet du cours **Architectures de l'IA** (ESEO Paris-Vélizy), réalisé en binôme.

> **Objectif.** Entraîner un petit CNN de référence (**FP32**) sur des IRM cérébrales, comparer des variantes **FP16 (GPU)** et **INT8 (CPU)** selon un cahier des charges Edge explicite, puis déployer et superviser le modèle avec **TorchScript, Docker, Prometheus et Grafana**.

![Pipeline expérimental](docs/architecture_pipeline.png)

## 1. Contenu du dépôt

```
p02-quantization-edge/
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
| FP32 (GPU) | GPU | 88.44 | 88.22 | 73.25 | 1.571 | 0.772 / 0.863 | 3.85 ms | 5 174.1 | 351.30 / 23.91 | ❌ (`glioma`) |
| FP16 (GPU) | GPU | 88.38 | 88.17 | 73.50 | 0.790 | 0.788 / 0.910 | 3.87 ms | 8 557.0 | 171.97 / 21.27 | ❌ (`glioma`) |
| FP32 (CPU) | CPU | 88.44 | 88.22 | 73.25 | 1.571 (TS: 1.612) | 12.450 / 13.327 | 15.53 ms | 48.5 | 88.32 / 29.46 | ❌ (`glioma`, RAM) |
| **INT8 (CPU)** | **CPU** | **88.44** | **88.20** | **72.25** | **0.409 (TS: 0.444)** | **6.751 / 7.577** | **9.83 ms** | **162.4** | **45.70 / 17.11** | ❌ (`glioma`) |

*\*Inclut le prétraitement médian mesuré séparément (**3.08 ms / image**).*  
*Test complémentaire FP16 GPU `channels_last` (NHWC) : latence p50 = `0.920 ms` | p95 = `1.043 ms`.*

**Gains relatifs (même appareil) :**
- **INT8 (CPU) vs FP32 (CPU) :** taille **÷3.84** (TorchScript : 1.612 → **0.444 Mo**, concordance **100.00 %**), latence p50 **×1.84**, débit **×3.35**, mémoire bs64 **÷1.93**, Δ accuracy **0.00 pt** (23 prédictions différentes sur 1 600).
- **FP16 (GPU) vs FP32 (GPU) :** taille **÷1.99**, latence p50 **×0.98**, débit **×1.65**, mémoire bs64 **÷2.04**, Δ accuracy **−0.06 pt** (3 prédictions différentes sur 1 600).

**Décision finale :** Aucune variante ne passe le seuil `Recall min ≥ 80 %` (`glioma` : 73.25 % FP32 / 72.25 % INT8, malgré une précision de 95.7 % sur `glioma` et 100 % de recall sur `notumor`). **`INT8 (CPU)` (TorchScript `cnn_int8_cpu.pt`)** est la **meilleure candidate technique** (seule variante CPU respectant latence, taille et mémoire), mais elle **n'est pas validée pour production** avant amélioration du recall sur `glioma`.

![Courbes de compromis](results/courbes_compromis.png)

## 5. Lancer le monitoring Prometheus + Grafana (Docker)

![Architecture de déploiement et monitoring](docs/architecture_monitoring.png)

1. *(Optionnel – mode réel)* Copiez votre fichier `cnn_int8_cpu.pt` dans `models/`. Sans ce fichier, l'API démarre en mode **`simulation`** transparent (~6.75 ms) pour tester immédiatement la stack.
2. Démarrez tous les services + le générateur de trafic de démonstration :
   ```bash
   docker compose --profile demo up --build
   ```
3. Ouvrez les interfaces :
   - **API FastAPI (Swagger)** : http://localhost:8000/docs
   - **Métriques Prometheus** : http://localhost:8000/metrics
   - **Prometheus (alertes)** : http://localhost:9090
   - **Grafana (dashboard pré-chargé)** : http://localhost:3000 (`admin` / `admin`)

## 6. Auteurs et licence

Binôme : **Wiem Ben M'sahel** et **Mohamed Hamza Allani** – ESEO Paris-Vélizy – 2026-2027. Code sous licence MIT (`LICENSE`).  
*Avertissement : projet pédagogique, ce modèle n'est pas un dispositif médical.*
