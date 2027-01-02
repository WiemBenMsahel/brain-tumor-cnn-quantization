# Rapport – P02 : Quantification d'un CNN pour déploiement Edge

**Cours :** Architectures de l'IA – ESEO Paris-Vélizy (2026–2027)  
**Dataset :** *Brain Tumor MRI Dataset* (Masoud Nickparvar, Kaggle) – 4 classes (`glioma`, `meningioma`, `notumor`, `pituitary`)  
**Plateforme de mesure :** Kaggle (`Intel Xeon @ 2.00 GHz`, 4 cœurs / 4 threads, 33.7 Go RAM, 2× `Tesla T4` dont `cuda:0` utilisé, `PyTorch 2.11.0+cu130`, `CUDA 13.0`)  
**Binôme :** Wiem Ben M'sahel & Mohamed Hamza Allani

---

## 1. Contexte et objectif

Un CNN de classification d'IRM cérébrales doit être déployé sur une machine Edge aux ressources limitées (CPU, mémoire restreinte, contrainte temps réel). L'objectif est d'étudier le compromis entre **précision numérique** (`FP32`, `FP16`, `INT8`), **taille disque**, **empreinte mémoire**, **latence**, **débit** et **qualité de classification** (accuracy globale, Macro-F1 et recall par classe).

> **Avertissement :** projet pédagogique — ce modèle **n'est pas un dispositif médical**.

## 2. Cahier des charges Edge

| Contrainte | Seuil SLA | Justification |
|---|---|---|
| Perte d'accuracy maximale vs FP32 | ≤ 1.0 pt | Préserver la qualité globale après quantification |
| Recall minimal par classe | ≥ 80.0 % | Éviter qu'une classe tumorale soit trop souvent manquée |
| Latence p95 (batch = 1) | ≤ 20.0 ms | Réactivité temps réel sur une image à la fois |
| Taille du fichier modèle | ≤ 5.0 Mo | Déploiement sur stockage Edge limité |
| Mémoire CPU maximale (lot de 64) | ≤ 60.0 Mo | Conteneur léger sur cible contrainte |
| Appareil cible | **CPU** | Déploiement sans GPU dédié |

## 3. Protocole expérimental et architecture

![Pipeline expérimental](architecture_pipeline.png)

- **Données :** 4 classes équilibrées. Entraînement `4 760` images (augmentation légère), validation `840` images, test officiel `1 600` images (400 par classe), calibration INT8 `300` images de train sans augmentation.
- **Prétraitement :** niveaux de gris (1 canal), redimensionnement `128×128`, normalisation `[-1, 1]`.
- **Modèle de référence (`SmallCNN`) :** 4 blocs `Conv2d(3×3) -> BatchNorm2d -> ReLU -> MaxPool2d(2)` (`1→32→64→128→256`), `AdaptiveAvgPool2d(1)`, `Dropout(0.3)`, `Linear(256, 4)` — **389 348 paramètres** (~1.56 Mo FP32).
- **Entraînement :** 30 epochs, `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), `CrossEntropyLoss(label_smoothing=0.05)`, `clip_grad_norm_(2.0)`, `CosineAnnealingLR`, sélection du checkpoint par score équilibré `0.6 × val_acc + 0.4 × val_min_recall` (meilleur epoch : 22, `val_acc=93.57 %`, `recall_min=91.0 %`, `score=92.52`), graine fixée (`SEED=42`).
- **Protocole de benchmark :** chauffe de 30 inférences, synchronisation CUDA avant/après chaque mesure, 200 itérations chronométrées par répétition (latence `batch=1`), 30 lots (débit `batch=64`), 3 répétitions. Mémoire GPU : pic alloué ; mémoire CPU : RAM résidente dans un **processus Python isolé**.

### Pourquoi FP32 sur GPU et CPU, FP16 uniquement sur GPU, et INT8 uniquement sur CPU ?

1. **Raison matérielle :** un CPU x86 sans AVX-512 FP16 émule le FP16 en FP32 (ajoutant un surcoût), alors que le GPU **Tesla T4** dispose de **Tensor Cores (SM75)** accélérant nativement le FP16. À l'inverse, le moteur entier PyTorch **`fbgemm` (INT8)** est dédié aux CPU x86 (AVX2/VNNI) et ne tourne pas sur CUDA.
2. **Raison scientifique :** pour isoler l'effet de la précision numérique de l'effet du matériel, chaque variante est comparée à sa baseline FP32 **sur le même appareil**.

## 4. Résultats de benchmark

| Variante | Appareil | Accuracy (%) | Macro-F1 (%) | Recall min (%) | Taille (Mo) | Latence p50 (ms) | Latence p95 (ms) | Bout-en-bout p50* | Débit bs64 (img/s) | Mémoire bs64 (Mo) | Mémoire bs1 (Mo) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 (GPU) | GPU | 88.44 | 88.22 | 73.25 | 1.571 | 0.916 ± 0.067 | 1.032 | 4.066 ms | 5 137.2 | 351.33 | 23.95 |
| FP16 (GPU) | GPU | 88.38 | 88.17 | 73.50 | 0.790 | 1.015 ± 0.046 | 1.170 | 4.165 ms | 8 225.3 | 172.00 | 21.30 |
| FP32 (CPU) | CPU | 88.44 | 88.22 | 73.25 | 1.571 (TS: 1.615) | 6.602 ± 0.048 | 7.331 | 9.752 ms | 100.7 | 57.95 | 29.64 |
| **INT8 (CPU)** | **CPU** | **88.44** | **88.20** | **72.25** | **0.409 (TS: 0.446)** | **3.685 ± 0.081** | **4.083** | **6.835 ms** | **328.0** | **45.83** | **17.25** |

*\*Inclut le prétraitement médian mesuré séparément : **3.15 ms / image**.*

### Gains relatifs (même appareil)

- **INT8 (CPU) vs FP32 (CPU) :** taille **÷3.84** (TorchScript : 1.615 → **0.446 Mo**, concordance **100.00 %** sur 320 images), latence p50 **×1.79**, débit **×3.26**, mémoire bs64 **÷1.26** (bs1 : **÷1.72**), Δ accuracy **0.00 pt** (23 prédictions différentes sur 1 600).
- **FP16 (GPU) vs FP32 (GPU) :** taille **÷1.99**, latence p50 **×0.90** (plus lent à `batch=1`), débit **×1.60**, mémoire bs64 **÷2.04**, Δ accuracy **−0.06 pt** (3 prédictions différentes sur 1 600).
- **Test complémentaire FP16 GPU `channels_last` (NHWC) :** latence p50 = **`1.013 ms`** | p95 = **`1.168 ms`** (aucun gain notable à `batch=1` par rapport au format NCHW : `1.015 ms`).

![Courbes de compromis](../results/courbes_compromis.png)

## 5. Analyse qualité : recall, précision et matrices de confusion

| Classe (400 img test chacune) | Recall FP32 (CPU/GPU) | Recall FP16 (GPU) | Recall INT8 (CPU) | Précision INT8 (CPU) | F1 INT8 (CPU) | SLA (≥ 80 %) |
|---|---:|---:|---:|---:|---:|---|
| **glioma** | 73.25 % | 73.50 % | **72.25 %** | **95.7 %** | 0.823 | **Échec** |
| **meningioma** | 85.00 % | 85.00 % | **85.50 %** | 80.9 % | 0.831 | Conforme |
| **notumor** | **100.00 %** | **100.00 %** | **100.00 %** | 85.3 % | 0.921 | Conforme |
| **pituitary** | 95.50 % | 95.00 % | **96.00 %** | 94.6 % | 0.953 | Conforme |

![Recall par classe vs SLA](../results/recall_vs_sla.png)

**Constat clé :** `notumor` atteint **100.00 %** de recall (400/400) sur toutes les variantes. Sur `glioma`, la précision INT8 est très élevée (**95.7 %**) mais le recall reste à **72.25 %** : sur 400 gliomes, 67 sont classés en `meningioma` et 39 en `notumor` (59 et 43 en FP32). Par ailleurs, `label_smoothing=0.05` réduit la sur-confiance (ex. image test 0 : confiance de 45.1 %).

### Ablation de la calibration INT8

| Images de calibration | 25 | 100 | 300 | 1000 |
|---|---:|---:|---:|---:|
| Accuracy test INT8 (%) | 88.44 | 88.25 | 88.44 | **88.62** |

## 6. Goulots d'étranglement (profileur PyTorch)

| Variante | Opération dominante | Part du temps | Interprétation |
|---|---|---:|---|
| FP32 (GPU) | `implicit_convolve_sgemm` (3 noyaux) | ~80 % | Convolutions standard FP32 |
| FP16 (GPU) | `nchwToNhwcKernel` | **14.9 %** | Conversion de layout NCHW→NHWC |
| FP32 (CPU) | `aten::mkldnn_convolution` | **43.4 %** | Convolutions FP32, suivies de près par `max_pool2d_with_indices` (40.7 %) |
| INT8 (CPU) | `quantized::conv2d_relu` | **88.7 %** | Fusion Conv+BN+ReLU efficace |

Le **prétraitement médian (`3.15 ms`)** représente **46 %** du temps total bout-en-bout sur INT8 CPU (`6.83 ms`) et **76 %** sur FP16 GPU (`4.17 ms`).

![Latence bout-en-bout](../results/latence_bout_en_bout.png)

## 7. Décision finale

| Variante | Δ Accuracy | Recall min (≥ 80 %) | Latence p95 (≤ 20 ms) | Taille (≤ 5 Mo) | Mémoire CPU (≤ 60 Mo) | Conforme |
|---|---|---|---|---|---|---|
| FP32 (GPU) | ✅ | ❌ (73.25 %) | ✅ | ✅ | n/a | **Non** |
| FP16 (GPU) | ✅ | ❌ (73.50 %) | ✅ | ✅ | n/a | **Non** |
| FP32 (CPU) | ✅ | ❌ (73.25 %) | ✅ | ✅ | ✅ (57.95 Mo) | **Non** |
| **INT8 (CPU)** | ✅ | ❌ (**72.25 %**) | ✅ (4.08 ms) | ✅ (0.41 Mo) | ✅ (45.83 Mo) | **Non** |

> **Verdict :** **Aucune variante ne valide intégralement le cahier des charges.** **`INT8 (CPU)`** (format **TorchScript `cnn_int8_cpu.pt`**, `0.446 Mo`, concordance **100.00 %** sur 320 images) est **la meilleure candidate technique** (la plus rapide et la plus légère sur CPU ; `FP32 (CPU)` respecte aussi latence, taille et mémoire, mais avec une marge RAM de 2 Mo seulement), mais elle **n'est pas validée pour le déploiement** tant que le recall de `glioma` reste inférieur à 80 %.

## 8. Déploiement et monitoring (Prometheus + Grafana)

![Architecture de déploiement et monitoring](architecture_monitoring.png)

La stack est exécutable via `docker compose --profile demo up --build` :
- **`edge-api` (FastAPI + TorchScript CPU, port `8000`)** : `/predict`, `/feedback/recall`, `/health`, `/ready`, `/model-info`, `/metrics`.
- **Prometheus (port `9090`)** : scrape toutes les 5 s, 6 règles d'alerte SLA (`alerts.yml`) dont `EdgeClassRecallBelowSLA` (déclenchée immédiatement pour `glioma = 72.25 % < 80 %`).
- **Grafana (port `3000`)** : dashboard pré-provisionné de 21 panels (`p02_edge_monitoring.json`).

## 9. Limites et prochaines étapes

- **Limites :** CPU Kaggle partagé/virtualisé, Xeon non représentatif d'un ARM Edge (Raspberry Pi), écart `val` (93.6–94.1 %) → `test` (88.4 %), export ONNX ignoré sur Kaggle faute du paquet `onnxscript` (`pip install onnxscript`), API `torch.ao.quantization` / TorchScript en migration vers `torchao` / `torch.export`.
- **Prochaines étapes :** passer en résolution `224×224` ou utiliser un modèle léger pré-entraîné (**MobileNetV3 / ResNet18**) avec **Quantization-Aware Training (QAT)** pour dépasser 80 % de recall sur `glioma`, puis benchmarker **ONNX Runtime INT8** sur un matériel Edge réel (Raspberry Pi 5 / Jetson Orin Nano).
