### 1. Principal goulot d'étranglement
- FP32 (GPU) : `void implicit_convolve_sgemm<float, float, int, 128, 6, 7, 3, 3, 5, 1, false, false, true>(int, int, int, float const*, int, float*, float const*, kernel_conv_params, unsigned long long, int, float, float, int, float const*, float const*, bool, bool, int, int)` représente 54 % du temps de calcul.
- FP16 (GPU) : `void cudnn::engines_precompiled::nchwToNhwcKernel<__half, __half, float, false, true, (cudnnKernelDataType_t)0>(cudnn::engines_precompiled::nchw2nhwc_params_t<float>, __half const*, __half*)` représente 15 % du temps de calcul.
- FP32 (CPU) : `aten::max_pool2d_with_indices` représente 52 % du temps de calcul.
- INT8 (CPU) : `quantized::conv2d_relu` représente 95 % du temps de calcul.
- Prétraitement : 3.08 ms par image, à comparer à 6.75 ms pour le modèle retenu.

### 2. Compromis retenu
Aucune variante ne respecte tout le cahier des charges. INT8 (CPU) est la meilleure candidate (la plus rapide sur CPU), mais elle échoue sur : Recall min. Le modèle n'est pas validé pour le déploiement.

INT8 (CPU) : accuracy 88.44 %, recall min 72.2 %, p50 6.75 ms, 162 img/s, 0.41 Mo, mémoire 45.7 Mo.

### 3. Comparaison avec les alternatives
- INT8 (CPU) vs FP32 (CPU) : taille ÷ 3.84, gain de latence 1.84x, gain de débit 3.35x, gain mémoire 1.93x, Δ accuracy +0.00 pt (23 prédictions différentes sur 1600).
- FP16 (GPU) vs FP32 (GPU) : taille ÷ 1.99, gain de latence 0.98x, gain de débit 1.65x, gain mémoire 2.04x, Δ accuracy -0.06 pt (3 prédictions différentes sur 1600).

FP16 et INT8 sont mesurés sur des appareils différents : leurs latences ne se comparent pas directement.
La classe la moins bien reconnue par la variante retenue est **glioma** (72.2 %).

### 4. Métriques à surveiller après déploiement
Latence p50/p95, débit, RAM, répartition des classes prédites, distribution des confiances, dérive des intensités d'image,
et recall par classe (surtout **glioma**) sur un échantillon relu par un expert.

### 5. Prochaine amélioration
Améliorer le recall de **glioma** (résolution 224 x 224 ou modèle pré-entraîné), puis re-mesurer la latence.
Ensuite : export ONNX Runtime et test sur une vraie cible Edge (Raspberry Pi, Jetson).
