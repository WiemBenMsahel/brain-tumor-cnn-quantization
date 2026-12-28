# Dossier `results/`

Contient les **résultats réels** extraits du notebook exécuté `notebooks/P02_Quantification_CNN_Edge.ipynb`, ainsi que les figures d'analyse complémentaires.

| Fichier | Contenu |
|---|---|
| `benchmark_results.csv` | Tableau de compromis complet (accuracy, Macro-F1, recall min, taille, mémoire bs64/bs1, latence p50/p95, bout-en-bout, débit, gains relatifs) |
| `model_metrics.json` | Export JSON structuré des métriques (référence Prometheus / Grafana) |
| `courbes_compromis.png` | Courbes accuracy vs taille, accuracy vs latence, latence par variante (± écart-type) |
| `exemples_images.png` | Aperçu d'images IRM par classe |
| `ablation_calibration.csv` | Effet de la taille du jeu de calibration (25 / 100 / 300 / 1000) sur l'accuracy INT8 |
| `recall_par_classe.csv`, `matrices_confusion.png` | Recall et matrices de confusion par variante |
| `recall_vs_sla.png` | Comparaison du recall par classe face au SLA minimal de 80 % |
| `latence_bout_en_bout.png` | Décomposition prétraitement (3.08 ms) + inférence p50 face au SLA de 20 ms |
| `historique_entrainement.csv`, `courbes_entrainement.png` | Suivi de l'entraînement sur 30 epochs |
| `profil_goulot.csv` | Temps par opération (profileur PyTorch) |
| `conclusion.md`, `tableau_readme.md` | Conclusion chiffrée et tableau Markdown |
| `environment.json` | Fiche machine Kaggle (CPU, GPU, versions, batch size, graine) |
