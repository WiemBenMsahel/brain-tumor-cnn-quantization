# Checklist des livrables – P02

## Livrables du sujet P02

| Livrable demandé | Où le trouver | État |
|---|---|---|
| Notebook exécuté | `notebooks/P02_Quantification_CNN_Edge.ipynb` | ✅ Fait (sorties conservées) |
| Tableau de compromis | `results/benchmark_results.csv` + `README.md` §4 | ✅ Rempli (chiffres réels) |
| Courbe accuracy vs taille / latence | `results/courbes_compromis.png` | ✅ Généré |
| Choix final argumenté | Notebook §12–13 + `README.md` §4 + `docs/rapport.md` | ✅ Complété |

## Livrables communs & monitoring MLOps

| Livrable | Où le trouver | État |
|---|---|---|
| Code / notebook reproductible | Notebook + `requirements.txt` + `results/environment.json` | ✅ Prêt |
| Rapport complet | `docs/rapport.md` + `docs/rapport.html` (imprimable en PDF) | ✅ Prêt |
| Schémas d'architecture | `docs/architecture_pipeline.png`, `docs/architecture_deploiement.png`, `docs/architecture_monitoring.png` | ✅ Prêts |
| Tableaux & figures d'analyse | `results/` (14 fichiers CSV/PNG/JSON/MD) | ✅ Rempli |
| API d'inférence Edge (FastAPI) | `app/main.py`, `Dockerfile`, `docker-compose.yml` | ✅ Prêt |
| Monitoring **Prometheus + Grafana** | `monitoring/prometheus/`, `monitoring/grafana/`, `scripts/simulate_traffic.py` | ✅ Prêt |

## Actions restantes avant rendu final

- [x] Renseigner les **noms du binôme** dans `README.md`, `LICENSE`, `docs/rapport.md` et `docs/rapport.html`
- [x] Générer `docs/rapport.pdf`
- [ ] Copier `cnn_int8_cpu.pt` dans `models/` (non versionné : à refaire après chaque clone) pour activer l'inférence réelle TorchScript dans Docker
