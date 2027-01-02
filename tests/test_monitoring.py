"""Les alertes et le dashboard ne doivent référencer que des métriques réellement exposées."""
import json
import re

import yaml
from conftest import ROOT


def test_alerts_and_dashboard_use_existing_metrics(client):
    exposed = client.get("/metrics").text
    rules = yaml.safe_load((ROOT / "monitoring/prometheus/alerts.yml").read_text(encoding="utf-8"))
    exprs = [r["expr"] for g in rules["groups"] for r in g["rules"]]
    board = json.loads((ROOT / "monitoring/grafana/dashboards/p02_edge_monitoring.json").read_text(encoding="utf-8"))
    exprs += [t["expr"] for p in board["panels"] for t in p.get("targets", [])]
    used = {re.sub(r"_(bucket|sum|count)$", "", m) for e in exprs for m in re.findall(r"\bedge_\w+", e)}
    assert used and not [m for m in used if f"# TYPE {m} " not in exposed]


def test_counters_exist_before_first_request(client):
    text = client.get("/metrics").text
    assert 'edge_inference_errors_total{error_type="invalid_image"}' in text
    assert 'edge_low_confidence_predictions_total{predicted_class="glioma"}' in text
    assert 'edge_inferences_total{mode="simulation",model_variant="INT8 (CPU)",predicted_class="glioma"}' in text
