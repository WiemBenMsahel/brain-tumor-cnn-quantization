import json
import threading
import time

import numpy as np
import pytest
from conftest import ROOT, main, png


def post(client, data):
    return client.post("/predict", files={"file": ("x.png", data, "image/png")})


def test_predict_simulation(client):
    body = post(client, png(np.full((200, 150), 60))).json()
    assert body["mode"] == "simulation"
    assert sum(body["probabilities"].values()) == pytest.approx(1, abs=1e-3)


def test_drift_image_is_flagged(client):
    assert post(client, png(np.full((128, 128), 165))).json()["needs_expert_review"]


@pytest.mark.parametrize("data,status", [(b"", 400), (b"pas une image", 400)])
def test_bad_files(client, data, status):
    assert post(client, data).status_code == status


def test_upload_limit(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 10)
    assert post(client, b"x" * 11).status_code == 413


def test_huge_dimensions_rejected(client, monkeypatch):
    monkeypatch.setattr("app.preprocess.MAX_PIXELS", 100)
    assert post(client, png(np.zeros((11, 11)))).status_code == 400


def test_inference_error_is_not_leaked(client, monkeypatch):
    def boom(*_):
        raise RuntimeError("secret interne")

    monkeypatch.setattr(main.runner, "predict_proba", boom)
    r = post(client, png(np.zeros((128, 128))))
    assert r.status_code == 500 and "secret" not in r.text


def test_health_responds_during_inference(client, monkeypatch):
    started, release = threading.Event(), threading.Event()

    def slow(*_):
        started.set()
        release.wait(10)
        return np.array([1.0, 0, 0, 0])

    monkeypatch.setattr(main.runner, "predict_proba", slow)
    t = threading.Thread(target=post, args=(client, png(np.zeros((128, 128)))))
    t.start()
    try:
        assert started.wait(5)
        t0 = time.perf_counter()
        assert client.get("/health").status_code == 200
        assert time.perf_counter() - t0 < 5
    finally:
        release.set()
        t.join()


def test_reference_metrics_come_from_results(client):
    ref = json.loads((ROOT / "results" / "model_metrics.json").read_text(encoding="utf-8"))
    glioma = ref["recall_per_class"]["INT8 (CPU)"]["glioma"]
    assert f'edge_expert_review_recall_percent{{class_name="glioma"}} {glioma}' in client.get("/metrics").text


def test_feedback_recall(client):
    ok = client.post("/feedback/recall", json={"class_name": "glioma", "recall_percent": 79})
    assert ok.json()["below_sla"]
    assert client.post("/feedback/recall", json={"class_name": "?", "recall_percent": 79}).status_code == 400
    assert client.post("/feedback/recall", json={"class_name": "glioma", "recall_percent": 101}).status_code == 422


def test_missing_model_refused_without_demo(monkeypatch):
    monkeypatch.setattr(main, "ALLOW_DEMO_MODE", False)
    with pytest.raises(RuntimeError, match="Modèle introuvable"):
        main.ModelRunner().load()
