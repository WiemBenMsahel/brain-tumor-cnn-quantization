"""Vérifie le chemin d'inférence réel avec un petit CNN INT8 TorchScript à poids aléatoires."""
import copy

import numpy as np
import pytest
from conftest import main, png
from fastapi.testclient import TestClient

torch = pytest.importorskip("torch")


def block(cin, cout):
    return torch.nn.Sequential(
        torch.nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        torch.nn.BatchNorm2d(cout), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
    )


@pytest.fixture(scope="module")
def int8_path(tmp_path_factory):
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    engines = torch.backends.quantized.supported_engines
    engine = next(e for e in ("fbgemm", "x86", "qnnpack", "onednn") if e in engines)
    torch.backends.quantized.engine = engine
    net = torch.nn.Sequential(
        block(1, 32), block(32, 64), block(64, 128), block(128, 256),
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(256, 4),
    ).eval()
    x = torch.randn(1, 1, 128, 128)
    prepared = prepare_fx(copy.deepcopy(net), get_default_qconfig_mapping(engine), (x,))
    prepared(x)
    path = tmp_path_factory.mktemp("m") / "cnn_int8_cpu.pt"
    with torch.no_grad():
        torch.jit.trace(convert_fx(prepared), x).save(str(path))
    return path


def test_real_int8_inference(int8_path, monkeypatch):
    monkeypatch.setattr(main, "MODEL_PATH", int8_path)
    monkeypatch.setattr(main, "runner", main.ModelRunner())
    with TestClient(main.app) as client:
        image = png(np.random.default_rng(0).integers(0, 255, (256, 256)))
        r1, r2 = (client.post("/predict", files={"file": ("x.png", image)}).json() for _ in range(2))
    assert r1["mode"] == "real"
    assert r1["probabilities"] == r2["probabilities"]
