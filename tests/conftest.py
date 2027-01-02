import importlib
import io
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["ALLOW_DEMO_MODE"] = "true"
os.environ["MODEL_PATH"] = str(ROOT / "tests" / "modele_absent.pt")

from fastapi.testclient import TestClient  # noqa: E402

main = importlib.import_module("app.main")


def png(arr) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "runner", main.ModelRunner())
    with TestClient(main.app) as c:
        yield c
