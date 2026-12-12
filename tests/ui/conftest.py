import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import shutil
import time

import pytest
from PySide6.QtWidgets import QMessageBox

from core.antispoofing_engine import AntiSpoofingEngine
from core.embedding_extractor import EmbeddingExtractor
from services.cache_manager import CacheManager
from tests.mocks import MockEmbeddingBackend, MockSpoofBackend, detector_factory
from ui.services import AppServices


class SlowBackend(MockEmbeddingBackend):
    def compute(self, *a, **k):
        time.sleep(0.15)
        return super().compute(*a, **k)


def build_services(tmp_path, lfw_root, wider_root, spoof_root, deepfake_root, slow=False, with_data=True):
    root = tmp_path / "proj"
    ds = root / "datasets"
    ds.mkdir(parents=True)
    if with_data:
        for src, name in ((lfw_root, "lfw"), (wider_root, "wider_face"), (spoof_root, "celeba_spoof"), (deepfake_root, "deepfake")):
            shutil.copytree(src, ds / name)
    backend = SlowBackend() if slow else MockEmbeddingBackend()
    return AppServices(root=root, extractor=EmbeddingExtractor(CacheManager(root / "cache"), backend, weights_version="mock"),
                       spoof=AntiSpoofingEngine(MockSpoofBackend()), detector_factory=detector_factory, is_mock=True,
                       settings_file=root / "config" / "settings.json")


@pytest.fixture(autouse=True)
def no_modal_dialogs(monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2:]) or QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.Ok)
    return shown


@pytest.fixture
def services(tmp_path, lfw_root, wider_root, spoof_root, deepfake_root):
    return build_services(tmp_path, lfw_root, wider_root, spoof_root, deepfake_root)
