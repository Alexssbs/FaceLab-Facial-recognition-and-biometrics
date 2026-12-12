"""Pruebas con MOCKS (datos de prueba, no resultados académicos)."""
import zlib
from pathlib import Path

import numpy as np
import pytest

from core.antispoofing_engine import AntiSpoofingEngine
from core.embedding_extractor import EmbeddingExtractor
from core.recognition_engine import UNKNOWN, identify
from core.types import NoFaceDetected, RawEmbedding
from core.verification_engine import verify
from services.cache_manager import CacheManager


class MockEmbeddingBackend:
    """Vector = componente de identidad + ruido pequeño. Marca 'sinrostro' / 'falla' por nombre."""
    def __init__(self):
        self.calls = 0

    def compute(self, path, model, detector, align, normalization):
        self.calls += 1
        stem = Path(path).stem
        if "sinrostro" in stem:
            raise NoFaceDetected("mock: sin rostro")
        if "falla" in stem:
            raise RuntimeError("mock: fallo de inferencia")
        ident = stem.rsplit("_", 1)[0]
        rng = np.random.default_rng(zlib.crc32(ident.encode()))
        base = rng.normal(size=128)
        noise = np.random.default_rng(zlib.crc32(stem.encode())).normal(size=128) * 0.05
        return RawEmbedding((base + noise).astype(np.float32), 1, 0.99, {"x": 0, "y": 0, "w": 5, "h": 5},
                            {"total_ms": 1.0})


@pytest.fixture
def extractor(tmp_path):
    return EmbeddingExtractor(CacheManager(tmp_path / "cache"), MockEmbeddingBackend(), weights_version="mock")


def _img(tmp_path, name):
    from PIL import Image
    p = tmp_path / f"{name}.png"
    Image.new("RGB", (8, 8), (name.__hash__() % 255, 1, 1)).save(p)
    return p


def test_cache_and_forced_inference(extractor, tmp_path):
    p = _img(tmp_path, "Ana_0001")
    r1 = extractor.embed(p, "Facenet")
    r2 = extractor.embed(p, "Facenet")
    assert not r1.from_cache and r2.from_cache and extractor.backend.calls == 1
    r3 = extractor.embed(p, "Facenet", use_cache=False)          # inferencia real forzada
    assert not r3.from_cache and extractor.backend.calls == 2


def test_status_no_face_and_error(extractor, tmp_path):
    assert extractor.embed(_img(tmp_path, "Ana_sinrostro"), "Facenet").status == "no_face"
    r = extractor.embed(_img(tmp_path, "Ana_falla"), "Facenet")
    assert r.status == "error" and "fallo de inferencia" in r.error and r.vec is None


def test_unknown_model_rejected(extractor, tmp_path):
    with pytest.raises(ValueError):
        extractor.embed(_img(tmp_path, "Ana_0001"), "ModeloInexistente")


def test_verify_and_identify(extractor, tmp_path):
    e = lambda n: extractor.embed(_img(tmp_path, n), "Facenet").vec
    assert verify(e("Ana_0001"), e("Ana_0002"), "Facenet").verified
    assert not verify(e("Ana_0001"), e("Beto_0001"), "Facenet").verified
    gallery = np.stack([e("Ana_0002"), e("Beto_0001"), e("Carla_0001")])
    res = identify(e("Ana_0001"), gallery, ["Ana", "Beto", "Carla"], "Facenet", top_k=2)
    assert res["decision"] == "Ana" and len(res["top_k"]) == 2 and res["n_identities"] == 3
    assert res["search_ms"] >= res["compare_ms"] >= 0
    res2 = identify(e("Ana_0001"), gallery, ["Ana", "Beto", "Carla"], "Facenet", threshold=1e-9)
    assert res2["decision"] == UNKNOWN


def test_identify_best_per_identity():
    g = np.array([[1.0, 0], [0.9, 0.1], [0, 1.0]])
    res = identify(np.array([1.0, 0]), g, ["A", "A", "B"], "Facenet", top_k=5)
    assert [t["identity"] for t in res["top_k"]] == ["A", "B"]      # una entrada por identidad


def test_antispoof_no_face_is_not_spoof():
    class B:
        def analyze(self, path, protocol, detector):
            raise NoFaceDetected("sin rostro")
    r = AntiSpoofingEngine(B()).analyze("x.png")
    assert r.status == "no_face" and r.is_real is None
    class C:
        def analyze(self, path, protocol, detector):
            return True, None, 1
    r = AntiSpoofingEngine(C()).analyze("x.png", protocol="directo")
    assert r.status == "ok" and r.is_real is True and r.score is None   # score solo si el backend lo da
    with pytest.raises(ValueError):
        AntiSpoofingEngine(C()).analyze("x.png", protocol="otro")
