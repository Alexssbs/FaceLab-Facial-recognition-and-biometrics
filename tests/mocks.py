"""Dobles de prueba. Los resultados que producen son DATOS DE PRUEBA, no resultados académicos."""
import zlib
from pathlib import Path

import numpy as np

from core.types import BackendUnavailable, Detection, NoFaceDetected, RawEmbedding

TIMINGS = {"lectura_ms": 1.0, "deteccion_alineacion_ms": 2.0, "embedding_ms": 3.0, "total_ms": 6.0}


class MockEmbeddingBackend:
    def __init__(self, fail_stems=()):
        self.calls, self.fail_stems = 0, set(fail_stems)

    def compute(self, path, model, detector, align, normalization):
        self.calls += 1
        stem = Path(path).stem
        if stem in self.fail_stems or "sinrostro" in stem:
            raise NoFaceDetected("mock: sin rostro")
        ident = stem.rsplit("_", 1)[0]
        base = np.random.default_rng(zlib.crc32(ident.encode())).normal(size=128)
        noise = np.random.default_rng(zlib.crc32(stem.encode())).normal(size=128) * 0.05
        return RawEmbedding((base + noise).astype(np.float32), 2 if "multi" in stem else 1, 0.99,
                            {"x": 0, "y": 0, "w": 5, "h": 5}, dict(TIMINGS))


class MockSpoofBackend:
    def analyze(self, path, protocol, detector):
        stem = Path(path).stem
        if "sinrostro" in stem:
            raise NoFaceDetected("mock: sin rostro")
        is_real = not (stem.startswith("spoof") or (stem.startswith("fake") and stem != "fake_003")
                       or "spoof" in stem)
        return is_real, (0.9 if is_real else 0.2), 1


def detector_factory(name):
    if name == "mediapipe":
        raise BackendUnavailable("mock: mediapipe no disponible")

    class D:
        config = {"mock": True}

        def __init__(self):
            self.name = name

        def detect(self, img):
            if name == "retinaface":
                raise RuntimeError("mock: fallo de inferencia")
            return [Detection((10, 10, 50, 50), 0.9, {"left_eye": (20.0, 20.0)}, name),
                    Detection((150, 100, 190, 140), 0.3, None, name)]
    return D()
