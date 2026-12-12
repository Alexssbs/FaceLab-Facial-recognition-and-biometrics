"""Extracción de embeddings: lectura -> detección+alineación -> embedding, con caché opcional."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Protocol

import numpy as np

import core.model_manager as mm
from core.face_detector import read_image_bgr
from core.types import EmbeddingResult, NoFaceDetected, RawEmbedding
from services.cache_manager import CacheManager


class EmbeddingBackend(Protocol):
    def compute(self, path: Path, model: str, detector: str, align: bool,
                normalization: str) -> RawEmbedding: ...


class DeepFaceBackend:
    """Backend real. Políticas: varios rostros => se usa el de mayor área (se registra n_faces);
    sin rostro => NoFaceDetected (nunca se usa la imagen completa como rostro)."""

    def compute(self, path: Path, model: str, detector: str, align: bool,
                normalization: str) -> RawEmbedding:
        import cv2
        from deepface import DeepFace
        t0 = time.perf_counter_ns()
        img = read_image_bgr(path)
        t1 = time.perf_counter_ns()
        try:
            faces = DeepFace.extract_faces(img, detector_backend=detector, align=align,
                                           enforce_detection=True)
        except ValueError as exc:
            if "could not be detected" in str(exc):
                raise NoFaceDetected(f"No se detectó ningún rostro con {detector}.") from exc
            raise
        t2 = time.perf_counter_ns()
        best = max(faces, key=lambda f: f["facial_area"]["w"] * f["facial_area"]["h"])
        # float32 en 0-255 y BGR: reproduce exactamente el flujo combinado de DeepFace (dif. ~1e-6)
        face_bgr = cv2.cvtColor((best["face"] * 255).astype(np.float32), cv2.COLOR_RGB2BGR)
        rep = DeepFace.represent(face_bgr, model_name=model, detector_backend="skip",
                                 normalization=normalization)
        t3 = time.perf_counter_ns()
        fa = best["facial_area"]
        return RawEmbedding(
            np.asarray(rep[0]["embedding"], dtype=np.float32), len(faces),
            float(best.get("confidence", 0.0)),
            {k: int(fa[k]) for k in ("x", "y", "w", "h")},
            {"lectura_ms": (t1 - t0) / 1e6, "deteccion_alineacion_ms": (t2 - t1) / 1e6,
             "embedding_ms": (t3 - t2) / 1e6, "total_ms": (t3 - t0) / 1e6},
            np.clip(best["face"] * 255, 0, 255).astype(np.uint8))


class EmbeddingExtractor:
    def __init__(self, cache: CacheManager | None = None, backend: EmbeddingBackend | None = None,
                 model_manager: mm.ModelManager | None = None, weights_version: str | None = None):
        self.cache = cache
        self.backend = backend or DeepFaceBackend()
        self.models = model_manager or mm.ModelManager()
        self.weights_version = weights_version or mm.weights_version()

    def embed(self, path: Path | str, model: str, detector: str = "mtcnn", align: bool = True,
              normalization: str = "base", use_cache: bool = True) -> EmbeddingResult:
        """use_cache=False fuerza inferencia real (necesario al medir tiempos)."""
        path = Path(path)
        self.models.check(model)
        key = None
        if use_cache and self.cache is not None and self.cache.enabled:
            key = CacheManager.make_key(path, model, self.weights_version, detector, align, normalization)
            v = self.cache.get(key)
            if v is not None:
                return EmbeddingResult("ok", v, from_cache=True)
        try:
            raw = self.backend.compute(path, model, detector, align, normalization)
        except NoFaceDetected as exc:
            return EmbeddingResult("no_face", error=str(exc))
        except Exception as exc:  # noqa: BLE001 - se registra como fallo de inferencia
            return EmbeddingResult("error", error=f"{type(exc).__name__}: {exc}")
        if key is not None:
            self.cache.put(key, raw.vec)
        return EmbeddingResult("ok", raw.vec, False, raw.n_faces, raw.face_confidence,
                               raw.facial_area, raw.timings_ms,
                               extra={"face_preview": raw.face_preview})
