"""Anti-spoofing (MiniFASNet de DeepFace). Una imagen no procesable NUNCA se clasifica como spoof."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

import core.model_manager  # noqa: F401
from core.face_detector import read_image_bgr
from core.types import NoFaceDetected

PROTOCOLS = {"redeteccion": "Redetección facial + anti-spoofing",
             "directo": "Rostro recortado directo (sin detector; área = imagen completa)"}


@dataclass
class SpoofResult:
    status: str                       # ok | no_face | error
    is_real: Optional[bool] = None
    score: Optional[float] = None     # solo si el backend lo entrega
    n_faces: int = 0
    ms: float = 0.0
    error: Optional[str] = None


class SpoofBackend(Protocol):
    def analyze(self, path: Path, protocol: str, detector: str) -> tuple[bool, Optional[float], int]: ...


class DeepFaceSpoofBackend:
    def analyze(self, path: Path, protocol: str, detector: str):
        from deepface import DeepFace
        img = read_image_bgr(path)
        det = "skip" if protocol == "directo" else detector
        try:
            faces = DeepFace.extract_faces(img, detector_backend=det, anti_spoofing=True,
                                           enforce_detection=True)
        except ValueError as exc:
            if "could not be detected" in str(exc):
                raise NoFaceDetected("No se detectó ningún rostro.") from exc
            raise
        best = max(faces, key=lambda f: f["facial_area"]["w"] * f["facial_area"]["h"])
        score = best.get("antispoof_score")
        return bool(best["is_real"]), (None if score is None else float(score)), len(faces)


class AntiSpoofingEngine:
    def __init__(self, backend: SpoofBackend | None = None):
        self.backend = backend or DeepFaceSpoofBackend()

    def analyze(self, path: Path | str, protocol: str = "redeteccion", detector: str = "yolov8n") -> SpoofResult:
        if protocol not in PROTOCOLS:
            raise ValueError(f"Protocolo desconocido: {protocol}")
        t = time.perf_counter()
        try:
            real, score, n = self.backend.analyze(Path(path), protocol, detector)
        except NoFaceDetected as exc:
            return SpoofResult("no_face", error=str(exc), ms=(time.perf_counter() - t) * 1000)
        except Exception as exc:  # noqa: BLE001
            return SpoofResult("error", error=f"{type(exc).__name__}: {exc}", ms=(time.perf_counter() - t) * 1000)
        return SpoofResult("ok", real, score, n, (time.perf_counter() - t) * 1000)
