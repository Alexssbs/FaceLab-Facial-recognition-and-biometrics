"""Tipos y excepciones compartidos por el núcleo de FaceLab."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


class FaceLabError(Exception):
    """Error base controlado (el mensaje debe ser comprensible para el usuario)."""


class NoFaceDetected(FaceLabError):
    """El detector no encontró ningún rostro (NO es un fallo de inferencia)."""


class BackendUnavailable(FaceLabError):
    """Falta una dependencia o recurso de un backend."""


@dataclass
class Detection:
    """Detección en formato común. Los campos no disponibles son None (no se inventan)."""
    bbox_xyxy: tuple[float, float, float, float]
    confidence: Optional[float]
    landmarks: Optional[dict[str, tuple[float, float]]]
    detector_name: str


@dataclass
class RawEmbedding:
    vec: np.ndarray
    n_faces: int
    face_confidence: Optional[float]
    facial_area: Optional[dict[str, int]]
    timings_ms: dict[str, float]
    face_preview: Optional[np.ndarray] = None   # rostro alineado, uint8 RGB (solo para visualizar)


@dataclass
class EmbeddingResult:
    """Resultado de procesar una imagen. status: ok | no_face | error."""
    status: str
    vec: Optional[np.ndarray] = None
    from_cache: bool = False
    n_faces: int = 0
    face_confidence: Optional[float] = None
    facial_area: Optional[dict[str, int]] = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    error: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)
