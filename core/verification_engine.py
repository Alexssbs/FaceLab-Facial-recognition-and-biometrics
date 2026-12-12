"""Verificación 1:1."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.similarity_engine import default_threshold, distance


@dataclass
class VerificationResult:
    distance: float
    threshold: float
    verified: bool        # distancia <= umbral


def verify(a: np.ndarray, b: np.ndarray, model: str, metric: str = "cosine",
           threshold: float | None = None) -> VerificationResult:
    thr = default_threshold(model, metric) if threshold is None else threshold
    d = distance(a, b, metric)
    return VerificationResult(d, thr, d <= thr)
