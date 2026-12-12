"""Métricas y umbrales a priori por modelo y métrica."""
from __future__ import annotations

import numpy as np

from services.metrics_engine import (cosine_distance, euclidean_distance, euclidean_l2_distance)

METRICS = ("cosine", "euclidean", "euclidean_l2")
# Umbrales de DeepFace 0.0.105 (leídos con verification.find_threshold; ver docs/COMPATIBILIDAD.md).
# Fueron calibrados por sus autores con otro conjunto (LFW completo): son a priori, no ajustados aquí.
DEFAULT_THRESHOLDS = {
    "DeepFace": {"cosine": 0.23, "euclidean": 64.0, "euclidean_l2": 0.64},
    "Facenet": {"cosine": 0.40, "euclidean": 10.0, "euclidean_l2": 0.80},
    "Facenet512": {"cosine": 0.30, "euclidean": 23.56, "euclidean_l2": 1.04},
}


def distance(a: np.ndarray, b: np.ndarray, metric: str = "cosine") -> float:
    if metric == "cosine":
        return cosine_distance(a, b)
    if metric == "euclidean":
        return euclidean_distance(a, b)
    if metric == "euclidean_l2":
        return euclidean_l2_distance(a, b)
    raise ValueError(f"Métrica desconocida: {metric}")


def default_threshold(model: str, metric: str) -> float:
    try:
        return DEFAULT_THRESHOLDS[model][metric]
    except KeyError as exc:
        raise ValueError(f"No hay umbral a priori para {model}/{metric}.") from exc
