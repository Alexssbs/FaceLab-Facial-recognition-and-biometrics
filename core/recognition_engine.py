"""Reconocimiento 1:N (identificación de conjunto abierto) sobre embeddings precalculados."""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from core.similarity_engine import default_threshold
from services.metrics_engine import distance_matrix

UNKNOWN = "desconocido"


def identify(query: np.ndarray, gallery: np.ndarray, labels: Sequence[str], model: str,
             metric: str = "cosine", threshold: float | None = None, top_k: int = 5) -> dict:
    """Devuelve top-K de IDENTIDADES (mejor distancia por identidad) y la decisión.

    Si la mejor distancia supera el umbral, la decisión es 'desconocido'.
    Los tiempos se miden en torno a la comparación y la ordenación (sin E/S).
    """
    if len(gallery) == 0 or len(gallery) != len(labels):
        raise ValueError("Galería vacía o con etiquetas inconsistentes.")
    thr = default_threshold(model, metric) if threshold is None else threshold
    t0 = time.perf_counter_ns()
    d = distance_matrix(query, gallery, metric)                  # comparación vectorizada
    t1 = time.perf_counter_ns()
    order = np.argsort(d, kind="stable")                         # búsqueda/ordenación
    best: dict[str, float] = {}
    for i in order:
        best.setdefault(labels[i], float(d[i]))
    ranked = sorted(best.items(), key=lambda kv: kv[1])[:top_k]
    t2 = time.perf_counter_ns()
    top = [{"rank": r + 1, "identity": k, "distance": v, "accepted": v <= thr}
           for r, (k, v) in enumerate(ranked)]
    return {"decision": top[0]["identity"] if top[0]["accepted"] else UNKNOWN, "top_k": top,
            "threshold": thr, "n_embeddings": len(gallery), "n_identities": len(set(labels)),
            "compare_ms": (t1 - t0) / 1e6, "rank_ms": (t2 - t1) / 1e6, "search_ms": (t2 - t0) / 1e6}
