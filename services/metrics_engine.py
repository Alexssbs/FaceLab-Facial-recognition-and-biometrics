"""Métricas de FaceLab: distancias, IoU, emparejamiento, clasificación y latencia."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

BBox = tuple[float, float, float, float]  # xyxy


def _safe_div(a: float, b: float) -> float | None:
    """División que devuelve None (no NaN) cuando el denominador es 0."""
    return None if b == 0 else a / b


# ---------------------------------------------------------------- distancias
def l2_normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("Vector de norma cero: no se puede normalizar.")
    return v / n


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        raise ValueError("Vector de norma cero: la distancia coseno no está definida.")
    return float(1.0 - np.dot(a, b) / (na * nb))


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))


def euclidean_l2_distance(a: np.ndarray, b: np.ndarray) -> float:
    return euclidean_distance(l2_normalize(a), l2_normalize(b))


def distance_matrix(query: np.ndarray, gallery: np.ndarray, metric: str = "cosine") -> np.ndarray:
    """Distancias vectorizadas de un vector `query` (d,) contra `gallery` (n, d)."""
    q = np.asarray(query, float)
    g = np.asarray(gallery, float)
    if metric == "cosine":
        nq, ng = np.linalg.norm(q), np.linalg.norm(g, axis=1)
        if nq == 0 or np.any(ng == 0):
            raise ValueError("Vector de norma cero en la galería o la consulta.")
        return 1.0 - (g @ q) / (ng * nq)
    if metric == "euclidean":
        return np.linalg.norm(g - q, axis=1)
    if metric == "euclidean_l2":
        return np.linalg.norm(g / np.linalg.norm(g, axis=1, keepdims=True) - q / np.linalg.norm(q), axis=1)
    raise ValueError(f"Métrica desconocida: {metric}")


# ---------------------------------------------------------------- detección
def iou_xyxy(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        return 0.0  # cajas degeneradas
    iw = min(ax2, bx2) - max(ax1, bx1)
    ih = min(ay2, by2) - max(ay1, by1)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def match_detections(preds: Sequence[BBox], scores: Sequence[float] | None,
                     gts: Sequence[BBox], ignore: Sequence[BBox] = (),
                     iou_thr: float = 0.5) -> dict:
    """Emparejamiento uno a uno voraz por confianza decreciente.

    Cada predicción elige el GT válido libre con mayor IoU >= iou_thr. Las predicciones
    sin pareja que solapan (IoU >= iou_thr) con una región ignorada NO cuentan como FP.
    """
    n = len(preds)
    scores = list(scores) if scores is not None else [1.0] * n
    order = sorted(range(n), key=lambda i: -scores[i])
    gt_used = [False] * len(gts)
    matches: list[tuple[int, int, float]] = []   # (pred, gt, iou)
    unmatched: list[int] = []
    for i in order:
        best, best_iou = -1, 0.0
        for j, g in enumerate(gts):
            if gt_used[j]:
                continue
            v = iou_xyxy(preds[i], g)
            if v >= iou_thr and v > best_iou:
                best, best_iou = j, v
        if best >= 0:
            gt_used[best] = True
            matches.append((i, best, best_iou))
        else:
            unmatched.append(i)
    ignored_preds = [i for i in unmatched if any(iou_xyxy(preds[i], r) >= iou_thr for r in ignore)]
    fp_idx = [i for i in unmatched if i not in set(ignored_preds)]
    return {"tp": len(matches), "fp": len(fp_idx), "fn": gt_used.count(False),
            "ignored_predictions": len(ignored_preds), "matches": matches,
            "fp_indices": fp_idx, "fn_indices": [j for j, u in enumerate(gt_used) if not u],
            "mean_iou": float(np.mean([m[2] for m in matches])) if matches else None}


def detection_prf(tp: int, fp: int, fn: int) -> dict:
    p, r = _safe_div(tp, tp + fp), _safe_div(tp, tp + fn)
    f1 = None if p is None or r is None or (p + r) == 0 else 2 * p * r / (p + r)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


# ---------------------------------------------------------- clasificación
def confusion_counts(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    """y=1 es la clase POSITIVA. Devuelve TP, FP, TN, FN."""
    t, p = np.asarray(y_true, int), np.asarray(y_pred, int)
    if t.shape != p.shape:
        raise ValueError("y_true e y_pred deben tener la misma longitud.")
    return {"tp": int(np.sum((t == 1) & (p == 1))), "fp": int(np.sum((t == 0) & (p == 1))),
            "tn": int(np.sum((t == 0) & (p == 0))), "fn": int(np.sum((t == 1) & (p == 0)))}


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Intervalo de confianza de Wilson (95 % por defecto) para una proporción k/n. None si n == 0."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def binary_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    c = confusion_counts(y_true, y_pred)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    prf = detection_prf(tp, fp, fn)
    return {**c, "n": tp + fp + tn + fn,
            "accuracy": _safe_div(tp + tn, tp + fp + tn + fn),
            "precision": prf["precision"], "recall": prf["recall"], "f1": prf["f1"],
            "accuracy_ic95": wilson_interval(tp + tn, tp + fp + tn + fn),
            "far": _safe_div(fp, fp + tn),   # falsas aceptaciones / negativos reales
            "frr": _safe_div(fn, fn + tp)}   # falsos rechazos / positivos reales


def pad_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    """APCER/BPCER/ACER. y=1 es ATAQUE (spoof). Predicción 0 = genuino aceptado.

    APCER = ataques clasificados como genuinos / total de ataques.
    BPCER = genuinos clasificados como ataque / total de genuinos.
    """
    c = confusion_counts(y_true, y_pred)
    apcer = _safe_div(c["fn"], c["fn"] + c["tp"])
    bpcer = _safe_div(c["fp"], c["fp"] + c["tn"])
    acer = None if apcer is None or bpcer is None else (apcer + bpcer) / 2
    return {"apcer": apcer, "bpcer": bpcer, "acer": acer,
            "apcer_ic95": wilson_interval(c["fn"], c["fn"] + c["tp"]),
            "bpcer_ic95": wilson_interval(c["fp"], c["fp"] + c["tn"])}


def best_threshold(pos_dist: Sequence[float], neg_dist: Sequence[float]) -> dict:
    """Umbral (aceptar si distancia <= umbral) que maximiza accuracy sobre los pares dados.

    ADVERTENCIA: calibrar y evaluar con los mismos pares sobreestima el rendimiento.
    """
    pos, neg = np.asarray(pos_dist, float), np.asarray(neg_dist, float)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("Se requieren pares positivos y negativos para calibrar.")
    cand = np.unique(np.concatenate([pos, neg]))
    best_t, best_acc = float(cand[0]), -1.0
    for t in cand:
        acc = (np.sum(pos <= t) + np.sum(neg > t)) / (pos.size + neg.size)
        if acc > best_acc:
            best_t, best_acc = float(t), float(acc)
    return {"threshold": best_t, "accuracy": best_acc}


# ----------------------------------------------------------------- latencia
def latency_stats(values_ms: Sequence[float]) -> dict:
    v = np.asarray(list(values_ms), float)
    if v.size == 0:
        return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None, "p95": None}
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
            "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max()), "p95": float(np.percentile(v, 95))}


def sanitize(obj):
    """Convierte a tipos JSON válidos: NaN/Inf -> None, numpy -> Python."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, np.generic):
        return sanitize(obj.item())
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def average_precision(scored: Sequence[tuple[float, bool]], n_gt: int) -> float | None:
    """AP (clase única) con interpolación de todos los puntos (estilo PASCAL VOC 2010+).

    `scored`: (confianza, es_TP) de las predicciones NO ignoradas. Devuelve None si no hay GT.
    La curva solo cubre las detecciones que el detector emitió (truncada por su umbral de confianza).
    """
    if n_gt == 0:
        return None
    if not scored:
        return 0.0
    s = sorted(scored, key=lambda t: -t[0])
    tp = np.cumsum([1 if t[1] else 0 for t in s])
    fp = np.cumsum([0 if t[1] else 1 for t in s])
    rec, prec = tp / n_gt, tp / (tp + fp)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def mcnemar_exact(only_a_correct: int, only_b_correct: int) -> float | None:
    """Prueba de McNemar exacta (binomial, bilateral) sobre los pares discordantes. None si no hay discordantes."""
    n = only_a_correct + only_b_correct
    if n == 0:
        return None
    k = min(only_a_correct, only_b_correct)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)
