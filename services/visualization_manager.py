"""Figuras académicas con Matplotlib (PNG 300 DPI + SVG, fondo blanco, textos en español)."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_figure(fig, base: Path, svg: bool = True) -> list[Path]:
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    out = [base.with_suffix(".png")]
    fig.savefig(out[0], dpi=300, facecolor="white", bbox_inches="tight")
    if svg:
        out.append(base.with_suffix(".svg"))
        fig.savefig(out[1], facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


def confusion_matrix_fig(c: dict, labels: tuple[str, str], title: str):
    """c con tp, fp, tn, fn; filas = real (negativo, positivo), columnas = predicho."""
    m = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(m, cmap="Blues")
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > m.max() / 2 else "black", fontsize=14)
    ax.set_xticks([0, 1], [labels[0], labels[1]])
    ax.set_yticks([0, 1], [labels[0], labels[1]])
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    ax.set_title(title)
    return fig


def distance_histogram_fig(pos: Sequence[float], neg: Sequence[float], threshold: float | None,
                           title: str, metric: str):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    allv = np.concatenate([np.asarray(pos, float), np.asarray(neg, float)])
    bins = np.linspace(allv.min(), allv.max(), 30) if allv.size and allv.max() > allv.min() else 10
    ax.hist(pos, bins=bins, alpha=.65, color="#2e9d5b", label="Pares positivos (misma identidad)")
    ax.hist(neg, bins=bins, alpha=.65, color="#c0392b", label="Pares negativos (distinta identidad)")
    if threshold is not None:
        ax.axvline(threshold, color="black", ls="--", label=f"Umbral = {threshold:.3f}")
    ax.set_xlabel(f"Distancia ({metric})")
    ax.set_ylabel("Frecuencia (n.º de pares)")
    ax.set_title(title)
    ax.legend()
    return fig


def bar_compare_fig(names: Sequence[str], series: dict[str, Sequence[float]], ylabel: str, title: str):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    w = 0.8 / max(1, len(series))
    x = np.arange(len(names))
    for k, (label, vals) in enumerate(series.items()):
        ax.bar(x + k * w, [np.nan if v is None else v for v in vals], w, label=label)
    ax.set_xticks(x + w * (len(series) - 1) / 2, names)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    return fig


def boxplot_fig(data: dict[str, Sequence[float]], ylabel: str, title: str, xlabel: str = ""):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.boxplot([list(v) for v in data.values()], tick_labels=list(data.keys()), showfliers=True)
    ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.set_title(title)
    return fig


def line_fig(x: Sequence[float], series: dict[str, tuple[Sequence[float], Sequence[float] | None]],
             xlabel: str, ylabel: str, title: str, logy: bool = False):
    """series: etiqueta -> (valores y, desviación estándar o None)."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for label, (y, sd) in series.items():
        y = np.asarray(y, float)
        ax.plot(x, y, marker="o", label=label)
        if sd is not None:
            sd = np.asarray(sd, float)
            ax.fill_between(x, y - sd, y + sd, alpha=.2)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=.3)
    return fig


def scatter_groups_fig(points: np.ndarray, labels: Sequence[str], title: str, xlabel: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    labels = np.asarray(labels)
    for k, lab in enumerate(sorted(set(labels))):
        m = labels == lab
        ax.scatter(points[m, 0], points[m, 1], s=28, label=lab, marker="os^v<>dpPX*"[k % 11])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=6, ncol=2)
    ax.grid(alpha=.3)
    return fig


def draw_panel(img_bgr: np.ndarray, gt: Sequence, preds: Sequence, title: str, color_pred=(0, 0, 255),
               show_conf: bool = True, max_w: int = 640) -> np.ndarray:
    """GT en verde, predicciones en `color_pred`, landmarks en amarillo. Textos solo ASCII (cv2)."""
    import cv2
    img = img_bgr.copy()
    for b in gt:
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), 2)
    for d in preds:
        x1, y1, x2, y2 = [int(v) for v in d.bbox_xyxy]
        cv2.rectangle(img, (x1, y1), (x2, y2), color_pred, 2)
        if show_conf and d.confidence is not None:
            cv2.putText(img, f"{d.confidence:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        color_pred, 1)
        for (lx, ly) in (d.landmarks or {}).values():
            cv2.circle(img, (int(lx), int(ly)), 2, (0, 255, 255), -1)
    h, w = img.shape[:2]
    s = max_w / w if w > max_w else 1.0
    img = cv2.resize(img, (int(w * s), int(h * s)))
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (30, 30, 30), -1)
    cv2.putText(img, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


def save_bgr(img: np.ndarray, path: Path) -> Path:
    import cv2
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise ValueError("No se pudo codificar la imagen.")
    buf.tofile(str(path))
    return path


def mosaic(panels: Sequence[np.ndarray], cols: int = 2) -> np.ndarray:
    import cv2
    h = max(p.shape[0] for p in panels)
    w = max(p.shape[1] for p in panels)
    canvas = np.full((h * ((len(panels) + cols - 1) // cols), w * cols, 3), 255, np.uint8)
    for i, p in enumerate(panels):
        r, c = divmod(i, cols)
        canvas[r * h:r * h + p.shape[0], c * w:c * w + p.shape[1]] = p
    return canvas
