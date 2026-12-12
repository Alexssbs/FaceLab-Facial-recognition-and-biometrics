"""Diagramas explicativos (Matplotlib). Reflejan las variantes realmente utilizadas por FaceLab."""
from __future__ import annotations

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

C = {"blue": "#cfe0ff", "cyan": "#c9f4fb", "green": "#d2f5df", "red": "#fbd5d5", "gray": "#e8ecf4", "amber": "#fdecc8"}


def box(ax, x, y, w, h, text, color="blue", fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=C[color],
                                ec="#334", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#111", wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, lw=1.2, color="#334"))


def draw_siamese(fig, model: str, metric: str) -> None:
    ax = fig.clear() or fig.add_subplot(111)
    ax.set_xlim(0, 12), ax.set_ylim(0, 5), ax.axis("off")
    box(ax, 0.1, 3.4, 1.9, 1.0, "Imagen A\n(referencia)", "gray")
    box(ax, 0.1, 0.6, 1.9, 1.0, "Imagen B\n(prueba)", "gray")
    box(ax, 2.6, 3.4, 1.9, 1.0, "Detección +\nalineación", "cyan")
    box(ax, 2.6, 0.6, 1.9, 1.0, "Detección +\nalineación", "cyan")
    box(ax, 5.1, 1.7, 2.2, 1.6, f"Modelo {model}\n(MISMOS pesos\npara A y B)", "blue", 9)
    box(ax, 7.9, 3.4, 1.6, 1.0, "Embedding A", "green")
    box(ax, 7.9, 0.6, 1.6, 1.0, "Embedding B", "green")
    box(ax, 10.0, 1.7, 1.9, 1.6, f"Distancia\n({metric})\n≤ umbral ?", "amber", 9)
    for a, b in ((2.0, 2.6),):
        arrow(ax, a, 3.9, b, 3.9), arrow(ax, a, 1.1, b, 1.1)
    arrow(ax, 4.5, 3.9, 5.1, 2.9), arrow(ax, 4.5, 1.1, 5.1, 2.1)
    arrow(ax, 7.3, 2.9, 7.9, 3.9), arrow(ax, 7.3, 2.1, 7.9, 1.1)
    arrow(ax, 9.5, 3.9, 10.0, 2.9), arrow(ax, 9.5, 1.1, 10.0, 2.1)
    ax.set_title("Verificación con una red siamesa: un único extractor compartido por ambas entradas", fontsize=9)


def draw_pipeline(fig) -> None:
    ax = fig.clear() or fig.add_subplot(111)
    ax.set_xlim(0, 12), ax.set_ylim(0, 5), ax.axis("off")
    shared = ["Carga de\nimagen", "Detección\nfacial", "Alineación y\npreproceso", "Extracción de\nembedding"]
    for i, t in enumerate(shared):
        box(ax, 0.1 + i * 2.25, 3.2, 2.0, 1.2, t, "cyan")
        if i:
            arrow(ax, 0.1 + i * 2.25 - 0.25, 3.8, 0.1 + i * 2.25, 3.8)
    ax.text(4.6, 4.7, "PASOS COMPARTIDOS (idénticos en 1:1 y 1:N)", ha="center", fontsize=9, color="#0b6e8a")
    box(ax, 0.6, 0.4, 4.2, 1.4, "1:1  Comparar con UNA referencia\n(1 distancia → umbral → sí/no)", "green")
    box(ax, 5.6, 0.4, 5.8, 1.4, "1:N  Comparar con N embeddings, ordenar,\nseleccionar Top-K (→ identidad o «desconocido»)", "amber")
    arrow(ax, 8.9, 3.2, 2.7, 1.8), arrow(ax, 8.9, 3.2, 8.5, 1.8)
    ax.text(6, 2.45, "PASOS DIFERENTES", ha="center", fontsize=9, color="#a15c00")
    ax.set_title("Flujo de verificación (1:1) frente a reconocimiento (1:N)", fontsize=9)


def draw_triplet_loss(fig, margin: float, d_ap2: float | None, d_an2: float | None) -> None:
    import numpy as np
    ax = fig.clear() or fig.add_subplot(111)
    x = np.linspace(-1.5, 1.5, 200)           # x = d(a,n)² − d(a,p)²
    ax.plot(x, np.maximum(0, margin - x), lw=2, color="#1d4ed8", label=f"pérdida = max(0, α − x), α = {margin:.2f}")
    ax.axvline(0, color="#999", lw=.8), ax.axvline(margin, color="#c0392b", ls="--", lw=1, label="x = α (pérdida 0)")
    if d_ap2 is not None and d_an2 is not None:
        xv = d_an2 - d_ap2
        ax.scatter([xv], [max(0, margin - xv)], s=60, color="#2e9d5b", zorder=5, label=f"esta tripleta: x = {xv:.3f}")
    ax.set_xlabel("x = d(a,n)² − d(a,p)²  (embeddings L2-normalizados)")
    ax.set_ylabel("Pérdida de tripleta")
    ax.set_title("Triplet Loss (ilustrativa; no se ejecuta el entrenamiento original)", fontsize=9)
    ax.legend(fontsize=7), ax.grid(alpha=.3)


def draw_detector_architectures(fig) -> None:
    ax = fig.clear() or fig.add_subplot(111)
    ax.set_xlim(0, 12), ax.set_ylim(0, 8.4), ax.axis("off")
    rows = [("MTCNN (cascada, 3 etapas)", [("P-Net\ncandidatos", "cyan"), ("R-Net\nrefina", "cyan"), ("O-Net\ncaja + 5 puntos", "cyan")], 7.0),
            ("YOLOv8n-face (una etapa)", [("Imagen\n640×640", "gray"), ("Backbone\n+ cuello", "blue"), ("Cabeza: cajas,\nconfianza, puntos", "green")], 5.0),
            ("RetinaFace (una etapa)", [("Imagen", "gray"), ("Backbone + FPN", "blue"), ("Cabeza: caja, puntos,\n(según implementación)", "green")], 3.0),
            ("MediaPipe BlazeFace short-range (una etapa, ligero)", [("Imagen\n128×128", "gray"), ("BlazeFace\n(anclas)", "blue"), ("Cajas + 6\npuntos clave", "green")], 1.0)]
    for title, parts, y in rows:
        ax.text(0.1, y + 1.25, title, fontsize=9, fontweight="bold")
        for i, (t, c) in enumerate(parts):
            box(ax, 0.2 + i * 3.9, y - 0.25, 3.3, 1.2, t, c)
            if i:
                arrow(ax, 0.2 + i * 3.9 - 0.6, y + .35, 0.2 + i * 3.9, y + .35)
    ax.set_title("Arquitecturas de detección (variantes realmente utilizadas)\n"
                 "RetinaFace y BlazeFace NO son conversiones de MTCNN: son alternativas de una etapa", fontsize=8)
