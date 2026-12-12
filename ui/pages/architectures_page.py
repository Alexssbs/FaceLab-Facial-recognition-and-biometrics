"""Módulo 2: DeepFace y FaceNet (tripletas, embeddings y Triplet Loss)."""
from __future__ import annotations

import random

from PySide6.QtWidgets import (QCheckBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget)

from core.model_manager import DETECTORS
from core.similarity_engine import METRICS, distance
from experiments import exp02_architectures as e2
from services.metrics_engine import l2_normalize
from services.sampling import make_triplets
from ui.pages.base import ModulePage, scrollable
from ui.widgets.common import DataTable, ImageView, MplCanvas, ParamForm
from ui.widgets.diagrams import draw_triplet_loss
from ui.widgets.pickers import IdentityImagePicker

LINKS = ("<a href='https://www.cv-foundation.org/openaccess/content_cvpr_2014/html/Taigman_DeepFace_Closing_the_2014_CVPR_paper.html'>DeepFace (Taigman et al., CVPR 2014)</a> · "
         "<a href='https://www.cv-foundation.org/openaccess/content_cvpr_2015/html/Schroff_FaceNet_A_Unified_2015_CVPR_paper.html'>FaceNet (Schroff et al., CVPR 2015)</a>")
ACADEMIC = ("<b>Ítem 2.</b> Se distinguen tres cosas: el <b>modelo DeepFace</b> (Facebook, 2014), el <b>modelo FaceNet</b> "
            "(Google, 2015) y la <b>librería Python DeepFace</b> que integra varios modelos. FaceNet usa aprendizaje métrico "
            "con <i>Triplet Loss</i> y un extractor compartido por anchor, positive y negative; DeepFace original tiene "
            "su propio procedimiento de entrenamiento y verificación. Ambos producen <b>representaciones comparables</b> "
            "mediante distancias, pero esta demostración <b>no prueba por sí sola</b> que ambos se entrenaran con una "
            "arquitectura siamesa idéntica. Las distancias de modelos distintos <b>no son comparables entre sí</b>. "
            "Referencias: " + LINKS)
DETS = [k for k, v in DETECTORS.items() if v["embedding"]]


def demo_triplet(ctx, a, p, n, models, detector, metric, margin):
    rows, total = [], len(models) * 3
    k = 0
    for m in models:
        embs = []
        for r in (a, p, n):
            embs.append(ctx.extractor.embed(r.path, m, detector, use_cache=False))
            k += 1
            ctx.progress(k, total, f"{m}: imagen {k}")
        if any(e.status != "ok" for e in embs):
            bad = next(e for e in embs if e.status != "ok")
            rows.append({"model": m, "error": f"{bad.status}: {bad.error}"})
            continue
        ea, ep, en = (e.vec for e in embs)
        dap, dan = distance(ea, ep, metric), distance(ea, en, metric)
        la, lp, ln = l2_normalize(ea), l2_normalize(ep), l2_normalize(en)
        rows.append({"model": m, "dim": len(ea), "d_ap": dap, "d_an": dan, "diff": dan - dap, "ok": dap < dan,
                     "d_ap2": float(((la - lp) ** 2).sum()), "d_an2": float(((la - ln) ** 2).sum()),
                     "ms": sum(e.timings_ms.get("total_ms", 0) for e in embs)})
    return {"rows": rows, "metric": metric, "a": a, "p": p, "n": n}


class ArchitecturesPage(ModulePage):
    def __init__(self, services, parent=None):
        super().__init__(services, "02 · DeepFace y FaceNet", ACADEMIC, parent=parent)
        self.last = None
        demo = QWidget()
        h = QHBoxLayout(demo)
        left = QVBoxLayout()
        self.pa, self.pp, self.pn = (IdentityImagePicker(t, services) for t in ("Anchor (identidad A)", "Positive (identidad A)", "Negative (identidad B)"))
        rnd = QPushButton("Tripleta aleatoria")
        rnd.setObjectName("secondary")
        rnd.clicked.connect(self.random_triplet)
        self.f512 = QCheckBox("Incluir Facenet512 (opcional)")
        self.form = ParamForm([
            {"key": "detector", "label": "Detector", "kind": "choice", "choices": DETS, "default": "mtcnn"},
            {"key": "metric", "label": "Métrica", "kind": "choice", "choices": list(METRICS), "default": "cosine"},
            {"key": "margin", "label": "Margen α (Triplet Loss)", "kind": "float", "default": 0.2, "max": 2.0}])
        self.run_btn = QPushButton("Procesar con ambos modelos")
        self.run_btn.clicked.connect(self.run_demo)
        self.run_panel.bind_buttons(self.run_btn, rnd)
        for w in (self.pa, self.pp, self.pn, rnd, self.f512, self.form, self.run_btn):
            left.addWidget(w)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(340)
        h.addWidget(scrollable(lw))
        right = QVBoxLayout()
        self.msg = QLabel("")
        self.msg.setWordWrap(True)
        right.addWidget(self.msg)
        grid = QGridLayout()
        self.views = [ImageView(t, min_size=130) for t in ("Anchor", "Positive", "Negative")]
        for i, (v, t) in enumerate(zip(self.views, ("Anchor", "Positive", "Negative"))):
            grid.addWidget(QLabel(t), 0, i)
            grid.addWidget(v, 1, i)
        right.addLayout(grid)
        self.table = DataTable()
        self.table.setMinimumHeight(120)
        right.addWidget(self.table)
        self.bars, self.tl = MplCanvas(6, 3), MplCanvas(6, 3)
        right.addWidget(self.bars)
        right.addWidget(self.tl)
        rw = QWidget()
        rw.setLayout(right)
        h.addWidget(scrollable(rw), 1)
        self.tabs.addTab(demo, "Demostración con tripleta")
        self.form.w["margin"].valueChanged.connect(self._draw_loss)
        draw_triplet_loss(self.tl.fig, 0.2, None, None)
        self.add_batch_tab("Experimento por lotes", [
            {"key": "n_triplets", "label": "Tripletas", "kind": "int", "default": 200, "max": 5000},
            {"key": "detector", "label": "Detector", "kind": "choice", "choices": DETS, "default": "mtcnn"},
            {"key": "metric", "label": "Métrica", "kind": "choice", "choices": list(METRICS), "default": "cosine"},
            {"key": "margin", "label": "Margen α (ilustrativo)", "kind": "float", "default": 0.2, "max": 2.0},
            {"key": "pca_identities", "label": "Identidades en PCA", "kind": "int", "default": 10, "min": 2, "max": 50},
            {"key": "timing_samples", "label": "Imágenes para tiempos reales", "kind": "int", "default": 20, "max": 500},
            {"key": "facenet512", "label": "Incluir Facenet512 (opcional)", "kind": "bool", "default": False},
            {"key": "seed", "label": "Semilla", "kind": "int", "default": 42, "max": 10**9},
            {"key": "use_cache", "label": "Usar caché de embeddings", "kind": "bool", "default": True}],
            self._batch, "Las mismas tripletas se procesan con DeepFace y FaceNet (128-d). La PCA se calcula por "
                         "separado para cada espacio de embeddings. No se interpreta una distancia menor como "
                         "superioridad de un modelo.")
        self.finalize_tabs()

    def _batch(self, ctx, v):
        v = dict(v)
        v["models"] = ["DeepFace", "Facenet"] + (["Facenet512"] if v.pop("facenet512") else [])
        return e2.run(ctx, self.services.dataset_path("lfw"), v)

    def refresh(self) -> None:
        for p in (self.pa, self.pp, self.pn):
            p.reload()

    def random_triplet(self) -> None:
        recs = self.services.dataset("lfw").records
        t = make_triplets(recs, 1, random.randrange(10**6))
        if t:
            for pk, r in zip((self.pa, self.pp, self.pn), t[0]):
                pk.select(r.identity, r.image_id)

    def run_demo(self) -> None:
        a, p, n = self.pa.record(), self.pp.record(), self.pn.record()
        if None in (a, p, n):
            self.msg.setText("Seleccione las tres imágenes (dataset LFW en la página Datasets).")
            return
        if a.identity != p.identity or a.identity == n.identity or a.image_id == p.image_id:
            self.msg.setText("Tripleta inválida: anchor y positive deben ser imágenes DIFERENTES de la misma identidad, y negative de otra identidad.")
            return
        self.msg.setText("")
        for v, r in zip(self.views, (a, p, n)):
            v.set_path(r.path)
        v = self.form.values()
        models = ["DeepFace", "Facenet"] + (["Facenet512"] if self.f512.isChecked() else [])
        self.run_panel.launch(lambda ctx: demo_triplet(ctx, a, p, n, models, v["detector"], v["metric"], v["margin"]))

    def _draw_loss(self) -> None:
        ref = next((r for r in (self.last or {}).get("rows", []) if r["model"] == "Facenet" and "d_ap2" in r), None)
        draw_triplet_loss(self.tl.fig, self.form.w["margin"].value(), ref and ref["d_ap2"], ref and ref["d_an2"])
        self.tl.draw()

    def _show(self, res) -> None:
        if not isinstance(res, dict) or "rows" not in res:
            return
        self.last = res
        rows = res["rows"]
        disp = [{"Modelo": r["model"], "Dimensión": r.get("dim"), "d(anchor,positive)": r.get("d_ap"),
                 "d(anchor,negative)": r.get("d_an"), "Diferencia": r.get("diff"),
                 "¿d(a,p) < d(a,n)?": ("Sí" if r["ok"] else "No") if "ok" in r else r.get("error"),
                 "Tiempo (ms)": r.get("ms")} for r in rows]
        self.table.set_rows(disp)
        good = [r for r in rows if "d_ap" in r]
        ax = self.bars.clear()
        for i, r in enumerate(good):
            ax.bar([i - .2], [r["d_ap"]], .4, color="#2e9d5b", label="d(anchor,positive)" if i == 0 else None)
            ax.bar([i + .2], [r["d_an"]], .4, color="#c0392b", label="d(anchor,negative)" if i == 0 else None)
        ax.set_xticks(range(len(good)), [r["model"] for r in good])
        ax.set_ylabel(f"Distancia ({res['metric']})")
        ax.set_title("Distancias por modelo (cada modelo en su propio espacio: no comparar entre barras de modelos distintos)", fontsize=7)
        ax.legend(fontsize=7)
        self.bars.draw()
        self._draw_loss()
