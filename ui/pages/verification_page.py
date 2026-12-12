"""Módulo 1: verificación facial, One-shot y redes siamesas."""
from __future__ import annotations

import random

from PySide6.QtWidgets import (QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
                               QWidget)

from core.model_manager import DETECTORS, MODELS
from core.similarity_engine import METRICS
from core.verification_engine import verify
from experiments import exp01_verification as e1
from ui.pages.base import ModulePage, scrollable
from ui.widgets.common import ImageView, KpiCard, MplCanvas, ParamForm, set_state
from ui.widgets.diagrams import draw_siamese
from ui.widgets.pickers import IdentityImagePicker

ACADEMIC = ("<b>Ítem 1.</b> <i>Face verification</i>, <i>One-shot learning</i> y <i>redes siamesas</i> se relacionan así: "
            "la verificación decide si dos fotos son de la misma persona; una red siamesa resuelve eso con un "
            "<b>único extractor de embeddings compartido</b> por ambas entradas y una distancia entre sus salidas; y "
            "el enfoque One-shot registra a una persona con <b>una sola foto</b> porque lo que se compara son "
            "embeddings, sin reentrenar. Aquí se usan modelos <b>preentrenados</b>: el registro One-shot no "
            "entrena la red con una sola fotografía.")
DETS = [k for k, v in DETECTORS.items() if v["embedding"]]


def demo_verify(ctx, ref, test, model, detector, metric, threshold):
    ra = ctx.extractor.embed(ref.path, model, detector, use_cache=False)
    ctx.progress(1, 2, "Referencia procesada")
    rb = ctx.extractor.embed(test.path, model, detector, use_cache=False)
    ctx.progress(2, 2, "Prueba procesada")
    out = {"ra": ra, "rb": rb, "model": model, "metric": metric, "y_true": int(ref.identity == test.identity),
           "ref": ref, "test": test}
    if ra.status == "ok" and rb.status == "ok":
        v = verify(ra.vec, rb.vec, model, metric, threshold or None)
        out.update(distance=v.distance, threshold=v.threshold, verified=v.verified,
                   correct=v.verified == bool(out["y_true"]),
                   ms=ra.timings_ms.get("total_ms", 0) + rb.timings_ms.get("total_ms", 0))
    return out


class VerificationPage(ModulePage):
    def __init__(self, services, parent=None):
        super().__init__(services, "01 · Verificación facial, One-shot y redes siamesas", ACADEMIC, parent=parent)
        # ---- demostración
        demo = QWidget()
        h = QHBoxLayout(demo)
        left = QVBoxLayout()
        self.ref, self.test = IdentityImagePicker("Imagen de referencia", services), IdentityImagePicker("Imagen de prueba", services)
        self.mode = QComboBox()
        self.mode.addItems(["Manual", "Misma identidad (automática)", "Otra identidad (automática)"])
        draw = QPushButton("Elegir imagen de prueba")
        draw.setObjectName("secondary")
        draw.clicked.connect(self.pick_test)
        self.form = ParamForm([
            {"key": "model", "label": "Modelo", "kind": "choice", "choices": list(MODELS), "default": "Facenet"},
            {"key": "detector", "label": "Detector", "kind": "choice", "choices": DETS, "default": "mtcnn"},
            {"key": "metric", "label": "Métrica", "kind": "choice", "choices": list(METRICS), "default": "cosine"},
            {"key": "threshold", "label": "Umbral (0 = a priori)", "kind": "float", "default": 0.0, "max": 200.0,
             "tip": "0 usa el umbral de DeepFace para el modelo y la métrica elegidos."}])
        self.run_btn = QPushButton("Ejecutar verificación")
        self.run_btn.clicked.connect(self.run_demo)
        self.run_panel.bind_buttons(self.run_btn, draw)
        for w in (self.ref, self.test, self.mode, draw, self.form, self.run_btn):
            left.addWidget(w)
        left.addStretch(1)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(360)
        h.addWidget(scrollable(lw))
        right = QVBoxLayout()
        self.msg = QLabel("")
        self.msg.setWordWrap(True)
        right.addWidget(self.msg)
        imgs = QGridLayout()
        self.views = [ImageView(t, min_size=150) for t in ("Referencia", "Prueba", "Rostro alineado (ref.)", "Rostro alineado (prueba)")]
        for i, (v, t) in enumerate(zip(self.views, ("Referencia", "Prueba", "Rostro alineado (ref.)", "Rostro alineado (prueba)"))):
            imgs.addWidget(QLabel(t), 0, i)
            imgs.addWidget(v, 1, i)
        right.addLayout(imgs)
        kp = QGridLayout()
        self.kpi = {k: KpiCard(k) for k in ("Dimensión", "Distancia", "Umbral", "Etiqueta real", "Resultado",
                                            "¿Predicción correcta?", "Tiempo (ms)")}
        for i, c in enumerate(self.kpi.values()):
            kp.addWidget(c, i // 4, i % 4)
        right.addLayout(kp)
        self.emb_canvas, self.diagram = MplCanvas(6, 3), MplCanvas(7, 3.2)
        right.addWidget(self.emb_canvas)
        right.addWidget(self.diagram)
        rw = QWidget()
        rw.setLayout(right)
        h.addWidget(scrollable(rw), 1)
        self.tabs.addTab(demo, "Demostración individual")
        draw_siamese(self.diagram.fig, "Facenet", "cosine")
        self.form.w["model"].currentTextChanged.connect(self._diagram)
        self.form.w["metric"].currentTextChanged.connect(self._diagram)
        # ---- experimentos por lotes
        common = [
            {"key": "model", "label": "Modelo", "kind": "choice", "choices": list(MODELS), "default": "Facenet"},
            {"key": "detector", "label": "Detector", "kind": "choice", "choices": DETS, "default": "mtcnn"},
            {"key": "metric", "label": "Métrica", "kind": "choice", "choices": list(METRICS), "default": "cosine"},
            {"key": "seed", "label": "Semilla", "kind": "int", "default": 42, "max": 10**9},
            {"key": "use_cache", "label": "Usar caché de embeddings", "kind": "bool", "default": True}]
        self.add_batch_tab("Experimento por pares", [
            {"key": "n_pos", "label": "Pares positivos", "kind": "int", "default": 200, "max": 5000},
            {"key": "n_neg", "label": "Pares negativos", "kind": "int", "default": 200, "max": 5000}] + common +
            [{"key": "calibrate_split", "label": "Calibrar umbral (identidades disjuntas)", "kind": "bool", "default": True}],
            lambda ctx, v: e1.run(ctx, services.dataset_path("lfw"), v),
            "El umbral a priori es el de DeepFace (no se ajusta con estos datos). La calibración opcional se evalúa "
            "con identidades distintas a las usadas para calibrar.")
        self.add_batch_tab("Evaluación One-shot", common,
                           lambda ctx, v: e1.run_oneshot(ctx, services.dataset_path("lfw"), v),
                           "Se registra UNA foto por identidad y las demás son de prueba. No se reentrena ningún modelo.")
        self.finalize_tabs()

    def _diagram(self) -> None:
        draw_siamese(self.diagram.fig, self.form.w["model"].currentText(), self.form.w["metric"].currentText())
        self.diagram.draw()

    def refresh(self) -> None:
        self.ref.reload()
        self.test.reload()

    def pick_test(self) -> None:
        r, mode = self.ref.record(), self.mode.currentText()
        if r is None or mode == "Manual":
            return
        ids = self.ref._ids
        if mode.startswith("Misma"):
            cands = [x for x in ids.get(r.identity, []) if x.image_id != r.image_id]
        else:
            cands = [x for k, v in ids.items() if k != r.identity for x in v]
        if cands:
            c = random.choice(cands)
            self.test.select(c.identity, c.image_id)

    def run_demo(self) -> None:
        r, t = self.ref.record(), self.test.record()
        if r is None or t is None:
            self.msg.setText("Seleccione una imagen de referencia y una de prueba (dataset LFW disponible en la página Datasets).")
            return
        if r.image_id == t.image_id:
            self.msg.setText("La referencia y la prueba son la misma imagen: elija otra para una comparación válida.")
            return
        v = self.form.values()
        self.msg.setText("")
        self.views[0].set_path(r.path)
        self.views[1].set_path(t.path)
        self.run_panel.launch(lambda ctx: demo_verify(ctx, r, t, v["model"], v["detector"], v["metric"], v["threshold"]))

    def _show(self, res) -> None:
        if not isinstance(res, dict) or "ra" not in res:
            return
        ra, rb = res["ra"], res["rb"]
        self.views[2].set_array(ra.extra.get("face_preview") if ra.status == "ok" else None)
        self.views[3].set_array(rb.extra.get("face_preview") if rb.status == "ok" else None)
        bad = [(n, x) for n, x in (("la referencia", ra), ("la imagen de prueba", rb)) if x.status != "ok"]
        if bad:
            n, x = bad[0]
            self.msg.setText(f"No se pudo verificar: problema en {n} ({'sin rostro detectado' if x.status == 'no_face' else 'error de inferencia'}): {x.error}")
            set_state(self.msg, "bad")
            return
        ok = res["correct"]
        self.kpi["Dimensión"].set_value(str(len(ra.vec)))
        self.kpi["Distancia"].set_value(f"{res['distance']:.4f}")
        self.kpi["Umbral"].set_value(f"{res['threshold']:.3f}")
        self.kpi["Etiqueta real"].set_value("Misma persona" if res["y_true"] else "Personas distintas")
        self.kpi["Resultado"].set_value("VERIFICADO" if res["verified"] else "NO VERIFICADO", "ok" if res["verified"] else "bad")
        self.kpi["¿Predicción correcta?"].set_value("Sí" if ok else "No", "ok" if ok else "bad")
        self.kpi["Tiempo (ms)"].set_value(f"{res['ms']:.0f}")
        ax = self.emb_canvas.clear()
        n = min(64, len(ra.vec))
        x = range(n)
        ax.bar([i - .2 for i in x], ra.vec[:n], .4, label="Referencia", color="#1d4ed8")
        ax.bar([i + .2 for i in x], rb.vec[:n], .4, label="Prueba", color="#22d3ee")
        ax.set_title(f"Embeddings reales: primeras {n} de {len(ra.vec)} dimensiones", fontsize=9)
        ax.set_xlabel("Índice de la dimensión"), ax.set_ylabel("Valor"), ax.legend(fontsize=7)
        self.emb_canvas.draw()
