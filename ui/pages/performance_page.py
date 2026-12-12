"""Módulo 3: reconocimiento 1:N frente a verificación 1:1."""
from __future__ import annotations

import random
import time

import numpy as np
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from core.model_manager import DETECTORS, MODELS
from core.recognition_engine import identify
from core.similarity_engine import METRICS
from core.verification_engine import verify
from experiments import exp03_performance as e3
from services.sampling import build_gallery
from ui.pages.base import ModulePage, scrollable
from ui.widgets.common import DataTable, ImageView, KpiCard, MplCanvas, ParamForm
from ui.widgets.diagrams import draw_pipeline
from ui.widgets.pickers import IdentityImagePicker

ACADEMIC = ("<b>Ítem 3.</b> Verificación (1:1) y reconocimiento (1:N) <b>comparten</b> carga de imagen, detección, "
            "alineación/preprocesamiento y extracción de embedding; <b>se diferencian</b> en el último paso: comparar con "
            "una referencia frente a comparar con N embeddings, ordenarlos y elegir Top-K (o «desconocido» si ninguno "
            "supera el umbral). El experimento mide ambos de forma transparente: <b>no se manipulan</b> los resultados para "
            "que el reconocimiento salga más lento; si la tendencia no aparece, se muestra tal cual.")
DETS = [k for k, v in DETECTORS.items() if v["embedding"]]


def demo_run(ctx, services_records, query, ref, size, top_k, model, detector, metric):
    ex = ctx.extractor
    refs = [r for r in services_records if r.image_id != query.image_id]
    g = build_gallery(refs, query, size, random.randrange(10**6))
    t_prep0 = time.perf_counter()
    vecs, labels, skipped = [], [], 0
    for i, r in enumerate(g.items, 1):
        ctx.check()
        e = ex.embed(r.path, model, detector, use_cache=True)
        if e.status == "ok":
            vecs.append(e.vec)
            labels.append(r.identity)
        else:
            skipped += 1
        ctx.progress(i, len(g.items), f"Preparando galería {i}/{len(g.items)}")
    prep_ms = (time.perf_counter() - t_prep0) * 1000
    q = ex.embed(query.path, model, detector, use_cache=False)          # inferencia real con tiempos por etapa
    rf = ex.embed(ref.path, model, detector, use_cache=True)
    out = {"query": query, "ref": ref, "model": model, "prep_ms": prep_ms, "skipped": skipped, "q": q, "rf": rf,
           "gallery": g}
    if q.status != "ok" or rf.status != "ok" or not vecs:
        return out
    t0 = time.perf_counter_ns()
    v = verify(q.vec, rf.vec, model, metric)
    cmp_ms = (time.perf_counter_ns() - t0) / 1e6
    res = identify(q.vec, np.stack(vecs), labels, model, metric, None, top_k)
    out.update(v=v, cmp_ms=cmp_ms, res=res)
    return out


class PerformancePage(ModulePage):
    def __init__(self, services, parent=None):
        super().__init__(services, "03 · Reconocimiento frente a verificación", ACADEMIC, parent=parent)
        demo = QWidget()
        h = QHBoxLayout(demo)
        left = QVBoxLayout()
        self.qp, self.rp = IdentityImagePicker("Fotografía de consulta", services), IdentityImagePicker("Identidad de referencia (1:1)", services)
        self.form = ParamForm([
            {"key": "size", "label": "Tamaño de galería (embeddings)", "kind": "int", "default": 50, "min": 2, "max": 200},
            {"key": "top_k", "label": "Top-K", "kind": "int", "default": 5, "min": 1, "max": 20},
            {"key": "model", "label": "Modelo", "kind": "choice", "choices": list(MODELS), "default": "Facenet"},
            {"key": "detector", "label": "Detector", "kind": "choice", "choices": DETS, "default": "mtcnn"},
            {"key": "metric", "label": "Métrica", "kind": "choice", "choices": list(METRICS), "default": "cosine"}])
        self.run_btn = QPushButton("Ejecutar 1:1 y 1:N")
        self.run_btn.clicked.connect(self.run_demo)
        self.run_panel.bind_buttons(self.run_btn)
        for w in (self.qp, self.rp, self.form, self.run_btn):
            left.addWidget(w)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(340)
        h.addWidget(scrollable(lw))
        right = QVBoxLayout()
        self.msg = QLabel("")
        self.msg.setWordWrap(True)
        right.addWidget(self.msg)
        g = QGridLayout()
        self.qv, self.rv = ImageView("Consulta", 140), ImageView("Referencia", 140)
        g.addWidget(QLabel("Consulta"), 0, 0), g.addWidget(self.qv, 1, 0)
        g.addWidget(QLabel("Referencia 1:1"), 0, 1), g.addWidget(self.rv, 1, 1)
        right.addLayout(g)
        kp = QGridLayout()
        self.kpi = {k: KpiCard(k) for k in ("Identidad reclamada", "Verificación 1:1", "Distancia 1:1", "Identidad hallada (1:N)",
                                            "Umbral", "Galería (emb. / identidades)")}
        for i, c in enumerate(self.kpi.values()):
            kp.addWidget(c, i // 3, i % 3)
        right.addLayout(kp)
        self.topk, self.stages = DataTable(), DataTable()
        self.topk.setMinimumHeight(140)
        self.stages.setMinimumHeight(140)
        right.addWidget(QLabel("Top-K coincidencias (una por identidad)"))
        right.addWidget(self.topk)
        right.addWidget(QLabel("Tiempo por etapa (ms)"))
        right.addWidget(self.stages)
        self.chart, self.diagram = MplCanvas(6, 3), MplCanvas(7, 3.4)
        right.addWidget(self.chart)
        right.addWidget(self.diagram)
        draw_pipeline(self.diagram.fig)
        rw = QWidget()
        rw.setLayout(right)
        h.addWidget(scrollable(rw), 1)
        self.tabs.addTab(demo, "Demostración individual")
        self.add_batch_tab("Benchmark 1:1 vs 1:N", [
            {"key": "gallery_sizes", "label": "Tamaños de galería", "kind": "text", "as": "int_list", "default": "5,10,25,50,100,200"},
            {"key": "repetitions", "label": "Repeticiones", "kind": "int", "default": 30, "min": 1, "max": 1000},
            {"key": "inner_repeats", "label": "Operaciones por repetición (comparación)", "kind": "int", "default": 50, "min": 1, "max": 10000},
            {"key": "model", "label": "Modelo", "kind": "choice", "choices": list(MODELS), "default": "Facenet"},
            {"key": "detector", "label": "Detector", "kind": "choice", "choices": DETS, "default": "mtcnn"},
            {"key": "metric", "label": "Métrica", "kind": "choice", "choices": list(METRICS), "default": "cosine"},
            {"key": "include_full_pipeline", "label": "Medir tiempo completo (inferencia real)", "kind": "bool", "default": True},
            {"key": "seed", "label": "Semilla", "kind": "int", "default": 42, "max": 10**9}],
            lambda ctx, v: e3.run(ctx, services.dataset_path("lfw"), v),
            "Hay 50 identidades × 5 imágenes: una consulta por identidad y 4 referencias (hasta 200 embeddings, que NO "
            "son 200 personas). Tiempos de ESTE equipo; el procesamiento de la consulta usa inferencia real, sin caché.")
        self.finalize_tabs()

    def refresh(self) -> None:
        self.qp.reload()
        self.rp.reload()

    def run_demo(self) -> None:
        q, r = self.qp.record(), self.rp.record()
        if q is None or r is None:
            self.msg.setText("Seleccione la consulta y la referencia (dataset LFW en la página Datasets).")
            return
        if q.image_id == r.image_id:
            self.msg.setText("La consulta y la referencia son la misma imagen: elija otra.")
            return
        self.msg.setText("")
        self.qv.set_path(q.path)
        self.rv.set_path(r.path)
        v = self.form.values()
        recs = self.services.dataset("lfw").records
        self.run_panel.launch(lambda ctx: demo_run(ctx, recs, q, r, v["size"], v["top_k"], v["model"], v["detector"], v["metric"]))

    def _show(self, res) -> None:
        if not isinstance(res, dict) or "q" not in res:
            return
        q, rf = res["q"], res["rf"]
        if q.status != "ok" or rf.status != "ok" or "res" not in res:
            bad = q if q.status != "ok" else rf
            self.msg.setText(f"No se pudo completar la comparación: {bad.status} – {bad.error or 'galería sin embeddings válidos'}")
            return
        v, r, g = res["v"], res["res"], res["gallery"]
        self.kpi["Identidad reclamada"].set_value(res["ref"].identity)
        self.kpi["Verificación 1:1"].set_value("VERIFICADA" if v.verified else "NO VERIFICADA", "ok" if v.verified else "bad")
        self.kpi["Distancia 1:1"].set_value(f"{v.distance:.4f}")
        found = r["decision"]
        self.kpi["Identidad hallada (1:N)"].set_value(found, "ok" if found == res["query"].identity else "bad")
        self.kpi["Umbral"].set_value(f"{r['threshold']:.3f}")
        self.kpi["Galería (emb. / identidades)"].set_value(f"{r['n_embeddings']} / {r['n_identities']}")
        self.topk.set_rows([{"Posición": t["rank"], "Identidad": t["identity"], "Distancia": t["distance"],
                             "¿Supera el criterio?": "Sí" if t["accepted"] else "No"} for t in r["top_k"]])
        tm = q.timings_ms
        stages = [("Lectura de imagen", tm.get("lectura_ms")), ("Detección + alineación", tm.get("deteccion_alineacion_ms")),
                  ("Extracción de embedding", tm.get("embedding_ms")), ("Comparación 1:1", res["cmp_ms"]),
                  ("Búsqueda + ordenamiento 1:N", r["search_ms"])]
        self.stages.set_rows([{"Etapa": n, "Tiempo (ms)": t, "Flujo": "compartida" if i < 3 else ("1:1" if i == 3 else "1:N")}
                              for i, (n, t) in enumerate(stages)] +
                             [{"Etapa": "Preparación de galería (aparte)", "Tiempo (ms)": res["prep_ms"], "Flujo": "preparación"}])
        ax = self.chart.clear()
        ax.bar([s[0].replace(" + ", "+\n") for s in stages], [s[1] or 0 for s in stages],
               color=["#22d3ee"] * 3 + ["#2e9d5b", "#f59e0b"])
        ax.set_ylabel("Tiempo (ms)"), ax.set_title("Tiempo por etapa de esta consulta (este equipo)", fontsize=9)
        ax.tick_params(axis="x", labelsize=6)
        self.chart.draw()
