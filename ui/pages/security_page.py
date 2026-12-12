"""Módulo 5: seguridad biométrica (simulación académica; no es un sistema certificado)."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from PySide6.QtWidgets import (QComboBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton,
                               QTabWidget, QVBoxLayout, QWidget)

from core.antispoofing_engine import PROTOCOLS
from core.model_manager import DETECTORS, MODELS
from core.similarity_engine import METRICS
from experiments import exp05_security as e5
from ui.pages.base import ModulePage, scrollable
from ui.widgets.camera import CameraDialog
from ui.widgets.common import DataTable, ImageView, KpiCard, ParamForm, ResultView, RunPanel, set_state
from ui.widgets.pickers import IdentityImagePicker

ACADEMIC = ("<b>Ítem 5.</b> Simulación académica de seguridad biométrica (no certificada, no controla ninguna cerradura). "
            "<b>Ataques de presentación</b> (foto impresa, pantalla) y <b>deepfakes</b> son problemas distintos: el "
            "anti-spoofing de DeepFace (MiniFASNet) <b>no es un detector especializado de deepfakes</b>. Un rostro generado por "
            "IA no implica una identidad sintética fraudulenta, y el resultado «genuino» del anti-spoofing no prueba que una "
            "identidad civil sea auténtica. Las imágenes estáticas no equivalen a una prueba de vitalidad en tiempo real y los "
            "tiempos son de este equipo, no de un sistema embebido.")
DETS = [k for k, v in DETECTORS.items() if v["embedding"]]


class SubTab(QWidget):
    """Pestaña autónoma con su propio panel de ejecución y visor de resultados."""

    def __init__(self, services):
        super().__init__()
        self.services = services
        self.lay = QVBoxLayout(self)
        self.inner = QTabWidget()
        self.run_panel = RunPanel(services)
        self.result_view = ResultView(services)
        self.lay.addWidget(self.inner, 1)
        self.lay.addWidget(self.run_panel)
        self._res_idx = None
        self.run_panel.finished.connect(self._done)
        if hasattr(self, "_show"):
            self.run_panel.finished.connect(self._show)

    def add_batch(self, specs, runner, note):
        w = QWidget()
        h = QHBoxLayout(w)
        box = QGroupBox("Configuración del experimento")
        bl = QVBoxLayout(box)
        form = ParamForm(specs)
        run = QPushButton("Ejecutar evaluación por lotes")
        n = QLabel(note)
        n.setObjectName("hint")
        n.setWordWrap(True)
        for x in (form, n, run):
            bl.addWidget(x)
        bl.addStretch(1)
        box.setMaximumWidth(430)
        h.addWidget(box)
        h.addStretch(1)
        self.inner.addTab(w, "Experimento por lotes")
        self.run_panel.bind_buttons(run)
        self.batch_form, self.batch_btn = form, run
        run.clicked.connect(lambda: self.run_panel.launch(lambda ctx: runner(ctx, form.values())))
        return w

    def finalize(self):
        self._res_idx = self.inner.addTab(self.result_view, "Resultados")

    def _done(self, res) -> None:
        if hasattr(res, "run_id"):
            self.result_view.show_run(res.path)
            if self._res_idx is not None:
                self.inner.setCurrentIndex(self._res_idx)


class AccessTab(SubTab):
    def __init__(self, services):
        super().__init__(services)
        self.tmp = Path(tempfile.mkdtemp(prefix="facelab_tmp_"))
        self.ref_override = self.test_override = None
        demo = QWidget()
        h = QHBoxLayout(demo)
        left = QVBoxLayout()
        self.ref = IdentityImagePicker("Referencia autorizada (registro local temporal)", services)
        self.test = IdentityImagePicker("Imagen de prueba", services)
        self.ref_lbl, self.test_lbl = QLabel(""), QLabel("")
        for lbl in (self.ref_lbl, self.test_lbl):
            lbl.setObjectName("hint")
            lbl.setWordWrap(True)
        self.ref.changed.connect(lambda: self._reset("ref"))
        self.test.changed.connect(lambda: self._reset("test"))
        self.form = ParamForm([
            {"key": "model", "label": "Modelo", "kind": "choice", "choices": list(MODELS), "default": "Facenet"},
            {"key": "detector", "label": "Detector", "kind": "choice", "choices": DETS, "default": "mtcnn"},
            {"key": "metric", "label": "Métrica", "kind": "choice", "choices": list(METRICS), "default": "cosine"},
            {"key": "protocol", "label": "Protocolo anti-spoofing", "kind": "choice", "choices": list(PROTOCOLS), "default": "redeteccion"},
            {"key": "require", "label": "Exigir anti-spoofing", "kind": "bool", "default": True}])
        self.run_btn = QPushButton("Simular acceso")
        self.run_btn.clicked.connect(self.run_demo)
        btns = []
        for who, pk in (("ref", self.ref), ("test", self.test)):
            f = QPushButton(f"Cargar archivo ({'referencia' if who == 'ref' else 'prueba'})…")
            f.setObjectName("secondary")
            f.clicked.connect(lambda _=False, w=who: self.load_file(w))
            c = QPushButton(f"Cámara ({'referencia' if who == 'ref' else 'prueba'})…")
            c.setObjectName("secondary")
            c.clicked.connect(lambda _=False, w=who: self.use_camera(w))
            btns += [f, c]
        self.run_panel.bind_buttons(self.run_btn)
        for w in (self.ref, self.ref_lbl, btns[0], btns[1], self.test, self.test_lbl, btns[2], btns[3], self.form, self.run_btn):
            left.addWidget(w)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(360)
        h.addWidget(scrollable(lw))
        right = QVBoxLayout()
        self.msg = QLabel("La decisión es una SIMULACIÓN. Ante ausencia de rostro, varios rostros, error o duda: denegación segura.")
        self.msg.setObjectName("hint")
        self.msg.setWordWrap(True)
        right.addWidget(self.msg)
        g = QGridLayout()
        self.v_ref, self.v_test = ImageView("Referencia", 150), ImageView("Prueba", 150)
        g.addWidget(self.v_ref, 0, 0), g.addWidget(self.v_test, 0, 1)
        right.addLayout(g)
        self.decision = QLabel("—")
        self.decision.setObjectName("decision")
        self.reason = QLabel("")
        self.reason.setWordWrap(True)
        right.addWidget(self.decision)
        right.addWidget(self.reason)
        kp = QGridLayout()
        self.kpi = {k: KpiCard(k) for k in ("Detección", "Anti-spoofing", "Score anti-spoofing", "Distancia", "Umbral", "Tiempo (ms)")}
        for i, c in enumerate(self.kpi.values()):
            kp.addWidget(c, i // 3, i % 3)
        right.addLayout(kp)
        right.addStretch(1)
        rw = QWidget()
        rw.setLayout(right)
        h.addWidget(scrollable(rw), 1)
        self.inner.addTab(demo, "Simulación individual")
        self.add_batch([
            {"key": "n_genuine", "label": "Intentos genuinos", "kind": "int", "default": 100, "max": 2000},
            {"key": "n_impostor", "label": "Intentos impostores", "kind": "int", "default": 100, "max": 2000},
            {"key": "model", "label": "Modelo", "kind": "choice", "choices": list(MODELS), "default": "Facenet"},
            {"key": "detector", "label": "Detector", "kind": "choice", "choices": DETS, "default": "mtcnn"},
            {"key": "spoof_protocol", "label": "Protocolo anti-spoofing", "kind": "choice", "choices": list(PROTOCOLS), "default": "redeteccion"},
            {"key": "seed", "label": "Semilla", "kind": "int", "default": 42, "max": 10**9}],
            lambda ctx, v: e5.run_access_simulation(ctx, services.dataset_path("lfw"), v),
            "Una referencia autorizada por identidad; intentos genuinos e impostores sobre LFW. Imágenes reales de "
            "LFW pueden ser rechazadas por el anti-spoofing: se reporta tal cual.")
        self.finalize()

    def reload(self) -> None:
        self.ref.reload()
        self.test.reload()

    def _reset(self, who: str) -> None:
        setattr(self, f"{who}_override", None)
        getattr(self, f"{who}_lbl").setText("")

    def _set(self, who: str, path: Path) -> None:
        setattr(self, f"{who}_override", Path(path))
        getattr(self, f"{who}_lbl").setText(f"Usando: {Path(path).name}")
        (self.v_ref if who == "ref" else self.v_test).set_path(path)

    def load_file(self, who: str) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Seleccionar imagen", "", "Imágenes (*.png *.jpg *.jpeg *.bmp)")
        if p:
            self._set(who, Path(p))

    def use_camera(self, who: str) -> None:
        dlg = CameraDialog(self.tmp, parent=self)
        dlg.exec()
        if dlg.saved:
            self._set(who, dlg.saved)

    def run_demo(self) -> None:
        rp = self.ref_override or (self.ref.record().path if self.ref.record() else None)
        tp = self.test_override or (self.test.record().path if self.test.record() else None)
        if rp is None or tp is None:
            self.msg.setText("Seleccione o cargue una imagen de referencia y una de prueba.")
            return
        self.v_ref.set_path(rp)
        self.v_test.set_path(tp)
        v = self.form.values()
        self.run_panel.launch(lambda ctx: e5.decide_access(ctx, rp, tp, v["model"], v["detector"], v["metric"], None,
                                                           v["protocol"], "yolov8n", v["require"], use_cache=False))

    def _show(self, r) -> None:
        if not isinstance(r, dict) or "access" not in r:
            return
        ok = r["access"] == "PERMITIDO"
        self.decision.setText("ACCESO PERMITIDO (simulado)" if ok else "ACCESO DENEGADO (simulado)")
        set_state(self.decision, "ok" if ok else "bad")
        self.reason.setText(f"Motivo: {r['reason']}")
        self.kpi["Detección"].set_value(str(r["detection_status"]), "ok" if r["detection_status"] == "ok" else "bad")
        sp = r["antispoof_status"]
        self.kpi["Anti-spoofing"].set_value("no ejecutado" if sp is None else ("genuina" if r["is_real"] else ("ataque" if r["is_real"] is False else sp)),
                                            None if sp is None else ("ok" if r["is_real"] else "bad"))
        self.kpi["Score anti-spoofing"].set_value("—" if r["antispoof_score"] is None else f"{r['antispoof_score']:.3f}")
        self.kpi["Distancia"].set_value("—" if r["distance"] is None else f"{r['distance']:.4f}")
        self.kpi["Umbral"].set_value(f"{r['threshold']:.3f}")
        self.kpi["Tiempo (ms)"].set_value(f"{r['time_ms']:.0f}")

    def cleanup(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)


class ClassificationTab(SubTab):
    """Anti-spoofing (CelebA-Spoof) o deepfakes: modo individual + lote."""

    def __init__(self, services, key: str, positive: str, negative: str, runner, note: str, extra_text: str = ""):
        super().__init__(services)
        self._recs = []
        self.key, self.positive, self.negative = key, positive, negative
        demo = QWidget()
        h = QHBoxLayout(demo)
        left = QVBoxLayout()
        self.cls, self.img = QComboBox(), QComboBox()
        self.cls.addItems(["Todas", negative, positive])
        self.cls.currentIndexChanged.connect(self._fill)
        self.img.currentIndexChanged.connect(self._prev)
        self.form = ParamForm([
            {"key": "protocol", "label": "Protocolo", "kind": "choice", "choices": list(PROTOCOLS), "default": "redeteccion"},
            {"key": "detector", "label": "Detector", "kind": "choice", "choices": DETS, "default": "yolov8n"}])
        self.run_btn = QPushButton("Analizar imagen")
        self.run_btn.clicked.connect(self.run_one)
        self.run_panel.bind_buttons(self.run_btn)
        for w in (QLabel("Clase"), self.cls, QLabel("Imagen"), self.img, self.form, self.run_btn):
            left.addWidget(w)
        if extra_text:
            t = QLabel(extra_text)
            t.setWordWrap(True)
            t.setObjectName("academic")
            left.addWidget(t)
        left.addStretch(1)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(380)
        h.addWidget(scrollable(lw))
        right = QVBoxLayout()
        self.msg = QLabel("")
        self.msg.setWordWrap(True)
        self.view = ImageView("Imagen", 220)
        kp = QGridLayout()
        self.kpi = {k: KpiCard(k) for k in ("Etiqueta real", "Predicción", "Score (si el backend lo da)", "Tiempo (ms)", "Resultado")}
        for i, c in enumerate(self.kpi.values()):
            kp.addWidget(c, i // 3, i % 3)
        right.addWidget(self.msg), right.addWidget(self.view, 1), right.addLayout(kp)
        rw = QWidget()
        rw.setLayout(right)
        h.addWidget(rw, 1)
        self.inner.addTab(demo, "Análisis individual")
        self.add_batch([
            {"key": "protocol", "label": "Protocolo", "kind": "choice", "choices": list(PROTOCOLS), "default": "redeteccion"},
            {"key": "detector", "label": "Detector (redetección)", "kind": "choice", "choices": DETS, "default": "yolov8n"}],
            runner, note)
        self.finalize()
        self._recs = []

    def reload(self) -> None:
        self._recs = self.services.dataset(self.key).records
        self._fill()

    def _sel(self):
        c = self.cls.currentText()
        return [r for r in self._recs if c == "Todas" or r.label == c]

    def _fill(self) -> None:
        self.img.blockSignals(True)
        self.img.clear()
        self.img.addItems([r.image_id for r in self._sel()])
        self.img.blockSignals(False)
        self._prev()

    def current(self):
        return next((r for r in self._sel() if r.image_id == self.img.currentText()), None)

    def _prev(self) -> None:
        r = self.current()
        self.view.set_path(r.path if r else None)

    def run_one(self) -> None:
        r = self.current()
        if r is None:
            self.msg.setText("Dataset no disponible: copie la carpeta o configúrela en la página Datasets.")
            return
        v = self.form.values()
        self.run_panel.launch(lambda ctx: {"rec": r, "res": ctx.spoof.analyze(r.path, v["protocol"], v["detector"])})

    def _show(self, d) -> None:
        if not isinstance(d, dict) or "res" not in d:
            return
        r, s = d["rec"], d["res"]
        self.kpi["Etiqueta real"].set_value(r.label)
        self.kpi["Tiempo (ms)"].set_value(f"{s.ms:.0f}")
        if s.status != "ok":
            self.msg.setText(f"No evaluable ({'sin rostro' if s.status == 'no_face' else 'error'}): {s.error}. No se clasifica como {self.positive}.")
            self.kpi["Predicción"].set_value("no evaluable", "warn")
            self.kpi["Resultado"].set_value("—")
            return
        self.msg.setText("")
        pred = self.negative if s.is_real else self.positive
        self.kpi["Predicción"].set_value(pred)
        self.kpi["Score (si el backend lo da)"].set_value("—" if s.score is None else f"{s.score:.3f}")
        good = pred == r.label
        self.kpi["Resultado"].set_value("Correcto" if good else "Incorrecto", "ok" if good else "bad")


class SecurityPage(ModulePage):
    def __init__(self, services, parent=None):
        super().__init__(services, "05 · Seguridad biométrica", ACADEMIC, parent=parent)
        self.run_panel.hide()
        self.access = AccessTab(services)
        self.spoof = ClassificationTab(
            services, "celeba_spoof", "spoof", "live", lambda ctx, v: e5.run_antispoofing(ctx, services.dataset_path("celeba_spoof"), v),
            "Positivo = ataque (spoof). Se reportan APCER, BPCER y ACER agregados (sin tipos de ataque) con intervalos de "
            "confianza; NO es una evaluación certificada ISO/IEC 30107-3. Las muestras sin rostro se excluyen y se informa la cobertura.")
        self.deepfake = ClassificationTab(
            services, "deepfake", "fake", "real", lambda ctx, v: e5.run_deepfake(ctx, services.dataset_path("deepfake"), v),
            "EVALUACIÓN EXPLORATORIA fuera del dominio de un detector de ataques de presentación. Positivo = fake. No se "
            "reportan APCER/BPCER. DeepFace no es un detector de deepfakes.",
            "Los ataques de presentación y los deepfakes son problemas distintos. Un modelo puede detectar fotos impresas o pantallas y "
            "fallar ante manipulaciones digitales.")
        for w, n in ((self.access, "A · Simulación de control de acceso"), (self.spoof, "B · Anti-spoofing (CelebA-Spoof)"),
                     (self.deepfake, "C · Evaluación frente a deepfakes")):
            self.tabs.addTab(w, n)

    def refresh(self) -> None:
        self.access.reload()
        self.spoof.reload()
        self.deepfake.reload()

    def shutdown(self) -> None:
        for t in (self.access, self.spoof, self.deepfake):
            t.run_panel.shutdown()
        self.access.cleanup()
