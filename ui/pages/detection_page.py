"""Módulo 4: comparación de detectores faciales (WIDER FACE)."""
from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from core.face_detector import get_detector, read_image_bgr
from core.model_manager import DETECTORS
from core.types import BackendUnavailable
from experiments import exp04_detection as e4
from services.metrics_engine import match_detections
from ui.pages.base import ModulePage, scrollable
from ui.widgets.common import MplCanvas, ParamForm, ZoomImageView
from ui.widgets.diagrams import draw_detector_architectures

ACADEMIC = ("<b>Ítem 4.</b> MTCNN es una <b>cascada</b> de tres redes (P-Net, R-Net, O-Net); YOLO es un detector de "
            "<b>una sola etapa</b> (aquí YOLOv8n entrenado para rostros, no un YOLO genérico de personas). "
            "<b>RetinaFace</b> y <b>MediaPipe (BlazeFace)</b> son alternativas de detección facial de una etapa, <b>no "
            "conversiones directas de MTCNN</b>. Se evalúa sobre WIDER FACE (50 imágenes) con emparejamiento uno a uno por IoU; "
            "los landmarks se dibujan si el detector los da, pero no se evalúan (no hay ground truth de landmarks).")
LABELS = {k: v["label"] for k, v in DETECTORS.items()}
PEN = {"mtcnn": "#f97316", "yolov8n": "#ef4444", "retinaface": "#d946ef", "mediapipe": "#38bdf8"}


def demo_detect(ctx, rec, names, iou):
    factory = ctx.detector_factory or get_detector
    img = read_image_bgr(rec.path)
    out = {"image": img, "rec": rec, "iou": iou, "results": {}}
    for i, n in enumerate(names, 1):
        ctx.check()
        try:
            det = factory(n)
            det.detect(img)                                  # calentamiento (no medido)
            t = time.perf_counter_ns()
            dets = det.detect(img)
            ms = (time.perf_counter_ns() - t) / 1e6
            m = match_detections([d.bbox_xyxy for d in dets], [d.confidence if d.confidence is not None else 1.0 for d in dets],
                                 rec.valid_boxes, rec.ignore_boxes, iou)
            out["results"][n] = {"dets": dets, "match": m, "ms": ms}
        except BackendUnavailable as exc:
            out["results"][n] = {"error": f"Detector no disponible: {exc}"}
        except Exception as exc:  # noqa: BLE001
            out["results"][n] = {"error": f"Error de inferencia: {type(exc).__name__}: {exc}"}
        ctx.progress(i, len(names), f"{LABELS.get(n, n)} procesado")
    return out


def render_panel(img_bgr, rec, name, r, opts) -> QPixmap:
    rgb = np.ascontiguousarray(img_bgr[:, :, ::-1])
    h, w = rgb.shape[:2]
    qi = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
    p = QPainter(qi)
    lw = max(2, w // 300)
    if opts["gt"]:
        p.setPen(QPen(QColor("#22c55e"), lw))
        for b in rec.valid_boxes:
            p.drawRect(QRectF(b[0], b[1], b[2] - b[0], b[3] - b[1]))
        p.setPen(QPen(QColor("#9ca3af"), lw, Qt.DashLine))
        for b in rec.ignore_boxes:
            p.drawRect(QRectF(b[0], b[1], b[2] - b[0], b[3] - b[1]))
    if opts["pred"] and "dets" in r:
        col = QColor(PEN.get(name, "#ef4444"))
        font = QFont()
        font.setPixelSize(max(11, w // 70))
        p.setFont(font)
        for i, d in enumerate(r["dets"]):
            x1, y1, x2, y2 = d.bbox_xyxy
            p.setPen(QPen(col, lw))
            p.drawRect(QRectF(x1, y1, x2 - x1, y2 - y1))
            label = " ".join(s for s in (f"#{i}" if opts["ids"] else "", f"{d.confidence:.2f}" if opts["conf"] and d.confidence is not None else "") if s)
            if label:
                p.drawText(QPointF(x1, max(12.0, y1 - 3)), label)
            if opts["lm"] and d.landmarks:
                p.setPen(QPen(QColor("#facc15"), lw + 1))
                for (lx, ly) in d.landmarks.values():
                    p.drawPoint(QPointF(lx, ly))
    p.end()
    return QPixmap.fromImage(qi)


class DetectionPage(ModulePage):
    def __init__(self, services, parent=None):
        super().__init__(services, "04 · Comparación de detectores faciales", ACADEMIC, parent=parent)
        self.last = None
        demo = QWidget()
        h = QHBoxLayout(demo)
        left = QVBoxLayout()
        self.cat, self.img = QComboBox(), QComboBox()
        self.cat.currentIndexChanged.connect(self._fill_images)
        self.img.currentIndexChanged.connect(self._preview)
        gb = QGroupBox("Detectores")
        gl = QVBoxLayout(gb)
        self.dchecks = {k: QCheckBox(LABELS[k]) for k in DETECTORS}
        for c in self.dchecks.values():
            c.setChecked(True)
            gl.addWidget(c)
        ob = QGroupBox("Capas visibles")
        ol = QVBoxLayout(ob)
        self.opt = {k: QCheckBox(t) for k, t in (("gt", "Ground truth (verde)"), ("pred", "Predicciones"), ("lm", "Landmarks"),
                                                 ("conf", "Confianza"), ("ids", "Identificadores"))}
        for k, c in self.opt.items():
            c.setChecked(k in ("gt", "pred", "conf"))
            c.toggled.connect(self.redraw)
            ol.addWidget(c)
        self.form = ParamForm([{"key": "iou", "label": "IoU mínimo", "kind": "float", "default": 0.5, "min": 0.05, "max": 0.95}])
        self.run_btn = QPushButton("Ejecutar comparación")
        self.run_btn.clicked.connect(self.run_demo)
        self.run_panel.bind_buttons(self.run_btn)
        for w in (QLabel("Categoría"), self.cat, QLabel("Fotografía"), self.img, gb, ob, self.form, self.run_btn):
            left.addWidget(w)
        left.addStretch(1)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(300)
        h.addWidget(scrollable(lw))
        right = QVBoxLayout()
        self.msg = QLabel("Rueda del ratón: ampliar · arrastrar: desplazar.")
        self.msg.setObjectName("hint")
        self.msg.setWordWrap(True)
        right.addWidget(self.msg)
        grid = QGridLayout()
        self.panels, self.stats = {}, {}
        for i, k in enumerate(DETECTORS):
            z, s = ZoomImageView(), QLabel(LABELS[k])
            s.setWordWrap(True)
            self.panels[k], self.stats[k] = z, s
            grid.addWidget(s, (i // 2) * 2, i % 2)
            grid.addWidget(z, (i // 2) * 2 + 1, i % 2)
        right.addLayout(grid, 1)
        rw = QWidget()
        rw.setLayout(right)
        h.addWidget(rw, 1)
        self.tabs.addTab(demo, "Demostración (mosaico)")
        arch = QWidget()
        al = QVBoxLayout(arch)
        self.arch = MplCanvas(9, 6)
        draw_detector_architectures(self.arch.fig)
        al.addWidget(self.arch)
        self.tabs.addTab(arch, "Comparación arquitectónica")
        specs = [{"key": k, "label": LABELS[k], "kind": "bool", "default": True} for k in DETECTORS]
        specs.append({"key": "iou_thr", "label": "IoU mínimo", "kind": "float", "default": 0.5, "min": 0.05, "max": 0.95})
        self.add_batch_tab("Experimento (50 imágenes)", specs, self._batch,
                           "Las anotaciones inválidas son regiones ignoradas (no cuentan como falsos positivos). "
                           "FPS = rendimiento estimado en este equipo. AP50 es de clase única; no es mAP multiclase.")
        self.finalize_tabs()

    def _batch(self, ctx, v):
        v = dict(v)
        cfg = {"detectors": [k for k in DETECTORS if v.pop(k)], "iou_thr": v["iou_thr"]}
        return e4.run(ctx, self.services.dataset_path("wider_face"), cfg)

    def refresh(self) -> None:
        ds = self.services.dataset("wider_face")
        cats = ["Todas"] + sorted({i.category for i in ds.images})
        self.cat.blockSignals(True)
        self.cat.clear()
        self.cat.addItems(cats)
        self.cat.blockSignals(False)
        self._fill_images()

    def _images(self):
        c = self.cat.currentText()
        return [i for i in self.services.dataset("wider_face").images if c in ("Todas", "") or i.category == c]

    def _fill_images(self) -> None:
        self.img.blockSignals(True)
        self.img.clear()
        self.img.addItems([i.path.name for i in self._images()])
        self.img.blockSignals(False)
        self._preview()

    def current(self):
        n = self.img.currentText()
        return next((i for i in self._images() if i.path.name == n), None)

    def _preview(self) -> None:
        rec = self.current()
        if rec is None:
            return
        try:
            img = read_image_bgr(rec.path)
        except ValueError:
            return
        for k, z in self.panels.items():
            z.set_pixmap(render_panel(img, rec, k, {}, {**self.opts(), "pred": False}))
            self.stats[k].setText(f"{LABELS[k]} · sin ejecutar")

    def opts(self) -> dict:
        return {k: c.isChecked() for k, c in self.opt.items()}

    def run_demo(self) -> None:
        rec = self.current()
        names = [k for k, c in self.dchecks.items() if c.isChecked()]
        if rec is None or not names:
            self.msg.setText("Seleccione una fotografía (dataset WIDER FACE) y al menos un detector.")
            return
        iou = self.form.values()["iou"]
        self.run_panel.launch(lambda ctx: demo_detect(ctx, rec, names, iou))

    def _show(self, res) -> None:
        if not isinstance(res, dict) or "results" not in res:
            return
        self.last = res
        self.redraw()

    def redraw(self) -> None:
        if not self.last:
            if self.current():
                self._preview()
            return
        res, rec, o = self.last, self.last["rec"], self.opts()
        for k, z in self.panels.items():
            r = res["results"].get(k)
            if r is None:
                continue
            if "error" in r:
                self.stats[k].setText(f"{LABELS[k]}: {r['error']}")
                z.set_pixmap(render_panel(res["image"], rec, k, {}, {**o, "pred": False}))
                continue
            m = r["match"]
            ious = [x[2] for x in m["matches"]]
            self.stats[k].setText(f"{LABELS[k]} · {len(r['dets'])} rostros · TP {m['tp']} · FP {m['fp']} · FN {m['fn']} · "
                                  f"IoU medio {np.mean(ious):.2f} · {r['ms']:.0f} ms" if ious else
                                  f"{LABELS[k]} · {len(r['dets'])} rostros · TP {m['tp']} · FP {m['fp']} · FN {m['fn']} · IoU medio — · {r['ms']:.0f} ms")
            z.set_pixmap(render_panel(res["image"], rec, k, r, o))
