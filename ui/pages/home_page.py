"""Inicio: dashboard con datos dinámicos de los archivos locales."""
from __future__ import annotations

import importlib.metadata as md
from pathlib import Path

from PySide6.QtWidgets import (QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget)

from core.model_manager import DETECTORS, MODELS, deepface_home
from services.system_info import get_info
from ui.pages.base import scrollable
from ui.services import DATASET_TITLES
from ui.widgets.common import DataTable, KpiCard, RunPanel

MODULE_NAMES = {"verification": "01 Verificación", "architectures": "02 DeepFace/FaceNet", "performance": "03 Rendimiento",
                "detection": "04 Detectores", "access_simulation": "05 Acceso", "antispoofing": "05 Anti-spoofing",
                "deepfake": "05 Deepfakes"}


def check_models(ctx):
    """Carga cada modelo/detector (puede DESCARGAR pesos la primera vez). Devuelve filas de estado."""
    rows, mm = [], ctx.extractor.models
    items = [(m, "mtcnn") for m in MODELS] + [("Facenet", d) for d in ("retinaface", "yolov8n")]
    for i, (m, d) in enumerate(items, 1):
        ctx.check()
        try:
            info = mm.ensure_loaded(m, d)
            rows.append({"Componente": f"{m} + {d}", "Estado": "Disponible", "Detalle": f"{info['seconds']}s" + (f" · descargado: {', '.join(info.get('downloaded', []))}" if info.get("downloaded") else "")})
        except Exception as exc:  # noqa: BLE001
            rows.append({"Componente": f"{m} + {d}", "Estado": "No disponible", "Detalle": str(exc)})
        ctx.progress(i, len(items) + 1, f"Comprobando {m}/{d}")
    try:
        from core.face_detector import get_detector
        (ctx.detector_factory or get_detector)("mediapipe")
        rows.append({"Componente": "MediaPipe BlazeFace", "Estado": "Disponible", "Detalle": ""})
    except Exception as exc:  # noqa: BLE001
        rows.append({"Componente": "MediaPipe BlazeFace", "Estado": "No disponible", "Detalle": str(exc)})
    ctx.progress(len(items) + 1, len(items) + 1, "Listo")
    return {"model_rows": rows}


class HomePage(QWidget):
    def __init__(self, services, navigate, parent=None):
        super().__init__(parent)
        self.services, self.navigate = services, navigate
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 14, 18, 10)
        body = QWidget()
        lay = QVBoxLayout(body)
        t = QLabel("FaceLab – Facial Recognition & Biometrics Laboratory")
        t.setObjectName("title")
        d = QLabel("Laboratorio académico (Visión Artificial, Ingeniería de Sistemas): demostraciones y experimentos "
                   "cuantitativos con modelos preentrenados sobre cuatro datasets locales. Actividad 08 · Segunda unidad.")
        d.setObjectName("subtitle")
        d.setWordWrap(True)
        lay.addWidget(t), lay.addWidget(d)
        self.kpis = {k: KpiCard(k) for k in ("Datasets disponibles", "Imágenes encontradas", "Identidades (LFW)", "Rostros anotados (WIDER)")}
        row = QHBoxLayout()
        for c in self.kpis.values():
            row.addWidget(c)
        lay.addLayout(row)
        self.help = QLabel("")
        self.help.setObjectName("academic")
        self.help.setWordWrap(True)
        lay.addWidget(self.help)
        gb = QGroupBox("Estado de los datasets")
        gl = QVBoxLayout(gb)
        self.ds_table = DataTable()
        self.ds_table.setMinimumHeight(150)
        gl.addWidget(self.ds_table)
        lay.addWidget(gb)
        gm = QGroupBox("Estado de los modelos")
        ml = QVBoxLayout(gm)
        self.model_table = DataTable()
        self.model_table.setMinimumHeight(170)
        self.check_btn = QPushButton("Comprobar / cargar modelos")
        self.check_btn.setObjectName("secondary")
        self.check_btn.clicked.connect(self.check)
        self.run_panel = RunPanel(services)
        self.run_panel.bind_buttons(self.check_btn)
        self.run_panel.finished.connect(self._models_done)
        for w in (self.model_table, self.check_btn, self.run_panel):
            ml.addWidget(w)
        lay.addWidget(gm)
        gh = QGroupBox("Equipo")
        hl = QVBoxLayout(gh)
        self.hw = QLabel("")
        self.hw.setWordWrap(True)
        hl.addWidget(self.hw)
        lay.addWidget(gh)
        gr = QGroupBox("Últimos experimentos")
        rl = QVBoxLayout(gr)
        self.runs = DataTable()
        self.runs.setMinimumHeight(150)
        rl.addWidget(self.runs)
        lay.addWidget(gr)
        quick = QGroupBox("Accesos rápidos")
        ql = QGridLayout(quick)
        for i, (name, idx) in enumerate((("01 Verificación facial", 2), ("02 DeepFace y FaceNet", 3), ("03 Rendimiento", 4),
                                         ("04 Detectores faciales", 5), ("05 Seguridad biométrica", 6), ("Resultados", 7))):
            b = QPushButton(name)
            b.setObjectName("secondary")
            b.clicked.connect(lambda _=False, k=idx: self.navigate(k))
            ql.addWidget(b, i // 3, i % 3)
        lay.addWidget(quick)
        lay.addStretch(1)
        outer.addWidget(scrollable(body))

    def refresh(self) -> None:
        reps = self.services.validate_all(check_images=False)
        ok = [r for r in reps if r["ok"] and r["counts"]]
        imgs = sum(r["counts"].get("images", 0) for r in reps)
        lfw = next(r for r in reps if r["dataset"] == "lfw")["counts"].get("identities", 0)
        wf = next(r for r in reps if r["dataset"] == "wider_face")["counts"].get("valid_faces", 0)
        self.kpis["Datasets disponibles"].set_value(f"{len(ok)} / 4", "ok" if len(ok) == 4 else "warn")
        self.kpis["Imágenes encontradas"].set_value(str(imgs))
        self.kpis["Identidades (LFW)"].set_value(str(lfw))
        self.kpis["Rostros anotados (WIDER)"].set_value(str(wf))
        rows = []
        for r in reps:
            state = "Error" if not r["ok"] else ("Advertencia" if r["warnings"] else "Válido")
            det = "; ".join((r["errors"] + r["warnings"] + r["notes"])[:2])
            rows.append({"Dataset": DATASET_TITLES[r["dataset"]], "Estado": state, "Imágenes": r["counts"].get("images", 0), "Detalle": det})
        self.ds_table.set_rows(rows)
        missing = [r for r in reps if not r["counts"]]
        self.help.setVisible(bool(missing))
        if missing:
            self.help.setText("Faltan datasets. Copie la carpeta <b>datasets/</b> (con lfw, wider_face, celeba_spoof y deepface) dentro del "
                              f"proyecto, o indique su ubicación en la página <b>Datasets</b>. Carpeta actual: {self.services.datasets_root}. "
                              "La aplicación funciona igualmente; los módulos que necesiten esos datos mostrarán el aviso correspondiente.")
        mrows = []
        for lib in ("deepface", "onnxruntime", "mediapipe"):
            try:
                mrows.append({"Componente": f"Biblioteca {lib}", "Estado": "Instalada", "Detalle": md.version(lib)})
            except md.PackageNotFoundError:
                mrows.append({"Componente": f"Biblioteca {lib}", "Estado": "No instalada", "Detalle": "ejecute scripts/install_windows.ps1"})
        blaze = Path(self.services.root) / "models" / "blaze_face_short_range.tflite"
        mrows.append({"Componente": "Modelo BlazeFace (.tflite)", "Estado": "Presente" if blaze.is_file() else "Se descargará al usarlo", "Detalle": str(blaze)})
        wdir = deepface_home()
        n = len(list(wdir.glob("*"))) if wdir.is_dir() else 0
        mrows.append({"Componente": "Pesos de DeepFace descargados", "Estado": f"{n} archivos", "Detalle": str(wdir)})
        if not getattr(self, "_checked", None):
            self.model_table.set_rows(mrows)
        info = get_info()
        self.hw.setText(f"CPU: {info['cpu']} ({info.get('cpu_cores')} núcleos) · RAM: {info.get('ram_gb')} GB · Cómputo: {info['compute']} "
                        f"· Python {info['python']} · {info['os']}")
        runs = self.services.results.list_runs()[:6]
        self.runs.set_rows([{"Fecha": r["started_at"], "Módulo": MODULE_NAMES.get(r["module"], r["module"]), "Estado": r["status"], "ID": r["run_id"]} for r in runs])

    def check(self) -> None:
        if QMessageBox.question(self, "Comprobar modelos", "Se cargarán todos los modelos y detectores. La primera vez se DESCARGAN "
                                "los pesos (requiere Internet y puede tardar). ¿Continuar?") == QMessageBox.Yes:
            self.run_panel.launch(check_models)

    def _models_done(self, res) -> None:
        if isinstance(res, dict) and "model_rows" in res:
            self._checked = True
            self.model_table.set_rows(res["model_rows"])
