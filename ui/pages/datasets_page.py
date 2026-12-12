"""Gestor de datasets: raíz configurable, galería con filtros, validación, pares y tripletas."""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from services.metrics_engine import sanitize
from services.sampling import make_pairs, make_triplets
from ui.services import DATASET_TITLES
from ui.widgets.common import DataTable, ImageView, RunPanel

MAX_THUMBS = 400


def normalize(key: str, ds) -> list[dict]:
    if key == "wider_face":
        return [{"id": i.path.stem, "path": i.path, "group": i.category,
                 "info": f"{i.width}×{i.height} · {len(i.valid_boxes)} rostros válidos · {len(i.ignore_boxes)} ignorados"} for i in ds.images]
    return [{"id": r.image_id, "path": r.path, "group": r.label, "info": f"clase/identidad: {r.label}"} for r in ds.records]


class DatasetTab(QWidget):
    def __init__(self, services, key: str):
        super().__init__()
        self.services, self.key, self.items = services, key, []
        lay = QHBoxLayout(self)
        left = QVBoxLayout()
        self.filter = QComboBox()
        self.filter.currentIndexChanged.connect(self._fill)
        self.count = QLabel("")
        self.count.setObjectName("hint")
        self.list = QListWidget()
        self.list.setViewMode(QListWidget.IconMode)
        self.list.setIconSize(QSize(88, 88))
        self.list.setResizeMode(QListWidget.Adjust)
        self.list.setMovement(QListWidget.Static)
        self.list.setSpacing(6)
        self.list.currentItemChanged.connect(self._select)
        rnd = QPushButton("Imagen aleatoria")
        rnd.setObjectName("secondary")
        rnd.clicked.connect(self.random_pick)
        for w in (QLabel("Filtrar por " + {"lfw": "identidad", "wider_face": "categoría"}.get(key, "clase")), self.filter, self.count, self.list, rnd):
            left.addWidget(w)
        lay.addLayout(left, 2)
        right = QVBoxLayout()
        self.preview = ImageView("Seleccione una imagen", 260)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        right.addWidget(self.preview, 1)
        right.addWidget(self.info)
        if key == "lfw":
            row = QHBoxLayout()
            self.npos, self.nneg, self.seed = QSpinBox(), QSpinBox(), QSpinBox()
            for s, v in ((self.npos, 200), (self.nneg, 200)):
                s.setRange(1, 5000)
                s.setValue(v)
            self.seed.setRange(0, 10**9)
            self.seed.setValue(42)
            b1, b2 = QPushButton("Generar pares"), QPushButton("Generar tripletas")
            b1.clicked.connect(self.gen_pairs)
            b2.clicked.connect(self.gen_triplets)
            for w in (QLabel("Positivos"), self.npos, QLabel("Negativos"), self.nneg, QLabel("Semilla"), self.seed, b1, b2):
                row.addWidget(w)
            right.addLayout(row)
            self.gen = DataTable()
            self.gen.setMinimumHeight(120)
            exp = QPushButton("Exportar tabla generada (CSV)")
            exp.setObjectName("secondary")
            exp.clicked.connect(self.export_gen)
            right.addWidget(self.gen)
            right.addWidget(exp)
        self.val = DataTable()
        self.val.setMinimumHeight(110)
        right.addWidget(QLabel("Validación"))
        right.addWidget(self.val)
        lay.addLayout(right, 3)
        self._gen_rows = []

    def reload(self) -> None:
        ds = self.services.dataset(self.key)
        self.items = normalize(self.key, ds)
        groups = sorted({i["group"] for i in self.items})
        self.filter.blockSignals(True)
        self.filter.clear()
        self.filter.addItems(["Todas"] + groups)
        self.filter.blockSignals(False)
        self._fill()
        self.show_report(ds.report.to_dict())

    def show_report(self, rep: dict) -> None:
        rows = [{"Tipo": "Error", "Mensaje": m} for m in rep["errors"]] + [{"Tipo": "Advertencia", "Mensaje": m} for m in rep["warnings"]] + \
               [{"Tipo": "Nota", "Mensaje": m} for m in rep["notes"]] + [{"Tipo": "Conteo", "Mensaje": json.dumps(sanitize(rep["counts"]), ensure_ascii=False)}]
        self.val.set_rows(rows)

    def _fill(self) -> None:
        g = self.filter.currentText()
        sel = [i for i in self.items if g in ("Todas", "") or i["group"] == g]
        self.list.clear()
        for i in sel[:MAX_THUMBS]:
            it = QListWidgetItem(i["id"])
            pm = QPixmap(str(i["path"]))
            if not pm.isNull():
                it.setIcon(QIcon(pm.scaled(88, 88, Qt.KeepAspectRatio, Qt.SmoothTransformation)))
            it.setData(Qt.UserRole, i)
            self.list.addItem(it)
        self.count.setText(f"{len(sel)} imágenes" + (f" (se muestran las primeras {MAX_THUMBS})" if len(sel) > MAX_THUMBS else ""))

    def _select(self, cur, _prev=None) -> None:
        if cur is None:
            return
        i = cur.data(Qt.UserRole)
        self.preview.set_path(i["path"])
        self.info.setText(f"{i['id']} · {i['info']}\n{i['path']}")

    def random_pick(self) -> None:
        if self.list.count():
            self.list.setCurrentRow(random.randrange(self.list.count()))

    def gen_pairs(self) -> None:
        recs = self.services.dataset("lfw").records
        self._gen_rows = [{"imagen_a": a.image_id, "imagen_b": b.image_id, "identidad_a": a.identity, "identidad_b": b.identity,
                           "etiqueta": "misma identidad" if y else "distinta"} for a, b, y in
                          make_pairs(recs, self.npos.value(), self.nneg.value(), self.seed.value())]
        self.gen.set_rows(self._gen_rows)

    def gen_triplets(self) -> None:
        recs = self.services.dataset("lfw").records
        self._gen_rows = [{"anchor": a.image_id, "positive": p.image_id, "negative": n.image_id, "identidad_A": a.identity, "identidad_B": n.identity}
                          for a, p, n in make_triplets(recs, self.npos.value(), self.seed.value())]
        self.gen.set_rows(self._gen_rows)

    def export_gen(self) -> None:
        if not self._gen_rows:
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Exportar", "tabla.csv", "CSV (*.csv)")
        if dest:
            with open(dest, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(self._gen_rows[0]))
                w.writeheader()
                w.writerows(self._gen_rows)


class DatasetsPage(QWidget):
    def __init__(self, services, on_changed=lambda: None, parent=None):
        super().__init__(parent)
        self.services, self.on_changed = services, on_changed
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 10)
        t = QLabel("Datasets")
        t.setObjectName("title")
        sub = QLabel("Las imágenes ya están descargadas: FaceLab solo las lee del disco (no necesita Internet para ello). No se modifican los archivos originales.")
        sub.setObjectName("subtitle")
        sub.setWordWrap(True)
        row = QHBoxLayout()
        self.root = QLineEdit(str(services.datasets_root))
        browse, apply_, val = QPushButton("Examinar…"), QPushButton("Aplicar"), QPushButton("Validar todo (incluye imágenes)")
        browse.setObjectName("secondary")
        val.setObjectName("secondary")
        browse.clicked.connect(self.browse)
        apply_.clicked.connect(self.apply)
        val.clicked.connect(self.validate)
        for w in (QLabel("Carpeta raíz"), self.root, browse, apply_, val):
            row.addWidget(w)
        self.run_panel = RunPanel(services)
        self.run_panel.bind_buttons(val)
        self.run_panel.finished.connect(self._validated)
        self.tabs = QTabWidget()
        self.dtabs = {k: DatasetTab(services, k) for k in DATASET_TITLES}
        for k, w in self.dtabs.items():
            self.tabs.addTab(w, DATASET_TITLES[k])
        self.summary = DataTable()
        self.summary.setMinimumHeight(110)
        exp = QPushButton("Exportar resumen de validación (JSON)")
        exp.setObjectName("secondary")
        exp.clicked.connect(self.export)
        self._reports = []
        for w in (t, sub):
            lay.addWidget(w)
        lay.addLayout(row)
        lay.addWidget(self.tabs, 1)
        lay.addWidget(QLabel("Resumen de validación"))
        lay.addWidget(self.summary)
        lay.addWidget(exp)
        lay.addWidget(self.run_panel)

    def refresh(self) -> None:
        self.root.setText(str(self.services.datasets_root))
        for w in self.dtabs.values():
            w.reload()

    def browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Carpeta que contiene lfw, wider_face, celeba_spoof y deepface", self.root.text())
        if d:
            self.root.setText(d)
            self.apply()

    def apply(self) -> None:
        self.services.set_datasets_root(self.root.text().strip())
        self.refresh()
        self.on_changed()

    def validate(self) -> None:
        self.run_panel.launch(lambda ctx: {"validation": self.services.validate_all(check_images=True)})

    def _validated(self, res) -> None:
        if not isinstance(res, dict) or "validation" not in res:
            return
        self._reports = res["validation"]
        self.summary.set_rows([{"Dataset": DATASET_TITLES[r["dataset"]], "Estado": "OK" if r["ok"] else "ERROR", "Errores": len(r["errors"]),
                                "Advertencias": len(r["warnings"]), "Conteos": json.dumps(sanitize(r["counts"]), ensure_ascii=False)}
                               for r in self._reports])
        for r in self._reports:
            if r["counts"]:
                self.dtabs[r["dataset"]].show_report(r)
        out = self.services.root / "outputs" / "dataset_validation.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(sanitize({"ok": all(r["ok"] for r in self._reports), "datasets": self._reports}), ensure_ascii=False, indent=2), encoding="utf-8")
        self.on_changed()

    def export(self) -> None:
        if not self._reports:
            self.validate()
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Exportar", "validacion_datasets.json", "JSON (*.json)")
        if dest:
            Path(dest).write_text(json.dumps(sanitize({"datasets": self._reports}), ensure_ascii=False, indent=2), encoding="utf-8")
