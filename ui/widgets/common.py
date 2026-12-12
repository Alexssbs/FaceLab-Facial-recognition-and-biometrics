"""Widgets reutilizables: imágenes, gráficas, tablas, tarjetas KPI, formularios y panel de ejecución."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QPointF, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
                               QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel,
                               QLineEdit, QMessageBox, QProgressBar, QPushButton, QSpinBox, QTableWidget,
                               QTableWidgetItem, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ui.workers.task_thread import TaskThread


def ndarray_to_pixmap(rgb: np.ndarray) -> QPixmap:
    a = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = a.shape[:2]
    return QPixmap.fromImage(QImage(a.data, w, h, 3 * w, QImage.Format_RGB888).copy())


def set_state(w: QWidget, state: str | None) -> None:
    w.setProperty("state", state or "")
    w.style().unpolish(w)
    w.style().polish(w)


class ImageView(QLabel):
    """Muestra una imagen conservando la relación de aspecto."""

    def __init__(self, placeholder: str = "Sin imagen", min_size: int = 160, parent=None):
        super().__init__(placeholder, parent)
        self.setObjectName("imageView")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(min_size, min_size)
        self._pix: QPixmap | None = None
        self._placeholder = placeholder

    def set_path(self, path: str | Path | None) -> None:
        pm = QPixmap(str(path)) if path else QPixmap()
        self.set_pixmap(pm if not pm.isNull() else None)

    def set_array(self, rgb: np.ndarray | None) -> None:
        self.set_pixmap(None if rgb is None else ndarray_to_pixmap(rgb))

    def set_pixmap(self, pm: QPixmap | None) -> None:
        self._pix = pm
        if pm is None:
            self.setPixmap(QPixmap())
            self.setText(self._placeholder)
        else:
            self.setText("")
            self._rescale()

    def _rescale(self) -> None:
        if self._pix is not None and self.width() > 4:
            self.setPixmap(self._pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._rescale()


class ZoomImageView(QGraphicsView):
    """Imagen con zoom (rueda del ratón) y desplazamiento, para inspeccionar rostros pequeños."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._item: QGraphicsPixmapItem | None = None
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setMinimumSize(220, 180)
        self.setStyleSheet("background:#0a1020;border:1px solid #1f2a44;border-radius:8px;")
        self.scale_factor = 1.0

    def set_pixmap(self, pm: QPixmap | None) -> None:
        self._scene.clear()
        self._item = None
        if pm is not None:
            self._item = self._scene.addPixmap(pm)
            self._scene.setSceneRect(self._item.boundingRect())
            self.fit()

    def fit(self) -> None:
        if self._item is not None:
            self.resetTransform()
            self.fitInView(self._item, Qt.KeepAspectRatio)
            self.scale_factor = self.transform().m11()

    def wheelEvent(self, e) -> None:  # noqa: N802
        f = 1.25 if e.angleDelta().y() > 0 else 0.8
        self.scale(f, f)
        self.scale_factor *= f

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        if self._item is not None and abs(self.scale_factor - self.transform().m11()) < 1e-6:
            self.fit()


class MplCanvas(FigureCanvasQTAgg):
    def __init__(self, width: float = 5.5, height: float = 3.4, parent=None):
        self.fig = Figure(figsize=(width, height), dpi=100, facecolor="white", layout="constrained")
        super().__init__(self.fig)
        self.setParent(parent)
        # alto en píxeles = pulgadas × dpi (100): la tipografía conserva la proporción prevista
        self.setMinimumHeight(int(height * 100))
        self.setMinimumWidth(int(width * 70))

    def clear(self):
        self.fig.clear()
        return self.fig.add_subplot(111)


class KpiCard(QFrame):
    def __init__(self, title: str, value: str = "—", parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(2)
        self.t = QLabel(title)
        self.t.setObjectName("kpiTitle")
        self.v = QLabel(value)
        self.v.setObjectName("kpiValue")
        lay.addWidget(self.t)
        lay.addWidget(self.v)

    def set_value(self, text: str, state: str | None = None) -> None:
        self.v.setText(text)
        set_state(self.v, state)


class Badge(QLabel):
    COLORS = {"completed": ("ok", "Completada"), "partial": ("warn", "Parcial"),
              "cancelled": ("warn", "Cancelada"), "failed": ("bad", "Fallida"), "running": ("warn", "En curso")}

    def __init__(self, text: str = "", state: str | None = None, parent=None):
        super().__init__(text, parent)
        self.setObjectName("badge")
        set_state(self, state)

    def set_status(self, status: str) -> None:
        st, txt = self.COLORS.get(status, ("warn", status))
        self.setText(txt)
        set_state(self, st)


class DataTable(QTableWidget):
    """Tabla ordenable y desplazable a partir de una lista de diccionarios."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlternatingRowColors(True)
        self.setSortingEnabled(True)
        self.setEditTriggers(QTableWidget.NoEditTriggers)
        self.setSelectionBehavior(QTableWidget.SelectRows)
        self.horizontalHeader().setStretchLastSection(True)
        self.verticalHeader().setVisible(False)

    def set_rows(self, rows: list[dict], max_rows: int = 5000, columns: list[str] | None = None) -> None:
        self.setSortingEnabled(False)
        rows = rows[:max_rows]
        cols = columns or list(dict.fromkeys(k for r in rows for k in r))
        self.clear()
        self.setColumnCount(len(cols))
        self.setRowCount(len(rows))
        self.setHorizontalHeaderLabels(cols)
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                v = r.get(c, "")
                it = QTableWidgetItem()
                if isinstance(v, bool) or v is None or isinstance(v, (list, dict)):
                    it.setText("" if v is None else str(v))
                elif isinstance(v, (int, float)):
                    it.setData(Qt.DisplayRole, round(v, 5) if isinstance(v, float) else v)
                else:
                    try:
                        it.setData(Qt.DisplayRole, float(v) if "." in str(v) or "e" in str(v).lower() else int(v))
                    except (ValueError, TypeError):
                        it.setText(str(v))
                self.setItem(i, j, it)
        self.setSortingEnabled(True)
        self.resizeColumnsToContents()


# ------------------------------------------------------------------ formularios
class ParamForm(QWidget):
    """Formulario generado a partir de especificaciones: dicts con key, label, kind, default, ..."""

    def __init__(self, specs: list[dict], parent=None):
        super().__init__(parent)
        self.specs, self.w = specs, {}
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        for s in specs:
            k = s["kind"]
            if k == "choice":
                w = QComboBox()
                w.addItems([str(c) for c in s["choices"]])
                w.setCurrentText(str(s.get("default", s["choices"][0])))
            elif k == "int":
                w = QSpinBox()
                w.setRange(s.get("min", 0), s.get("max", 100000))
                w.setValue(s.get("default", 0))
            elif k == "float":
                w = QDoubleSpinBox()
                w.setDecimals(s.get("decimals", 3))
                w.setRange(s.get("min", 0.0), s.get("max", 1e6))
                w.setSingleStep(s.get("step", 0.05))
                w.setValue(s.get("default", 0.0))
            elif k == "bool":
                w = QCheckBox()
                w.setChecked(bool(s.get("default", False)))
            else:
                w = QLineEdit(str(s.get("default", "")))
            if s.get("tip"):
                w.setToolTip(s["tip"])
            self.w[s["key"]] = w
            form.addRow(s["label"], w)

    def values(self) -> dict:
        out = {}
        for s in self.specs:
            w, k = self.w[s["key"]], s["kind"]
            if k == "choice":
                out[s["key"]] = w.currentText()
            elif k in ("int", "float"):
                out[s["key"]] = w.value()
            elif k == "bool":
                out[s["key"]] = w.isChecked()
            else:
                t = w.text().strip()
                out[s["key"]] = [int(x) for x in t.replace(";", ",").split(",") if x.strip()] \
                    if s.get("as") == "int_list" else t
        return out


class RunPanel(QWidget):
    """Barra de progreso + cancelar. Lanza tareas en un QThread y entrega el resultado por señal."""
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, services, parent=None):
        super().__init__(parent)
        self.services, self.thread, self._buttons = services, None, []
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.label = QLabel("Listo")
        self.label.setObjectName("hint")
        self.cancel_btn = QPushButton("Cancelar")
        self.cancel_btn.setObjectName("danger")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel)
        lay.addWidget(self.bar, 3)
        lay.addWidget(self.label, 3)
        lay.addWidget(self.cancel_btn)

    def bind_buttons(self, *btns: QPushButton) -> None:
        """Botones que se deshabilitan mientras corre una tarea (acumulativo)."""
        self._buttons += [b for b in btns if b not in self._buttons]

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.isRunning()

    def launch(self, fn: Callable) -> bool:
        if self.running:
            return False
        self.thread = TaskThread(fn, self.services, self)
        self.thread.progress.connect(self._on_progress)
        self.thread.done.connect(self._on_done)
        self.thread.failed.connect(self._on_failed)
        self.bar.setRange(0, 0)           # indeterminada hasta recibir el primer progreso
        self.label.setText("Procesando…")
        self.cancel_btn.setEnabled(True)
        for b in self._buttons:
            b.setEnabled(False)
        self.thread.start()
        return True

    def cancel(self) -> None:
        if self.running:
            self.thread.cancel()
            self.label.setText("Cancelando…")

    def _on_progress(self, d: int, t: int, msg: str) -> None:
        if t > 0:
            self.bar.setRange(0, t)
            self.bar.setValue(d)
        self.label.setText(msg)

    def _restore(self) -> None:
        self.cancel_btn.setEnabled(False)
        for b in self._buttons:
            b.setEnabled(True)
        if self.bar.maximum() == 0:
            self.bar.setRange(0, 100)
        self.thread.wait(2000)

    def _on_done(self, result) -> None:
        self._restore()
        self.label.setText("Terminado")
        self.finished.emit(result)

    def _on_failed(self, msg: str) -> None:
        self._restore()
        self.bar.setValue(0)
        self.label.setText("Error")
        self.failed.emit(msg)
        QMessageBox.warning(self, "No se pudo completar la tarea", msg)

    def shutdown(self) -> None:
        if self.running:
            self.thread.cancel()
            self.thread.wait(5000)


# ------------------------------------------------------------------ resultados
def flatten(d, prefix: str = "") -> list[tuple[str, str]]:
    out = []
    if isinstance(d, dict):
        for k, v in d.items():
            out += flatten(v, f"{prefix}{k}." if isinstance(v, dict) else f"{prefix}{k}")
    else:
        out.append((prefix.rstrip("."), f"{d:.4f}" if isinstance(d, float) else str(d)))
    return out


def read_csv_rows(path: Path, limit: int = 5000) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return [r for _, r in zip(range(limit), csv.DictReader(fh))]


class ResultView(QWidget):
    """Visor de una ejecución: resumen, tabla, figuras, configuración y errores."""

    def __init__(self, services, parent=None):
        super().__init__(parent)
        self.services, self.path = services, None
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.title = QLabel("Sin ejecución seleccionada")
        self.title.setObjectName("subtitle")
        self.badge = Badge()
        self.mock = QLabel("")
        self.mock.setObjectName("badge")
        set_state(self.mock, "bad")
        open_btn = QPushButton("Abrir carpeta")
        open_btn.setObjectName("secondary")
        open_btn.clicked.connect(self.open_folder)
        exp_btn = QPushButton("Exportar evidencias (ZIP)")
        exp_btn.setObjectName("secondary")
        exp_btn.clicked.connect(self.export_zip)
        file_btn = QPushButton("Exportar archivo…")
        file_btn.setObjectName("secondary")
        file_btn.clicked.connect(self.export_file)
        for w in (self.title, self.badge, self.mock):
            top.addWidget(w)
        top.addStretch(1)
        for w in (open_btn, file_btn, exp_btn):
            top.addWidget(w)
        lay.addLayout(top)
        self.tabs = QTabWidget()
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Indicador", "Valor"])
        self.tree.setColumnWidth(0, 360)
        self.table, self.errors = DataTable(), DataTable()
        self.config_view = QTreeWidget()
        self.config_view.setHeaderLabels(["Parámetro", "Valor"])
        self.config_view.setColumnWidth(0, 300)
        fig_w = QWidget()
        fl = QVBoxLayout(fig_w)
        self.fig_combo = QComboBox()
        self.fig_combo.currentIndexChanged.connect(self._show_figure)
        self.fig_view = ImageView("Esta ejecución no generó figuras", min_size=260)
        fl.addWidget(self.fig_combo)
        fl.addWidget(self.fig_view, 1)
        for w, n in ((self.tree, "Resumen"), (self.table, "Tabla de resultados"), (fig_w, "Figuras"),
                     (self.config_view, "Configuración"), (self.errors, "Errores y excluidas")):
            self.tabs.addTab(w, n)
        lay.addWidget(self.tabs, 1)
        self._figs: list[Path] = []

    def _fill_tree(self, tree: QTreeWidget, data) -> None:
        tree.clear()
        for k, v in flatten(data):
            tree.addTopLevelItem(QTreeWidgetItem([k, v]))

    def show_run(self, path: str | Path) -> None:
        p = Path(path)
        self.path = p

        def load(n):
            try:
                return json.loads((p / n).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return {}
        summary, cfg, status = load("summary.json"), load("config.json"), load("status.json")
        self.title.setText(f"Ejecución {p.name}")
        self.badge.set_status(status.get("status", "desconocido"))
        self.mock.setText("DATOS DE PRUEBA (mock)" if summary.get("datos_de_prueba_mock") else "")
        self._fill_tree(self.tree, summary or {"info": "Sin resumen (la ejecución puede estar en curso)"})
        self._fill_tree(self.config_view, cfg)
        self.table.set_rows(read_csv_rows(p / "results.csv"))
        self.errors.set_rows(read_csv_rows(p / "errors.csv"))
        self._figs = sorted((p / "figures").glob("*.png")) if (p / "figures").is_dir() else []
        self.fig_combo.blockSignals(True)
        self.fig_combo.clear()
        self.fig_combo.addItems([f.stem for f in self._figs])
        self.fig_combo.blockSignals(False)
        self._show_figure()

    def _show_figure(self) -> None:
        i = self.fig_combo.currentIndex()
        self.fig_view.set_path(self._figs[i] if 0 <= i < len(self._figs) else None)

    def open_folder(self) -> None:
        if self.path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path)))

    def export_zip(self) -> None:
        if not self.path:
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Exportar evidencias", f"{self.path.name}.zip", "ZIP (*.zip)")
        if dest:
            self.services.results.export_zip([self.path], Path(dest))

    def export_file(self) -> None:
        if not self.path:
            return
        src, _ = QFileDialog.getOpenFileName(self, "Archivo a exportar", str(self.path))
        if src:
            dest, _ = QFileDialog.getSaveFileName(self, "Guardar copia", Path(src).name)
            if dest:
                import shutil
                shutil.copy2(src, dest)
