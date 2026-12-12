"""Página base de módulo: descripción académica, pestañas, panel de ejecución y visor de resultados."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QScrollArea, QTabWidget,
                               QVBoxLayout, QWidget)

from ui.widgets.common import ParamForm, ResultView, RunPanel


def scrollable(widget: QWidget) -> QScrollArea:
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setFrameShape(QScrollArea.NoFrame)
    sa.setWidget(widget)
    return sa


class ModulePage(QWidget):
    def __init__(self, services, title: str, academic: str, results_label: str = "Resultados", parent=None):
        super().__init__(parent)
        self.services = services
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 10)
        t = QLabel(title)
        t.setObjectName("title")
        ac = QLabel(academic)
        ac.setObjectName("academic")
        ac.setWordWrap(True)
        ac.setTextFormat(Qt.RichText)
        ac.setOpenExternalLinks(True)
        lay.addWidget(t)
        lay.addWidget(ac)
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)
        self.run_panel = RunPanel(services)
        if hasattr(self, "_show"):        # las páginas con demostración definen _show(resultado)
            self.run_panel.finished.connect(self._show)
        lay.addWidget(self.run_panel)
        self.result_view = ResultView(services)
        self.results_tab_index = None
        self._results_label = results_label
        self.batch_forms, self.batch_buttons = {}, {}

    def finalize_tabs(self) -> None:
        self.results_tab_index = self.tabs.addTab(self.result_view, self._results_label)

    def refresh(self) -> None:
        """Recarga datos dependientes de los datasets (se llama al navegar a la página)."""

    def add_batch_tab(self, name: str, specs: list[dict], runner, note: str = "") -> QWidget:
        """runner(ctx, values) -> RunHandle. Muestra el resultado en la pestaña de resultados."""
        w = QWidget()
        lay = QHBoxLayout(w)
        box = QGroupBox("Configuración del experimento")
        bl = QVBoxLayout(box)
        form = ParamForm(specs)
        bl.addWidget(form)
        if note:
            n = QLabel(note)
            n.setObjectName("hint")
            n.setWordWrap(True)
            bl.addWidget(n)
        run = QPushButton("Ejecutar experimento")
        bl.addWidget(run)
        bl.addStretch(1)
        box.setMaximumWidth(430)
        lay.addWidget(box)
        info = QLabel("Al terminar, los resultados se guardan automáticamente (CSV, JSON y figuras PNG/SVG) y se "
                      "muestran en la pestaña de resultados. Puede cancelar en cualquier momento: se conservan los "
                      "resultados parciales.")
        info.setObjectName("hint")
        info.setWordWrap(True)
        lay.addWidget(info, 1)
        self.run_panel.bind_buttons(run)
        self.batch_forms[name], self.batch_buttons[name] = form, run

        def go():
            vals = form.values()
            self.run_panel.launch(lambda ctx: runner(ctx, vals))
        run.clicked.connect(go)
        self.tabs.addTab(w, name)
        self._connect_results()
        return w

    def _connect_results(self) -> None:
        if getattr(self, "_conn", False):
            return
        self._conn = True
        self.run_panel.finished.connect(self._on_batch_done)

    def _on_batch_done(self, result) -> None:
        h = getattr(result, "path", None)
        if h is None or not hasattr(result, "run_id"):
            return                      # resultado de una demostración (la página lo gestiona)
        self.result_view.show_run(h)
        if self.results_tab_index is not None:
            self.tabs.setCurrentIndex(self.results_tab_index)
        st = (h / "status.json").read_text(encoding="utf-8") if (h / "status.json").is_file() else ""
        if '"failed"' in st:
            QMessageBox.warning(self, "Ejecución fallida", "La ejecución terminó con error. Revise la pestaña "
                                                           "«Errores y excluidas» y el resumen.")
