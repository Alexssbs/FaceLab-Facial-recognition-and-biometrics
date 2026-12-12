"""Centro de resultados: historial persistente de experimentos."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QComboBox, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSplitter, QVBoxLayout, QWidget
from PySide6.QtCore import Qt

from services.results_manager import MODULE_DIRS
from ui.pages.home_page import MODULE_NAMES
from ui.widgets.common import DataTable, ResultView

STATUS_ES = {"completed": "Completada", "partial": "Parcial", "cancelled": "Cancelada", "failed": "Fallida", "running": "En curso"}


class ResultsPage(QWidget):
    def __init__(self, services, parent=None):
        super().__init__(parent)
        self.services, self._runs = services, {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 10)
        t = QLabel("Centro de resultados")
        t.setObjectName("title")
        sub = QLabel("Todas las ejecuciones se guardan con un identificador único y nunca se sobrescriben.")
        sub.setObjectName("subtitle")
        row = QHBoxLayout()
        self.mod = QComboBox()
        self.mod.addItem("Todos los módulos", None)
        for k in MODULE_DIRS:
            self.mod.addItem(MODULE_NAMES.get(k, k), k)
        self.mod.currentIndexChanged.connect(self.refresh)
        ref, exp = QPushButton("Actualizar"), QPushButton("Exportar ZIP de las ejecuciones seleccionadas")
        ref.setObjectName("secondary")
        ref.clicked.connect(self.refresh)
        exp.clicked.connect(self.export_selected)
        for w in (QLabel("Módulo"), self.mod, ref):
            row.addWidget(w)
        row.addStretch(1)
        row.addWidget(exp)
        self.table = DataTable()
        self.table.setSelectionMode(DataTable.ExtendedSelection)
        self.table.itemSelectionChanged.connect(self._selected)
        self.view = ResultView(services)
        sp = QSplitter(Qt.Vertical)
        sp.addWidget(self.table)
        sp.addWidget(self.view)
        sp.setStretchFactor(1, 3)
        for w in (t, sub):
            lay.addWidget(w)
        lay.addLayout(row)
        lay.addWidget(sp, 1)

    def refresh(self) -> None:
        runs = self.services.results.list_runs(self.mod.currentData())
        self._runs = {r["run_id"]: r for r in runs}
        self.table.set_rows([{"Fecha y hora": r["started_at"], "Módulo": MODULE_NAMES.get(r["module"], r["module"]),
                              "Estado": STATUS_ES.get(r["status"], r["status"]), "ID": r["run_id"]} for r in runs])

    def _ids(self) -> list[str]:
        cols = [self.table.horizontalHeaderItem(i).text() for i in range(self.table.columnCount())]
        c = cols.index("ID")
        return [self.table.item(i.row(), c).text() for i in self.table.selectionModel().selectedRows()]

    def _selected(self) -> None:
        ids = self._ids()
        if ids and ids[0] in self._runs:
            self.view.show_run(self._runs[ids[0]]["path"])

    def export_selected(self) -> None:
        ids = [i for i in self._ids() if i in self._runs]
        if not ids:
            QMessageBox.information(self, "Exportar", "Seleccione una o más ejecuciones de la tabla.")
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Exportar ZIP consolidado", "facelab_resultados.zip", "ZIP (*.zip)")
        if dest:
            self.services.results.export_zip([Path(self._runs[i]["path"]) for i in ids], Path(dest))
