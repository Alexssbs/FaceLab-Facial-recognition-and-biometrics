"""Ventana principal: menú lateral permanente + páginas."""
from __future__ import annotations

import logging

from PySide6.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
                               QStackedWidget, QVBoxLayout, QWidget)

from ui.pages.architectures_page import ArchitecturesPage
from ui.pages.datasets_page import DatasetsPage
from ui.pages.detection_page import DetectionPage
from ui.pages.home_page import HomePage
from ui.pages.performance_page import PerformancePage
from ui.pages.results_page import ResultsPage
from ui.pages.security_page import SecurityPage
from ui.pages.verification_page import VerificationPage

log = logging.getLogger("facelab")
NAV = ["Inicio", "Datasets", "01. Verificación facial", "02. DeepFace y FaceNet", "03. Rendimiento",
       "04. Detectores faciales", "05. Seguridad biométrica", "Resultados"]


class MainWindow(QMainWindow):
    def __init__(self, services):
        super().__init__()
        self.services = services
        self.setWindowTitle("FaceLab – Facial Recognition & Biometrics Laboratory")
        self.resize(1380, 840)
        self.setMinimumSize(980, 640)
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        lay = QHBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(238)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 8)
        sl.setSpacing(0)
        brand = QLabel("FaceLab")
        brand.setObjectName("brand")
        sub = QLabel("Facial Recognition &\nBiometrics Laboratory")
        sub.setObjectName("brandSub")
        sl.addWidget(brand)
        sl.addWidget(sub)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.btns = []
        for i, name in enumerate(NAV):
            b = QPushButton(name)
            b.setObjectName("nav")
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, k=i: self.navigate(k))
            self.group.addButton(b, i)
            self.btns.append(b)
            sl.addWidget(b)
        sl.addStretch(1)
        foot = QLabel("Modelos preentrenados\n(sin entrenamiento)")
        foot.setObjectName("brandSub")
        sl.addWidget(foot)
        lay.addWidget(side)
        self.stack = QStackedWidget()
        self.home = HomePage(services, self.navigate)
        self.datasets = DatasetsPage(services, on_changed=self.home.refresh)
        self.pages = [self.home, self.datasets, VerificationPage(services), ArchitecturesPage(services),
                      PerformancePage(services), DetectionPage(services), SecurityPage(services), ResultsPage(services)]
        for p in self.pages:
            self.stack.addWidget(p)
        lay.addWidget(self.stack, 1)
        self.statusBar().showMessage("Listo")
        self.navigate(0)

    def navigate(self, i: int) -> None:
        self.btns[i].setChecked(True)
        self.stack.setCurrentIndex(i)
        try:
            self.pages[i].refresh()
        except Exception as exc:  # noqa: BLE001 - no se cae la aplicación por una página
            log.exception("Error al abrir la página %s", NAV[i])
            QMessageBox.warning(self, "No se pudo cargar la página", f"{NAV[i]}: {type(exc).__name__}: {exc}")
        self.statusBar().showMessage(NAV[i])

    def closeEvent(self, e) -> None:  # noqa: N802
        for p in self.pages:                # cancela tareas en curso y libera recursos (cámara, temporales)
            if hasattr(p, "shutdown"):
                p.shutdown()
            elif hasattr(p, "run_panel"):
                p.run_panel.shutdown()
        super().closeEvent(e)
