"""Captura opcional de cámara web. No bloquea la interfaz (QTimer) y libera siempre el dispositivo."""
from __future__ import annotations

import tempfile
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from ui.widgets.common import ImageView


class CameraDialog(QDialog):
    def __init__(self, out_dir: Path, index: int = 0, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Cámara (opcional)")
        self.resize(560, 480)
        self.out_dir, self.index, self.cap, self.frame, self.saved = Path(out_dir), index, None, None, None
        lay = QVBoxLayout(self)
        self.view = ImageView("Cámara detenida", min_size=320)
        self.info = QLabel("Los fotogramas se guardan solo como archivos temporales locales y se eliminan al cerrar FaceLab.")
        self.info.setObjectName("hint")
        self.info.setWordWrap(True)
        row = QHBoxLayout()
        self.start_btn, self.stop_btn, self.shot_btn = QPushButton("Iniciar"), QPushButton("Detener"), QPushButton("Capturar imagen")
        self.stop_btn.setEnabled(False)
        self.shot_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.shot_btn.clicked.connect(self.capture)
        for b in (self.start_btn, self.stop_btn, self.shot_btn):
            row.addWidget(b)
        lay.addWidget(self.view, 1), lay.addWidget(self.info), lay.addLayout(row)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

    def start(self) -> None:
        try:
            import cv2
            cap = cv2.VideoCapture(self.index)
            if not cap.isOpened():
                cap.release()
                raise RuntimeError("no se pudo abrir el dispositivo")
        except Exception as exc:  # noqa: BLE001
            self.view.set_pixmap(None)
            self.view.setText(f"Cámara no disponible ({exc}).\nPuede continuar con imágenes locales.")
            return
        self.cap = cap
        self.timer.start(40)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.shot_btn.setEnabled(True)

    def _tick(self) -> None:
        ok, frame = self.cap.read() if self.cap else (False, None)
        if ok:
            self.frame = frame
            self.view.set_array(frame[:, :, ::-1])

    def stop(self) -> None:
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.shot_btn.setEnabled(False)

    def capture(self) -> None:
        if self.frame is None:
            return
        import cv2
        self.out_dir.mkdir(parents=True, exist_ok=True)
        p = Path(tempfile.mkstemp(suffix=".png", dir=self.out_dir)[1])
        cv2.imwrite(str(p), self.frame)
        self.saved = p
        self.stop()
        self.accept()

    def closeEvent(self, e) -> None:  # noqa: N802
        self.stop()
        super().closeEvent(e)

    def done(self, r) -> None:
        self.stop()
        super().done(r)
