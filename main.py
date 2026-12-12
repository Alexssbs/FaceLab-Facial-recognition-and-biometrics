"""FaceLab – Facial Recognition & Biometrics Laboratory. Uso: python main.py"""
from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def setup_logging() -> None:
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(filename=ROOT / "logs" / "facelab.log", level=logging.INFO, encoding="utf-8",
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def main() -> int:
    setup_logging()
    import core.model_manager  # noqa: F401  (fija el motor ONNX antes de importar deepface)
    from PySide6.QtWidgets import QApplication, QMessageBox
    from ui.main_window import MainWindow
    from ui.services import AppServices

    app = QApplication(sys.argv)
    app.setApplicationName("FaceLab")
    qss = ROOT / "ui" / "styles" / "theme.qss"
    if qss.is_file():
        app.setStyleSheet(qss.read_text(encoding="utf-8"))

    def hook(t, v, tb):
        logging.getLogger("facelab").error("Excepción no controlada:\n%s", "".join(traceback.format_exception(t, v, tb)))
        QMessageBox.critical(None, "Error inesperado", f"{t.__name__}: {v}\n\nDetalles en logs/facelab.log")
    sys.excepthook = hook
    win = MainWindow(AppServices())
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
