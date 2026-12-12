"""Hilo de trabajo: los cálculos pesados NUNCA se ejecutan en el hilo de la interfaz.

La comunicación con los widgets es solo por señales (se entregan en el hilo principal)."""
from __future__ import annotations

import logging
import threading

from PySide6.QtCore import QThread, Signal

log = logging.getLogger("facelab")


class TaskThread(QThread):
    progress = Signal(int, int, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, services, parent=None):
        super().__init__(parent)
        self._fn, self._services = fn, services
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    @property
    def cancel_requested(self) -> bool:
        return self._cancel.is_set()

    def run(self) -> None:
        ctx = self._services.make_context(lambda d, t, m: self.progress.emit(int(d), int(t), str(m)),
                                          self._cancel.is_set)
        try:
            self.done.emit(self._fn(ctx))
        except Exception as exc:  # noqa: BLE001 - se informa al usuario y se registra
            log.exception("Fallo en tarea en segundo plano")
            self.failed.emit(f"{type(exc).__name__}: {exc}")
