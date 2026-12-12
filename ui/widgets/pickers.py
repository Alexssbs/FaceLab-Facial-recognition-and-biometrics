"""Selector de identidad + imagen (LFW) con vista previa."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QGroupBox, QVBoxLayout

from ui.widgets.common import ImageView


class IdentityImagePicker(QGroupBox):
    changed = Signal()

    def __init__(self, title: str, services, parent=None):
        super().__init__(title, parent)
        self.services, self._ids = services, {}
        lay = QVBoxLayout(self)
        self.id_combo, self.img_combo = QComboBox(), QComboBox()
        self.preview = ImageView("Dataset LFW no disponible", min_size=80)
        self.preview.setMaximumHeight(110)
        for w in (self.id_combo, self.img_combo, self.preview):
            lay.addWidget(w)
        self.id_combo.currentIndexChanged.connect(self._fill_images)
        self.img_combo.currentIndexChanged.connect(self._on_image)

    def reload(self) -> None:
        self.id_combo.blockSignals(True)
        self.id_combo.clear()
        self._ids = self.services.dataset("lfw").identities()
        self.id_combo.addItems(sorted(self._ids))
        self.id_combo.blockSignals(False)
        self._fill_images()

    def _fill_images(self) -> None:
        self.img_combo.blockSignals(True)
        self.img_combo.clear()
        recs = sorted(self._ids.get(self.id_combo.currentText(), []), key=lambda r: r.image_id)
        self.img_combo.addItems([r.image_id for r in recs])
        self.img_combo.blockSignals(False)
        self._on_image()

    def _on_image(self) -> None:
        r = self.record()
        self.preview.set_path(r.path if r else None)
        self.changed.emit()

    def record(self):
        for r in self._ids.get(self.id_combo.currentText(), []):
            if r.image_id == self.img_combo.currentText():
                return r
        return None

    def select(self, identity: str, image_id: str) -> None:
        self.id_combo.setCurrentText(identity)
        self.img_combo.setCurrentText(image_id)
