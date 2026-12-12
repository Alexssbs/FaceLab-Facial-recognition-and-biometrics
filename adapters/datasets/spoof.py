"""Adaptadores independientes para CelebA-Spoof y Deepfake (mapas de etiquetas distintos)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .base import ImageRecord, ValidationReport, image_is_valid, read_csv_rows


class _BinaryFolderDataset:
    name = ""
    label_map: dict[int, str] = {}
    positive_class = ""      # clase positiva documentada para las métricas
    negative_class = ""
    expected: dict[str, int] = {}
    expected_size: tuple[int, int] | None = None

    def __init__(self, root: Path):
        self.root = Path(root)
        self.records: list[ImageRecord] = []
        self.report = ValidationReport(self.name, str(self.root))
        self._load()

    def _load(self) -> None:
        csv_path = self.root / "metadata.csv"
        if not csv_path.is_file():
            self.report.error(f"Falta metadata.csv en {self.root}")
            return
        for r in read_csv_rows(csv_path):
            cls = (r.get("class_name") or "").strip().lower()
            try:
                num = int(r["label"])
            except (KeyError, ValueError):
                num = None
            if num is not None and self.label_map.get(num) != cls:
                self.report.error(
                    f"Etiqueta incoherente en {r.get('file_name')}: label={num} "
                    f"({self.label_map.get(num)}) vs class_name={cls}")
            self.records.append(ImageRecord(
                image_id=Path(r["file_name"]).stem, path=self.root / r["file_name"], label=cls,
                extra={"width": r.get("width"), "height": r.get("height")}))

    def validate(self, check_images: bool = True) -> ValidationReport:
        rep = self.report
        cnt = Counter(r.label for r in self.records)
        rep.counts = {"images": len(self.records), "classes": dict(cnt)}
        for r in self.records:
            if not r.path.is_file():
                rep.error(f"Imagen ausente: {r.path}")
                continue
            if check_images:
                ok, size = image_is_valid(r.path)
                if not ok:
                    rep.error(f"Imagen dañada: {r.path}")
                elif self.expected_size and size != self.expected_size:
                    rep.error(f"{r.path.name}: resolución {size} != {self.expected_size}")
        if dict(cnt) != self.expected:
            rep.warnings.append(f"Distribución {dict(cnt)} difiere de la prevista {self.expected}.")
        return rep


class CelebASpoofDataset(_BinaryFolderDataset):
    name = "celeba_spoof"
    label_map = {0: "live", 1: "spoof"}
    positive_class, negative_class = "spoof", "live"   # positivo = ataque
    expected = {"live": 50, "spoof": 50}


class DeepfakeDataset(_BinaryFolderDataset):
    name = "deepfake"
    label_map = {0: "fake", 1: "real"}
    positive_class, negative_class = "fake", "real"    # positivo = manipulada
    expected = {"real": 50, "fake": 50}
    expected_size = (260, 260)
