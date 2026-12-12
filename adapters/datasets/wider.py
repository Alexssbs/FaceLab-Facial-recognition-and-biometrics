"""Adaptador de WIDER FACE (subconjunto local). Bounding boxes internas: xyxy."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .base import ValidationReport, image_is_valid

EXPECTED = {"images": 50, "valid_faces": 1167, "per_category": 10}
CATEGORIES = ["single_face", "multiple_faces", "small_faces", "occluded_faces", "difficult_faces"]


def xywh_to_xyxy(b: list[float]) -> tuple[float, float, float, float]:
    x, y, w, h = b
    return (float(x), float(y), float(x + w), float(y + h))


@dataclass
class WiderImage:
    image_id: int
    path: Path
    width: int
    height: int
    category: str
    valid_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    ignore_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)


class WiderFaceDataset:
    name = "wider_face"

    def __init__(self, root: Path):
        self.root = Path(root)
        self.images: list[WiderImage] = []
        self.report = ValidationReport(self.name, str(self.root))
        self._load()

    def _load(self) -> None:
        ann = self.root / "annotations.json"
        if not ann.is_file():
            self.report.error(f"Falta annotations.json en {self.root}")
            return
        try:
            data = json.loads(ann.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            self.report.error(f"annotations.json inválido: {exc}")
            return
        for item in data:
            valid, ignore = [], []
            for f in item.get("faces", []):
                bx = xywh_to_xyxy(f["bbox"])
                positive = bx[2] > bx[0] and bx[3] > bx[1]
                if int(f.get("invalid", 0)) == 0 and positive:
                    valid.append(bx)
                elif positive:  # inválidas: región ignorada (no cuentan como FP)
                    ignore.append(bx)
            self.images.append(WiderImage(
                int(item["image_id"]), self.root / item["file_name"],
                int(item.get("width", 0)), int(item.get("height", 0)),
                item.get("category", ""), valid, ignore))

    def total_valid_faces(self) -> int:
        return sum(len(i.valid_boxes) for i in self.images)

    def validate(self, check_images: bool = True) -> ValidationReport:
        rep = self.report
        cats = Counter(i.category for i in self.images)
        rep.counts = {"images": len(self.images), "valid_faces": self.total_valid_faces(),
                      "ignored_regions": sum(len(i.ignore_boxes) for i in self.images),
                      "categories": dict(cats)}
        for i in self.images:
            if not i.path.is_file():
                rep.error(f"Imagen ausente: {i.path}")
            elif check_images:
                ok, size = image_is_valid(i.path)
                if not ok:
                    rep.error(f"Imagen dañada: {i.path}")
                elif size != (i.width, i.height):
                    rep.warnings.append(f"{i.path.name}: dimensiones {size} != anotadas {(i.width, i.height)}")
        if (len(self.images), self.total_valid_faces()) != (EXPECTED["images"], EXPECTED["valid_faces"]) \
                or any(cats.get(c, 0) != EXPECTED["per_category"] for c in CATEGORIES):
            rep.warnings.append(f"El subconjunto difiere del protocolo previsto {EXPECTED}.")
        return rep
