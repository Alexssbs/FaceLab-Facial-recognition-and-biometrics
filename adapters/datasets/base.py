"""Tipos comunes para los adaptadores de datasets de FaceLab."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ImageRecord:
    """Una imagen del dataset con su etiqueta semántica."""
    image_id: str
    path: Path
    label: str                      # identidad, clase (live/spoof/real/fake) o categoría
    identity: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    """Resultado de validar un dataset local (se exporta a JSON)."""
    dataset: str
    root: str
    ok: bool = True
    counts: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def error(self, msg: str) -> None:
        self.ok = False
        self.errors.append(msg)

    def to_dict(self) -> dict[str, Any]:
        return {"dataset": self.dataset, "root": self.root, "ok": self.ok,
                "counts": self.counts, "errors": self.errors,
                "warnings": self.warnings, "notes": self.notes}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    import csv
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def image_is_valid(path: Path) -> tuple[bool, tuple[int, int] | None]:
    """Comprueba que el archivo se pueda abrir como imagen. Devuelve (ok, (ancho, alto))."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            return True, im.size
    except Exception:
        return False, None
