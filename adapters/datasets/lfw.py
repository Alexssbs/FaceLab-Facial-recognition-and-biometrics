"""Adaptador de LFW (subconjunto local). Resuelve rutas `images/` y `train/images/`."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from .base import ImageRecord, ValidationReport, image_is_valid, read_csv_rows

EXPECTED = {"images": 250, "identities": 50, "per_identity": 5}
_NAME_RE = re.compile(r"^(?P<name>.+)_(?P<num>\d+)$")


def resolve_lfw_path(root: Path, file_name: str) -> Path | None:
    """Devuelve la ruta existente para `file_name` sin duplicar `train/`."""
    fn = file_name.replace("\\", "/").lstrip("/")
    candidates = [root / fn]
    if not fn.startswith("train/"):
        candidates.append(root / "train" / fn)
    for c in candidates:
        if c.is_file():
            return c
    return None


class LFWDataset:
    name = "lfw"

    def __init__(self, root: Path):
        self.root = Path(root)
        self.records: list[ImageRecord] = []
        self.rebuilt_catalog = False
        self.report = ValidationReport(self.name, str(self.root))
        self._load()

    # -- carga ---------------------------------------------------------
    def _load(self) -> None:
        rep = self.report
        if not self.root.is_dir():
            rep.error(f"No existe la carpeta del dataset: {self.root}")
            return
        csv_path = self.root / "metadata.csv"
        rows = read_csv_rows(csv_path) if csv_path.is_file() else []
        if rows:
            missing = 0
            for i, r in enumerate(rows):
                fn = (r.get("file_name") or "").strip()
                p = resolve_lfw_path(self.root, fn) if fn else None
                if p is None:
                    missing += 1
                    continue
                ident = (r.get("identity") or r.get("label_name") or "").strip()
                if not ident:
                    rep.warnings.append(f"Fila {i + 2} sin identidad; se omite.")
                    continue
                self.records.append(ImageRecord(
                    image_id=p.stem, path=p, label=ident, identity=ident,
                    extra={"label_id": r.get("label"), "image_num": r.get("image_num")}))
            if missing:
                rep.warnings.append(
                    f"{missing} registros del CSV no tienen archivo local y fueron filtrados.")
        if not self.records:
            if rows:
                self.report.warnings.append(
                    f"Ninguna de las {len(rows)} filas de metadata.csv coincide con archivos locales "
                    f"(ejemplo de file_name: '{rows[0].get('file_name')}'). Se usa el catálogo reconstruido.")
            self._rebuild_from_files()

    def _rebuild_from_files(self) -> None:
        base = self.root / "train" / "images"
        if not base.is_dir():
            base = self.root / "images"
        if not base.is_dir():
            self.report.error("No se encontraron imágenes de LFW ni un catálogo utilizable.")
            return
        for p in sorted(base.rglob("*")):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            m = _NAME_RE.match(p.stem)
            ident = m.group("name") if m else p.stem
            self.records.append(ImageRecord(p.stem, p, ident, ident))
        self.rebuilt_catalog = True
        self.report.notes.append(
            "Catálogo derivado reconstruido a partir de los archivos locales "
            "(identidad = nombre de archivo sin sufijo numérico).")

    # -- API -----------------------------------------------------------
    def identities(self) -> dict[str, list[ImageRecord]]:
        out: dict[str, list[ImageRecord]] = {}
        for r in self.records:
            out.setdefault(r.identity or r.label, []).append(r)
        return out

    def validate(self, check_images: bool = True) -> ValidationReport:
        rep = self.report
        ids = self.identities()
        per = Counter(len(v) for v in ids.values())
        rep.counts = {"images": len(self.records), "identities": len(ids),
                      "images_per_identity": dict(per),
                      "rebuilt_catalog": self.rebuilt_catalog}
        if not self.records:
            rep.error("LFW no contiene imágenes.")
            return rep
        if check_images:
            bad = [str(r.path) for r in self.records if not image_is_valid(r.path)[0]]
            if bad:
                rep.error(f"{len(bad)} imágenes dañadas: {bad[:5]}")
        if (len(self.records), len(ids)) != (EXPECTED["images"], EXPECTED["identities"]) \
                or set(per) != {EXPECTED["per_identity"]}:
            rep.warnings.append(
                f"El subconjunto difiere del protocolo previsto {EXPECTED}: "
                f"efectivo {len(self.records)} imágenes, {len(ids)} identidades, {dict(per)}.")
        return rep
