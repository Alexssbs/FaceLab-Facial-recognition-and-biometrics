"""Persistencia de ejecuciones: carpetas únicas, CSV/JSON válidos, historial y exportación ZIP."""
from __future__ import annotations

import csv
import json
import secrets
import zipfile
from datetime import datetime
from pathlib import Path

from services.metrics_engine import sanitize

MODULE_DIRS = {
    "verification": "01_verification", "architectures": "02_architectures",
    "performance": "03_performance", "detection": "04_detection",
    "access_simulation": "05_security/access_simulation",
    "antispoofing": "05_security/antispoofing", "deepfake": "05_security/deepfake",
}
STATUSES = {"running", "completed", "cancelled", "partial", "failed"}


class RunHandle:
    def __init__(self, run_id: str, module: str, path: Path):
        self.run_id, self.module, self.path = run_id, module, path
        self.figures = path / "figures"
        self.figures.mkdir(parents=True, exist_ok=True)


class ResultsManager:
    def __init__(self, outputs_root: Path):
        self.root = Path(outputs_root)

    def new_run(self, module: str, config: dict) -> RunHandle:
        if module not in MODULE_DIRS:
            raise ValueError(f"Módulo desconocido: {module}")
        now = datetime.now()
        while True:   # nunca sobrescribe una ejecución previa
            run_id = f"{now:%Y%m%d_%H%M%S}_{secrets.token_hex(2)}"
            path = self.root / MODULE_DIRS[module] / run_id
            if not path.exists():
                break
        h = RunHandle(run_id, module, path)
        self.write_json(h, "config.json", {"run_id": run_id, "module": module,
                                           "started_at": now.isoformat(timespec="seconds"), **config})
        self.write_json(h, "status.json", {"status": "running"})
        return h

    @staticmethod
    def write_json(h: RunHandle, name: str, data: dict) -> Path:
        p = h.path / name
        p.write_text(json.dumps(sanitize(data), ensure_ascii=False, indent=2, allow_nan=False),
                     encoding="utf-8")
        return p

    @staticmethod
    def write_csv(h: RunHandle, name: str, rows: list[dict]) -> Path:
        p = h.path / name
        keys: list[str] = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with p.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: ("" if v is None else v) for k, v in sanitize(r).items()})
        return p

    def finish(self, h: RunHandle, status: str, summary: dict, errors: list[dict] | None = None) -> None:
        if status not in STATUSES - {"running"}:
            raise ValueError(f"Estado inválido: {status}")
        self.write_json(h, "summary.json", {**summary, "status": status})
        self.write_json(h, "status.json", {"status": status,
                                           "finished_at": datetime.now().isoformat(timespec="seconds")})
        self.write_csv(h, "errors.csv", errors or [])

    def list_runs(self, module: str | None = None) -> list[dict]:
        out = []
        for m, d in MODULE_DIRS.items():
            if module and m != module:
                continue
            base = self.root / d
            if not base.is_dir():
                continue
            for p in sorted(base.iterdir()):
                if not (p / "config.json").is_file():
                    continue
                try:
                    cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
                    st = json.loads((p / "status.json").read_text(encoding="utf-8")).get("status", "desconocido")
                except (OSError, json.JSONDecodeError):
                    cfg, st = {}, "corrupto"
                out.append({"run_id": p.name, "module": m, "path": str(p),
                            "started_at": cfg.get("started_at"), "status": st})
        return sorted(out, key=lambda r: r["run_id"], reverse=True)

    def export_zip(self, run_paths: list[Path], zip_path: Path) -> Path:
        index = []
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for rp in map(Path, run_paths):
                for f in sorted(rp.rglob("*")):
                    if f.is_file():
                        arc = f.relative_to(self.root).as_posix()
                        z.write(f, arc)
                        index.append(arc)
            z.writestr("INDEX.txt", "Archivos exportados por FaceLab\n" + "\n".join(index) + "\n")
        return zip_path
