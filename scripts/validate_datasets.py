"""Valida los 4 datasets locales y escribe outputs/dataset_validation.json.

Uso: python scripts/validate_datasets.py [--root RUTA_A_datasets]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adapters.datasets.lfw import LFWDataset            # noqa: E402
from adapters.datasets.spoof import CelebASpoofDataset, DeepfakeDataset  # noqa: E402
from adapters.datasets.wider import WiderFaceDataset    # noqa: E402
from services.metrics_engine import sanitize            # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "datasets")
    root = ap.parse_args().root
    items = [("lfw", LFWDataset), ("wider_face", WiderFaceDataset),
             ("celeba_spoof", CelebASpoofDataset), ("deepfake", DeepfakeDataset)]
    reports, all_ok = [], True
    for name, cls in items:
        rep = cls(root / name).validate()
        reports.append(rep.to_dict())
        all_ok &= rep.ok
        estado = "OK" if rep.ok else "ERROR"
        print(f"[{estado}] {name}: {rep.counts}")
        for m in rep.errors + rep.warnings + rep.notes:
            print("   -", m)
    out = ROOT / "outputs" / "dataset_validation.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(sanitize({"ok": all_ok, "datasets": reports}), ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"Diagnóstico guardado en {out}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
