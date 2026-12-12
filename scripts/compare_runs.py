"""Compara DOS ejecuciones de clasificación sobre las MISMAS imágenes (anti-spoofing o deepfake).

Uso:
  python scripts/compare_runs.py RUN_A RUN_B [--metadata datasets/celeba_spoof/metadata.csv]
RUN_A / RUN_B: carpeta de una ejecución (o su results.csv). Escribe outputs/comparison_<fecha>.json.
Analiza solo las imágenes procesadas correctamente en AMBAS ejecuciones (comparación pareada).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from services.metrics_engine import binary_metrics, mcnemar_exact, pad_metrics, wilson_interval  # noqa: E402


def load(path: Path) -> tuple[dict[str, dict], str]:
    p = Path(path)
    csv_path = p / "results.csv" if p.is_dir() else p
    proto = ""
    out = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            proto = r.get("protocol", proto)
            if r.get("status") == "ok":
                out[r["image_id"]] = {"y_true": int(r["y_true"]), "y_pred": int(r["y_pred"])}
    return out, proto


def size_table(ids, a, b, meta: dict[str, int], bins: int = 3) -> list[dict]:
    ids = sorted(ids, key=lambda i: meta.get(i, 0))
    ids = [i for i in ids if i in meta]
    out = []
    for k in range(bins):
        chunk = ids[k * len(ids) // bins:(k + 1) * len(ids) // bins]
        if not chunk:
            continue
        ea = sum(a[i]["y_pred"] != a[i]["y_true"] for i in chunk)
        eb = sum(b[i]["y_pred"] != b[i]["y_true"] for i in chunk)
        out.append({"grupo": ["pequeñas", "medianas", "grandes"][k] if bins == 3 else k, "n": len(chunk),
                    "area_px_min": meta[chunk[0]], "area_px_max": meta[chunk[-1]],
                    "errores_A": ea, "tasa_error_A": ea / len(chunk), "ic95_A": wilson_interval(ea, len(chunk)),
                    "errores_B": eb, "tasa_error_B": eb / len(chunk), "ic95_B": wilson_interval(eb, len(chunk))})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_a", type=Path), ap.add_argument("run_b", type=Path)
    ap.add_argument("--metadata", type=Path, help="metadata.csv del dataset (para analizar por tamaño)")
    a_args = ap.parse_args()
    A, pa = load(a_args.run_a)
    B, pb = load(a_args.run_b)
    common = sorted(set(A) & set(B))
    if not common:
        sys.exit("No hay imágenes procesadas correctamente en ambas ejecuciones.")
    res = {"A": {"ruta": str(a_args.run_a), "protocolo": pa, "evaluables": len(A)},
           "B": {"ruta": str(a_args.run_b), "protocolo": pb, "evaluables": len(B)},
           "imagenes_comunes": len(common), "solo_en_A": len(set(A) - set(B)), "solo_en_B": len(set(B) - set(A))}
    for tag, R in (("A", A), ("B", B)):
        yt, yp = [R[i]["y_true"] for i in common], [R[i]["y_pred"] for i in common]
        m = binary_metrics(yt, yp)
        res[tag]["sobre_comunes"] = {"accuracy": m["accuracy"], "accuracy_ic95": m["accuracy_ic95"],
                                     **pad_metrics(yt, yp)}
    ca = {i: A[i]["y_pred"] == A[i]["y_true"] for i in common}
    cb = {i: B[i]["y_pred"] == B[i]["y_true"] for i in common}
    oa = sum(ca[i] and not cb[i] for i in common)
    ob = sum(cb[i] and not ca[i] for i in common)
    res["mcnemar"] = {"ambas_correctas": sum(ca[i] and cb[i] for i in common),
                      "ambas_erroneas": sum(not ca[i] and not cb[i] for i in common),
                      "solo_A_acierta": oa, "solo_B_acierta": ob, "p_valor_exacto": mcnemar_exact(oa, ob),
                      "nota": "p grande = no hay evidencia de que los protocolos difieran en esta muestra."}
    if a_args.metadata:
        meta = {}
        with a_args.metadata.open(encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                meta[Path(r["file_name"]).stem] = int(float(r["width"])) * int(float(r["height"]))
        res["errores_por_tamano"] = size_table(common, A, B, meta)
    out = ROOT / "outputs" / f"comparison_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"\nGuardado en {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
