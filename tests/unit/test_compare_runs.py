import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image_id", "label", "y_true", "status", "y_pred", "protocol"])
        w.writeheader()
        w.writerows(rows)


def test_compare_runs_paired(tmp_path):
    ids = [f"s{i}" for i in range(8)]
    a = [{"image_id": i, "label": "x", "y_true": int(k % 2), "status": "ok", "y_pred": int(k % 2),
          "protocol": "directo"} for k, i in enumerate(ids)]
    b = [dict(r, protocol="redeteccion") for r in a]
    for k in (0, 1, 2):                      # B se equivoca en 3 donde A acierta
        b[k]["y_pred"] = 1 - b[k]["y_true"]
    b[7]["status"] = "no_face"               # imagen no evaluable en B: queda fuera de la comparación
    _write(tmp_path / "a.csv", a), _write(tmp_path / "b.csv", b)
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_runs.py"), str(tmp_path / "a.csv"),
                          str(tmp_path / "b.csv")], capture_output=True, text=True, check=True).stdout
    res = json.loads(out[:out.rindex("}") + 1])
    assert res["imagenes_comunes"] == 7 and res["solo_en_A"] == 1
    assert res["mcnemar"]["solo_A_acierta"] == 3 and res["mcnemar"]["solo_B_acierta"] == 0
    assert abs(res["mcnemar"]["p_valor_exacto"] - 0.25) < 1e-9       # 2 * 1 / 8
    for f in (ROOT / "outputs").glob("comparison_*.json"):
        f.unlink()
