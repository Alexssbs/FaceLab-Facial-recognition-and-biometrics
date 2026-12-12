import json

import numpy as np

from services.cache_manager import CacheManager
from services.metrics_engine import binary_metrics
from services.results_manager import ResultsManager
from services.visualization_manager import confusion_matrix_fig, save_figure


def test_flow_csv_json_figures_zip_no_overwrite(tmp_path):
    rm = ResultsManager(tmp_path / "outputs")
    h1 = rm.new_run("antispoofing", {"dataset": "celeba_spoof", "es_dato_de_prueba": True})
    h2 = rm.new_run("antispoofing", {})
    assert h1.run_id != h2.run_id
    m = binary_metrics([1, 0, 1, 0], [1, 0, 0, 0])
    rm.write_csv(h1, "results.csv", [{"id": "a", "dist": float("nan")}, {"id": "b", "dist": 0.2}])
    figs = save_figure(confusion_matrix_fig(m, ("live", "spoof"), "Prueba"), h1.figures / "cm")
    assert [f.suffix for f in figs] == [".png", ".svg"]
    rm.finish(h1, "partial", {"metrics": m, "x": float("inf")}, errors=[{"id": "c", "error": "sin rostro"}])
    json.loads((h1.path / "summary.json").read_text())        # JSON estricto
    runs = rm.list_runs("antispoofing")
    assert {r["status"] for r in runs} == {"partial", "running"}
    z = rm.export_zip([h1.path], tmp_path / "out.zip")
    assert z.is_file() and b"INDEX" in z.read_bytes()


def test_cache_key_depends_on_model(tmp_path):
    from PIL import Image
    p = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(p)
    k1 = CacheManager.make_key(p, "Facenet", "v1", "mtcnn", True, "base")
    k2 = CacheManager.make_key(p, "Facenet512", "v1", "mtcnn", True, "base")
    assert k1 != k2
    c = CacheManager(tmp_path / "cache")
    assert c.get(k1) is None
    c.put(k1, np.arange(4))
    assert c.get(k1).shape == (4,) and c.hits == 1 and c.misses == 1
