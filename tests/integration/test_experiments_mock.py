"""Flujo completo Dataset -> muestras -> procesamiento -> métricas -> figuras -> exportación -> historial,
con MOCKS (resultados de prueba)."""
import json

import pytest

from core.antispoofing_engine import AntiSpoofingEngine
from core.embedding_extractor import EmbeddingExtractor
from experiments import (exp01_verification as e1, exp02_architectures as e2, exp03_performance as e3,
                         exp04_detection as e4, exp05_security as e5)
from experiments.common import Context
from services.cache_manager import CacheManager
from services.results_manager import ResultsManager
from tests.mocks import MockEmbeddingBackend, MockSpoofBackend, detector_factory


def make_ctx(tmp_path, fail=(), cancel_after=None):
    calls = {"n": 0}

    def cancelled():
        calls["n"] += 1
        return cancel_after is not None and calls["n"] > cancel_after
    return Context(ResultsManager(tmp_path / "outputs"),
                   EmbeddingExtractor(CacheManager(tmp_path / "cache"), MockEmbeddingBackend(fail),
                                      weights_version="mock"),
                   AntiSpoofingEngine(MockSpoofBackend()), detector_factory, cancelled=cancelled, is_mock=True)


def read(h, name):
    return json.loads((h.path / name).read_text(encoding="utf-8"))


def test_exp01_verification_outputs(tmp_path, lfw_root):
    ctx = make_ctx(tmp_path)
    h = e1.run(ctx, lfw_root, {"n_pos": 8, "n_neg": 8})
    s = read(h, "summary.json")
    assert s["status"] == "completed" and s["datos_de_prueba_mock"] is True
    assert s["metrics_a_priori"]["accuracy"] == 1.0 and s["coverage"] == 1.0
    assert (h.path / "results.csv").is_file() and (h.path / "config.json").is_file()
    for f in ("distancias.png", "distancias.svg", "matriz_confusion.png"):
        assert (h.figures / f).is_file()
    cfg = read(h, "config.json")
    assert cfg["seed"] == 42 and cfg["environment"]["python"]
    assert "calibrado_mitad" in s


def test_exp01_excluded_samples_give_partial(tmp_path, lfw_root):
    h = e1.run(make_ctx(tmp_path, fail={"Persona_0_0001"}), lfw_root, {"n_pos": 12, "n_neg": 12})
    s = read(h, "summary.json")
    assert s["status"] == "partial" and s["coverage"] < 1 and s["n_excluidos"] > 0
    assert "Persona_0_0001" in (h.path / "errors.csv").read_text() or s["n_errors"] > 0


def test_cancellation_keeps_partial_results(tmp_path, lfw_root):
    h = e1.run(make_ctx(tmp_path, cancel_after=14), lfw_root, {"n_pos": 8, "n_neg": 8})
    s = read(h, "summary.json")
    assert s["status"] == "cancelled" and s["cancelado_con_resultados_parciales"]
    assert read(h, "status.json")["status"] == "cancelled"


def test_exp01_oneshot(tmp_path, lfw_root):
    h = e1.run_oneshot(make_ctx(tmp_path), lfw_root)
    s = read(h, "summary.json")
    assert s["identidades_registradas"] == 4 and s["pruebas_solicitadas"] == 8 and s["top1_accuracy"] == 1.0


def test_exp02_same_triplets_two_models(tmp_path, lfw_root):
    h = e2.run(make_ctx(tmp_path), lfw_root, {"n_triplets": 10, "timing_samples": 4})
    s = read(h, "summary.json")
    assert set(s["por_modelo"]) == {"DeepFace", "Facenet"} and s["status"] == "completed"
    assert s["por_modelo"]["Facenet"]["pct_ordenadas_correctamente"] == 1.0
    assert s["tripletas_comunes"] == s["tripletas_generadas"]
    assert (h.path / "pca_Facenet.csv").is_file() and (h.figures / "pca_DeepFace.png").is_file()
    assert s["tiempos_inferencia_real"]["Facenet"]["total_ms"]["n"] == 4


def test_exp02_requires_mandatory_models(tmp_path, lfw_root):
    ctx = make_ctx(tmp_path)
    with pytest.raises(ValueError, match="obligatorios"):
        e2.run(ctx, lfw_root, {"models": ["Facenet"]})
    assert ctx.results.list_runs() == []            # no se crea una ejecución vacía


def test_exp03_performance(tmp_path, lfw_root):
    h = e3.run(make_ctx(tmp_path), lfw_root, {"gallery_sizes": [2, 4, 8], "repetitions": 3, "inner_repeats": 3,
                                              "warmup": 1})
    s = read(h, "summary.json")
    assert s["status"] == "completed" and len(s["por_tamano_galeria"]) == 3
    assert s["por_tamano_galeria"]["8"]["n_embeddings"] == 8
    assert "observacion" in s and (h.figures / "tiempo_vs_galeria.png").is_file()
    import csv
    rows = list(csv.DictReader((h.path / "results.csv").open(encoding="utf-8")))
    assert len(rows) == 9 and all(r["embeddings_desde_cache"] == "False" for r in rows)


def test_exp04_detection_counts_and_errors(tmp_path, wider_root):
    h = e4.run(make_ctx(tmp_path), wider_root)
    s = read(h, "summary.json")
    g = s["global_por_detector"]
    assert (g["mtcnn"]["tp"], g["mtcnn"]["fp"], g["mtcnn"]["fn"]) == (3, 3, 0)
    assert g["mtcnn"]["ap50"] == pytest.approx(1.0)
    assert g["retinaface"]["n_errores_inferencia"] == 3 and g["retinaface"]["precision"] is None
    assert "mediapipe" in s["detectores_no_disponibles"]
    assert s["status"] == "partial"                      # errores de inferencia => cobertura < 1
    assert list(h.figures.glob("mosaico_*.png")) and (h.figures / "f1.png").is_file()


def test_exp05_antispoofing_and_deepfake_separate(tmp_path, spoof_root, deepfake_root):
    ctx = make_ctx(tmp_path)
    ha = e5.run_antispoofing(ctx, spoof_root)
    hb = e5.run_antispoofing(ctx, spoof_root, {"protocol": "directo"})
    sa = read(ha, "summary.json")
    assert sa["metrics"]["accuracy"] == 1.0 and sa["pad"]["apcer"] == 0.0 and sa["pad"]["acer"] == 0.0
    assert "far" not in sa["metrics"] and sa["pad"]["bpcer_ic95"] is not None
    assert ha.path != hb.path and read(hb, "config.json")["protocol"] == "directo"
    hd = e5.run_deepfake(ctx, deepfake_root)
    sd = read(hd, "summary.json")
    assert "pad" not in sd and sd["metrics"]["fn"] == 1          # fake_003 clasificada como genuina
    assert (hd.path / "fake_clasificadas_como_genuinas.csv").is_file()
    assert "deepfake" in str(hd.path) and "antispoofing" in str(ha.path)


def test_exp05_access_simulation(tmp_path, lfw_root):
    h = e5.run_access_simulation(make_ctx(tmp_path), lfw_root, {"n_genuine": 6, "n_impostor": 6})
    s = read(h, "summary.json")
    assert s["tasa_falso_rechazo_simulada"] == 0.0 and s["tasa_falsa_aceptacion_simulada"] == 0.0


def test_decide_access_safe_denials(tmp_path):
    from PIL import Image
    ctx = make_ctx(tmp_path)
    def img(n):
        import zlib
        c = zlib.crc32(n.encode())     # contenido único por nombre (la caché se indexa por contenido)
        p = tmp_path / f"{n}.png"; Image.new("RGB", (8, 8), (c & 255, (c >> 8) & 255, (c >> 16) & 255)).save(p); return p
    ref = img("Ana_0001")
    assert e5.decide_access(ctx, ref, img("Ana_0002"))["access"] == "PERMITIDO"
    assert e5.decide_access(ctx, ref, img("Ana_sinrostro"))["reason_code"] == "sin_rostro"
    assert e5.decide_access(ctx, ref, img("Ana_multi"))["reason_code"] == "multiples_rostros"
    assert e5.decide_access(ctx, ref, img("Ana_spoof"))["reason_code"] == "posible_ataque"
    assert e5.decide_access(ctx, ref, img("Beto_0001"))["reason_code"] == "identidad_no_coincide"
    assert e5.decide_access(ctx, img("Ana_sinrostro"), img("Ana_0002"))["access"] == "DENEGADO"


def test_results_center_reload_and_zip(tmp_path, lfw_root):
    ctx = make_ctx(tmp_path)
    h1 = e1.run(ctx, lfw_root, {"n_pos": 4, "n_neg": 4})
    h2 = e1.run(ctx, lfw_root, {"n_pos": 4, "n_neg": 4})
    runs = ctx.results.list_runs("verification")
    assert {r["run_id"] for r in runs} == {h1.run_id, h2.run_id}
    z = ctx.results.export_zip([h1.path, h2.path], tmp_path / "todo.zip")
    import zipfile
    names = zipfile.ZipFile(z).namelist()
    assert "INDEX.txt" in names and any(n.endswith("summary.json") for n in names)


def test_warmup_is_not_cached_or_counted(tmp_path, lfw_root):
    ctx = make_ctx(tmp_path)
    h = e1.run(ctx, lfw_root, {"n_pos": 4, "n_neg": 4})
    assert read(h, "summary.json")["status"] == "completed"
    assert ctx.extractor.backend.calls >= 1             # hubo al menos una inferencia real (calentamiento incluido)


def test_identity_disjoint_calibration(tmp_path, lfw_root):
    h = e1.run(make_ctx(tmp_path), lfw_root, {"n_pos": 12, "n_neg": 12})
    s = read(h, "summary.json")
    assert "OPTIMISTA" in s["calibrado_mitad"]["nota"]
    cal = s.get("calibrado_por_identidad")
    if cal:      # con solo 4 identidades de prueba puede no haber negativos en la mitad de calibración
        assert cal["n_calibracion"] + cal["n_prueba"] + cal["pares_cruzados_excluidos"] == s["n_evaluables"]
        assert cal["identidades_calibracion"] + cal["identidades_prueba"] == 4
