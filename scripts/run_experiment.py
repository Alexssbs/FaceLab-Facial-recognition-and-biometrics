"""Ejecuta un experimento de FaceLab desde la terminal con los modelos REALES y tus datasets.

Ejemplos (PowerShell, dentro de FaceLab):
  python scripts/run_experiment.py verification --quick
  python scripts/run_experiment.py architectures
  python scripts/run_experiment.py performance --repetitions 30
  python scripts/run_experiment.py detection
  python scripts/run_experiment.py antispoofing --protocol directo
  python scripts/run_experiment.py deepfake
  python scripts/run_experiment.py access
--quick reduce los tamaños para una primera prueba rápida. Resultados en outputs/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.model_manager  # noqa: E402,F401  (fija el motor ONNX antes de importar deepface)
from core.antispoofing_engine import AntiSpoofingEngine          # noqa: E402
from core.embedding_extractor import EmbeddingExtractor          # noqa: E402
from experiments import (exp01_verification as e1, exp02_architectures as e2, exp03_performance as e3,  # noqa: E402
                         exp04_detection as e4, exp05_security as e5)
from experiments.common import Context                           # noqa: E402
from services.cache_manager import CacheManager                  # noqa: E402
from services.results_manager import ResultsManager              # noqa: E402

CHOICES = ["verification", "oneshot", "architectures", "performance", "detection", "antispoofing",
           "deepfake", "access"]
QUICK = {"verification": {"n_pos": 20, "n_neg": 20}, "architectures": {"n_triplets": 20, "timing_samples": 5,
                                                                       "pca_identities": 5},
         "performance": {"repetitions": 5, "gallery_sizes": [5, 25, 100], "inner_repeats": 10},
         "access": {"n_genuine": 10, "n_impostor": 10}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=CHOICES)
    ap.add_argument("--datasets-root", type=Path, default=ROOT / "datasets")
    ap.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--model"), ap.add_argument("--detector"), ap.add_argument("--metric")
    ap.add_argument("--protocol", choices=["redeteccion", "directo"])
    ap.add_argument("--seed", type=int), ap.add_argument("--n-pos", type=int), ap.add_argument("--n-neg", type=int)
    ap.add_argument("--n-triplets", type=int), ap.add_argument("--repetitions", type=int)
    ap.add_argument("--gallery-sizes", type=int, nargs="+")
    ap.add_argument("--no-cache", action="store_true", help="No usar la caché de embeddings")
    a = ap.parse_args()
    cfg = dict(QUICK.get(a.experiment, {})) if a.quick else {}
    for k in ("model", "detector", "metric", "protocol", "seed", "n_pos", "n_neg", "n_triplets", "repetitions",
              "gallery_sizes"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    if a.no_cache:
        cfg["use_cache"] = False
    ctx = Context(ResultsManager(a.outputs),
                  EmbeddingExtractor(CacheManager(ROOT / "cache")), AntiSpoofingEngine(),
                  progress=lambda d, t, m: print(f"\r  [{d}/{t}] {m[:70]:<70}", end="", flush=True))
    r = a.datasets_root
    runner = {"verification": lambda: e1.run(ctx, r / "lfw", cfg), "oneshot": lambda: e1.run_oneshot(ctx, r / "lfw", cfg),
              "architectures": lambda: e2.run(ctx, r / "lfw", cfg), "performance": lambda: e3.run(ctx, r / "lfw", cfg),
              "detection": lambda: e4.run(ctx, r / "wider_face", cfg),
              "antispoofing": lambda: e5.run_antispoofing(ctx, r / "celeba_spoof", cfg),
              "deepfake": lambda: e5.run_deepfake(ctx, r / "deepfake", cfg),
              "access": lambda: e5.run_access_simulation(ctx, r / "lfw", cfg)}[a.experiment]
    h = runner()
    import json
    s = json.loads((h.path / "summary.json").read_text(encoding="utf-8"))
    print(f"\nEstado: {s['status']} | cobertura: {s.get('coverage')} | errores: {s['n_errors']}")
    print(f"Resultados en: {h.path}")
    return 0 if s["status"] in ("completed", "partial") else 1


if __name__ == "__main__":
    sys.exit(main())
