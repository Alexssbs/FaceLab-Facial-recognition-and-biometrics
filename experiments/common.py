"""Infraestructura compartida por los experimentos (sin dependencia de la interfaz)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from core.antispoofing_engine import AntiSpoofingEngine
from core.embedding_extractor import EmbeddingExtractor
from services.results_manager import ResultsManager, RunHandle
from services.system_info import get_info


class Cancelled(Exception):
    """Cancelación cooperativa solicitada por el usuario."""


@dataclass
class Context:
    results: ResultsManager
    extractor: EmbeddingExtractor | None = None
    spoof: AntiSpoofingEngine | None = None
    detector_factory: Callable | None = None
    progress: Callable[[int, int, str], None] = lambda done, total, msg: None
    cancelled: Callable[[], bool] = lambda: False
    is_mock: bool = False          # True: los resultados se marcan como DATOS DE PRUEBA

    def check(self) -> None:
        if self.cancelled():
            raise Cancelled()


def execute(ctx: Context, module: str, config: dict, body: Callable, figures: Callable | None = None
            ) -> RunHandle:
    """Ejecuta `body(handle, rows, errors, summary)` con guardado seguro.

    Estados: completed | partial (completada, cobertura < 100 %) | cancelled | failed.
    En cualquier caso se guardan CSV/JSON con lo procesado hasta el momento.
    """
    cfg = {**config, "environment": get_info(), "datos_de_prueba_mock": ctx.is_mock}
    h = ctx.results.new_run(module, cfg)
    rows: list[dict] = []
    errors: list[dict] = []
    summary: dict = {"datos_de_prueba_mock": ctx.is_mock}
    status = "completed"
    try:
        body(h, rows, errors, summary)
    except Cancelled:
        status = "cancelled"
        summary["cancelado_con_resultados_parciales"] = True
    except Exception as exc:  # noqa: BLE001 - se registra; no se oculta
        status = "failed"
        errors.append({"id": "ejecucion", "error": f"{type(exc).__name__}: {exc}"})
        summary["error_fatal"] = str(exc)
    if rows:
        ctx.results.write_csv(h, "results.csv", rows)
    if status in ("completed",) and rows and figures is not None:
        try:
            figures(h, rows, summary)
        except Exception as exc:  # noqa: BLE001
            errors.append({"id": "figuras", "error": f"{type(exc).__name__}: {exc}"})
            status = "partial"
    if status == "completed" and summary.get("coverage") is not None and summary["coverage"] < 1:
        status = "partial"
    summary = {k: v for k, v in summary.items() if not k.startswith("_")}
    summary["n_rows"] = len(rows)
    summary["n_errors"] = len(errors)
    ctx.results.finish(h, status, summary, errors)
    return h


def embed_many(ctx: Context, records, model: str, detector: str, align: bool, normalization: str,
               use_cache: bool, label: str = "Embeddings") -> dict:
    """Embeddings únicos por imagen, con progreso y cancelación. Devuelve {image_id: EmbeddingResult}."""
    out = {}
    uniq = {r.image_id: r for r in records}
    if uniq:   # calentamiento no medido (no se guarda en caché): evita que la carga del modelo contamine tiempos
        first = next(iter(uniq.values()))
        ctx.extractor.embed(first.path, model, detector, align, normalization, use_cache=False)
    for i, (iid, r) in enumerate(uniq.items(), 1):
        ctx.check()
        out[iid] = ctx.extractor.embed(r.path, model, detector, align, normalization, use_cache)
        ctx.progress(i, len(uniq), f"{label} {i}/{len(uniq)}")
    return out
