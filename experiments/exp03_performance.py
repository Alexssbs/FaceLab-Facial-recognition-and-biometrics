"""Módulo 3: verificación 1:1 frente a reconocimiento 1:N (tiempos y exactitud)."""
from __future__ import annotations

import random
import time

import numpy as np

from adapters.datasets.lfw import LFWDataset
from core.recognition_engine import identify
from core.verification_engine import verify
from experiments.common import Context, embed_many, execute
from services import visualization_manager as viz
from services.metrics_engine import latency_stats
from services.sampling import build_gallery, split_query_reference

DEFAULTS = dict(model="Facenet", detector="mtcnn", metric="cosine", align=True, normalization="base",
                gallery_sizes=[5, 10, 25, 50, 100, 200], repetitions=30, inner_repeats=50, warmup=5,
                seed=42, use_cache=True, include_full_pipeline=True, threshold=None)
STAGES = ("lectura_ms", "deteccion_alineacion_ms", "embedding_ms")


def run(ctx: Context, lfw_root, cfg: dict | None = None):
    c = {**DEFAULTS, **(cfg or {})}
    ds = LFWDataset(lfw_root)
    c.update(dataset="lfw", catalog_rebuilt=ds.rebuilt_catalog, hardware_nota="Tiempos de ESTE equipo (no de un sistema embebido).",
             protocol=("A) comparación/búsqueda sobre embeddings precalculados (media de `inner_repeats` operaciones por "
                       "repetición para reducir ruido del temporizador); B) tiempo completo = procesamiento de la imagen "
                       "de consulta (inferencia real, sin caché) + comparación/búsqueda. El procesamiento de la consulta "
                       "es idéntico en 1:1 y 1:N y se mide una vez por repetición."),
             timer="time.perf_counter_ns", gpu_sync="no aplica (onnxruntime CPU) salvo que el proveedor sea GPU")

    def body(h, rows, errors, summary):
        queries, refs = split_query_reference(ds.records, c["seed"])
        emb = embed_many(ctx, queries + refs, c["model"], c["detector"], c["align"], c["normalization"],
                         c["use_cache"], label="Preparación de galería")
        real = [e.timings_ms.get("total_ms", 0.0) for e in emb.values() if e.status == "ok" and not e.from_cache]
        summary["preparacion_galeria"] = {
            "n_imagenes": len(emb), "desde_cache": sum(e.from_cache for e in emb.values()),
            "inferencia_real_n": len(real), "inferencia_real_total_ms": float(sum(real)),
            "nota": "Coste de preparar la galería, separado del coste de consulta."}
        ok_ids = {i for i, e in emb.items() if e.status == "ok"}
        for i, e in emb.items():
            if e.status != "ok":
                errors.append({"id": i, "status": e.status, "error": e.error})
        refs_ok = [r for r in refs if r.image_id in ok_ids]
        queries_ok = [q for q in queries if q.image_id in ok_ids]
        if not queries_ok or not refs_ok:
            raise RuntimeError("No hay suficientes embeddings válidos para ejecutar el benchmark.")
        order = list(queries_ok)
        random.Random(c["seed"]).shuffle(order)
        reps = c["repetitions"]
        qs = [order[r % len(order)] for r in range(reps)]
        thr = c["threshold"]
        # calentamiento (no medido)
        g0 = build_gallery(refs_ok, qs[0], c["gallery_sizes"][0], c["seed"])
        v0 = np.stack([emb[r.image_id].vec for r in g0.items])
        for _ in range(c["warmup"]):
            identify(emb[qs[0].image_id].vec, v0, [r.identity for r in g0.items], c["model"], c["metric"], thr)
            verify(emb[qs[0].image_id].vec, v0[0], c["model"], c["metric"], thr)
        # procesamiento completo de la consulta: inferencia REAL, una vez por repetición
        front: list[dict | None] = []
        if c["include_full_pipeline"]:
            ctx.extractor.embed(qs[0].path, c["model"], c["detector"], c["align"], c["normalization"], use_cache=False)
            for r, q in enumerate(qs, 1):
                ctx.check()
                e = ctx.extractor.embed(q.path, c["model"], c["detector"], c["align"], c["normalization"],
                                        use_cache=False)
                if e.status == "ok":
                    front.append({**e.timings_ms, "vec": e.vec})
                else:
                    front.append(None)
                    errors.append({"id": f"consulta:{q.image_id}", "status": e.status, "error": e.error})
                ctx.progress(r, reps, f"Procesamiento completo de consulta {r}/{reps}")
        k = c["inner_repeats"]
        for size in c["gallery_sizes"]:
            for r, q in enumerate(qs):
                ctx.check()
                fr = front[r] if front else None
                g = build_gallery(refs_ok, q, size, c["seed"])
                vecs = np.stack([emb[x.image_id].vec for x in g.items])
                labels = [x.identity for x in g.items]
                qv = fr["vec"] if fr else emb[q.image_id].vec
                claimed = next((v for x, v in zip(g.items, vecs) if x.identity == q.identity), vecs[0])
                t0 = time.perf_counter_ns()
                for _ in range(k):
                    verify(qv, claimed, c["model"], c["metric"], thr)
                t1 = time.perf_counter_ns()
                cmp_ns = rank_ns = 0.0
                for _ in range(k):
                    res = identify(qv, vecs, labels, c["model"], c["metric"], thr)
                    cmp_ns += res["compare_ms"]
                    rank_ns += res["rank_ms"]
                t2 = time.perf_counter_ns()
                ver_ms, ident_ms = (t1 - t0) / 1e6 / k, (t2 - t1) / 1e6 / k
                row = {"gallery_size": size, "n_embeddings": g.n_embeddings, "n_identities": g.n_identities,
                       "rep": r, "query": q.image_id, "true_identity": q.identity, "inner_repeats": k,
                       "verificacion_1a1_ms": ver_ms, "busqueda_1aN_ms": ident_ms,
                       "busqueda_compare_ms": cmp_ns / k, "busqueda_rank_ms": rank_ns / k,
                       "decision": res["decision"], "correct_top1": res["top_k"][0]["identity"] == q.identity,
                       "identidad_en_galeria": g.has_true_identity, "embeddings_desde_cache": False}
                if fr:
                    fe = sum(fr[s] for s in STAGES)
                    row.update({s: fr[s] for s in STAGES}, procesamiento_consulta_ms=fe,
                               total_1a1_ms=fe + ver_ms, total_1aN_ms=fe + ident_ms)
                rows.append(row)
        summary["coverage"] = (sum(f is not None for f in front) / len(front)) if front else 1.0
        per = {}
        for size in c["gallery_sizes"]:
            rs = [x for x in rows if x["gallery_size"] == size]
            d = {"verificacion_1a1_ms": latency_stats([x["verificacion_1a1_ms"] for x in rs]),
                 "busqueda_1aN_ms": latency_stats([x["busqueda_1aN_ms"] for x in rs]),
                 "top1_accuracy": float(np.mean([x["correct_top1"] for x in rs])) if rs else None,
                 "n_embeddings": rs[0]["n_embeddings"] if rs else 0,
                 "n_identities_media": float(np.mean([x["n_identities"] for x in rs])) if rs else 0}
            if c["include_full_pipeline"]:
                ws = [x for x in rs if "total_1aN_ms" in x]
                d["total_1a1_ms"] = latency_stats([x["total_1a1_ms"] for x in ws])
                d["total_1aN_ms"] = latency_stats([x["total_1aN_ms"] for x in ws])
                d["procesamiento_consulta_ms"] = latency_stats([x["procesamiento_consulta_ms"] for x in ws])
            per[str(size)] = d
        summary["por_tamano_galeria"] = per
        big = per[str(c["gallery_sizes"][-1])]
        if "procesamiento_consulta_ms" in big and big["procesamiento_consulta_ms"]["mean"]:
            fe, s1n, s11 = (big["procesamiento_consulta_ms"]["mean"], big["busqueda_1aN_ms"]["mean"],
                            big["verificacion_1a1_ms"]["mean"])
            summary["observacion"] = (
                f"Con {big['n_embeddings']} embeddings, la búsqueda 1:N tomó {s1n:.4f} ms (media) frente a "
                f"{s11:.4f} ms de la comparación 1:1, y el procesamiento de la imagen de consulta tomó {fe:.1f} ms. "
                f"La búsqueda representó {100 * s1n / (fe + s1n):.4f} % del tiempo total 1:N. "
                "Estos valores son los medidos; no se ajustaron para favorecer una conclusión.")
        summary["_box"] = {str(s): [x["total_1aN_ms"] if "total_1aN_ms" in x else x["busqueda_1aN_ms"]
                                    for x in rows if x["gallery_size"] == s] for s in c["gallery_sizes"]}

    def figures(h, rows, summary):
        sizes = c["gallery_sizes"]
        per = summary["por_tamano_galeria"]
        g = lambda key, f: [per[str(s)][key][f] for s in sizes]
        viz.save_figure(viz.line_fig(sizes, {
            "Búsqueda 1:N": (g("busqueda_1aN_ms", "mean"), g("busqueda_1aN_ms", "std")),
            "Comparación 1:1": (g("verificacion_1a1_ms", "mean"), g("verificacion_1a1_ms", "std"))},
            "Tamaño de la galería (n.º de embeddings)", "Tiempo (ms)",
            "Tiempo de comparación/búsqueda sobre embeddings precalculados"), h.figures / "tiempo_vs_galeria")
        if c["include_full_pipeline"]:
            viz.save_figure(viz.line_fig(sizes, {
                "Total 1:N": (g("total_1aN_ms", "mean"), g("total_1aN_ms", "std")),
                "Total 1:1": (g("total_1a1_ms", "mean"), g("total_1a1_ms", "std"))},
                "Tamaño de la galería (n.º de embeddings)", "Tiempo (ms)",
                "Tiempo completo por consulta: 1:1 frente a 1:N"), h.figures / "total_1a1_vs_1aN")
            st = {s[:-3]: np.mean([x[s] for x in rows if s in x]) for s in STAGES}
            big = per[str(sizes[-1])]
            names = ["Lectura", "Detección+alineación", "Embedding", "Comparación 1:1", "Búsqueda 1:N"]
            vals = list(st.values()) + [big["verificacion_1a1_ms"]["mean"], big["busqueda_1aN_ms"]["mean"]]
            viz.save_figure(viz.bar_compare_fig(names, {"Tiempo medio (ms)": vals}, "Tiempo medio (ms)",
                                                "Tiempo por etapa (galería máxima)"), h.figures / "tiempos_por_etapa")
        viz.save_figure(viz.boxplot_fig(summary.pop("_box"), "Latencia (ms)",
                                        "Distribución de la latencia 1:N por tamaño de galería",
                                        "Tamaño de la galería"), h.figures / "boxplot_latencia")

    return execute(ctx, "performance", c, body, figures)
