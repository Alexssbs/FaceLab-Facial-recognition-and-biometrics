"""Módulo 2: DeepFace vs FaceNet con las MISMAS tripletas (anchor, positive, negative)."""
from __future__ import annotations

import random

import numpy as np

from adapters.datasets.lfw import LFWDataset
from core.similarity_engine import distance
from experiments.common import Context, embed_many, execute
from services import visualization_manager as viz
from services.metrics_engine import l2_normalize, latency_stats
from services.sampling import make_triplets

DEFAULTS = dict(models=["DeepFace", "Facenet"], detector="mtcnn", metric="cosine", align=True,
                normalization="base", n_triplets=200, seed=42, margin=0.2, pca_identities=10,
                timing_samples=20, use_cache=True)
NOTE = ("Las distancias de modelos distintos viven en espacios distintos y NO son comparables entre sí; "
        "una distancia numérica menor no implica que un modelo sea mejor. La pérdida de tripleta es una "
        "demostración ilustrativa del objetivo de entrenamiento de FaceNet, no una ejecución de su entrenamiento.")


def triplet_loss(a: np.ndarray, p: np.ndarray, n: np.ndarray, margin: float) -> float:
    """max(0, ||f(a)-f(p)||² - ||f(a)-f(n)||² + α) con embeddings L2-normalizados (formulación FaceNet)."""
    a, p, n = l2_normalize(a), l2_normalize(p), l2_normalize(n)
    return float(max(0.0, np.sum((a - p) ** 2) - np.sum((a - n) ** 2) + margin))


def pca_2d(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xc = x - x.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    var = s ** 2 / max(1, len(x) - 1)
    return xc @ vt[:2].T, var[:2] / var.sum() if var.sum() > 0 else np.zeros(2)


def run(ctx: Context, lfw_root, cfg: dict | None = None):
    c = {**DEFAULTS, **(cfg or {})}
    if "Facenet" not in c["models"] or "DeepFace" not in c["models"]:
        raise ValueError("El experimento requiere los modelos obligatorios 'DeepFace' y 'Facenet'.")
    ds = LFWDataset(lfw_root)
    c.update(dataset="lfw", catalog_rebuilt=ds.rebuilt_catalog, nota_metodologica=NOTE,
             protocol="Mismas tripletas para todos los modelos; correcta si d(a,p) < d(a,n)")

    def body(h, rows, errors, summary):
        trip = make_triplets(ds.records, c["n_triplets"], c["seed"])
        summary.update(tripletas_solicitadas=c["n_triplets"], tripletas_generadas=len(trip))
        per_model: dict[str, list[dict]] = {}
        for m in c["models"]:
            emb = embed_many(ctx, [r for t in trip for r in t], m, c["detector"], c["align"],
                             c["normalization"], c["use_cache"], label=f"{m}")
            mrows = []
            for k, (a, p, n) in enumerate(trip):
                ctx.check()
                ea, ep, en = emb[a.image_id], emb[p.image_id], emb[n.image_id]
                row = {"triplet_id": k, "anchor": a.image_id, "positive": p.image_id, "negative": n.image_id,
                       "identity_anchor": a.identity, "identity_negative": n.identity, "model": m,
                       "detector": c["detector"], "metric": c["metric"]}
                bad = [e for e in (ea, ep, en) if e.status != "ok"]
                if bad:
                    row.update(status="no_evaluable", error=bad[0].error)
                    errors.append({"id": f"{m}:{k}", "status": bad[0].status, "error": bad[0].error})
                else:
                    dap, dan = distance(ea.vec, ep.vec, c["metric"]), distance(ea.vec, en.vec, c["metric"])
                    row.update(dim=len(ea.vec), d_anchor_positive=dap, d_anchor_negative=dan, diff=dan - dap,
                               correct=dap < dan, status="ok",
                               triplet_loss_ilustrativa=triplet_loss(ea.vec, ep.vec, en.vec, c["margin"]),
                               margin=c["margin"])
                mrows.append(row)
            per_model[m] = mrows
            rows.extend(mrows)
        ids_ok = [set(r["triplet_id"] for r in v if r["status"] == "ok") for v in per_model.values()]
        common = set.intersection(*ids_ok) if ids_ok else set()
        stats = {}
        for m, v in per_model.items():
            ok = [r for r in v if r["status"] == "ok"]
            okc = [r for r in ok if r["triplet_id"] in common]
            stats[m] = {"dim": ok[0]["dim"] if ok else None, "n_evaluables": len(ok),
                        "cobertura": len(ok) / len(v) if v else 0.0,
                        "pct_ordenadas_correctamente": (sum(r["correct"] for r in ok) / len(ok)) if ok else None,
                        "pct_correctas_en_tripletas_comunes": (sum(r["correct"] for r in okc) / len(okc)) if okc else None,
                        "d_ap": latency_stats([r["d_anchor_positive"] for r in ok]),
                        "d_an": latency_stats([r["d_anchor_negative"] for r in ok])}
        summary.update(por_modelo=stats, tripletas_comunes=len(common),
                       coverage=min((s["cobertura"] for s in stats.values()), default=0.0), nota=NOTE)
        summary["_box"] = {f"{m}\n{k}": [r[col] for r in per_model[m] if r["status"] == "ok"]
                           for m in per_model for k, col in (("d(a,p)", "d_anchor_positive"),
                                                              ("d(a,n)", "d_anchor_negative"))}
        # tiempos de inferencia REAL (sin caché) sobre una muestra reproducible de imágenes
        rng = random.Random(c["seed"])
        uniq = sorted({r.image_id: r for t in trip for r in t}.values(), key=lambda r: r.image_id)
        sample = rng.sample(uniq, min(c["timing_samples"], len(uniq)))
        timing = {}
        for m in c["models"]:
            vals: dict[str, list[float]] = {"embedding_ms": [], "deteccion_alineacion_ms": [], "total_ms": []}
            for i, r in enumerate(sample, 1):
                ctx.check()
                e = ctx.extractor.embed(r.path, m, c["detector"], c["align"], c["normalization"], use_cache=False)
                if e.status == "ok":
                    for k in vals:
                        if k in e.timings_ms:
                            vals[k].append(e.timings_ms[k])
                ctx.progress(i, len(sample), f"Tiempos de inferencia {m} {i}/{len(sample)}")
            timing[m] = {k: latency_stats(v) for k, v in vals.items()}
        summary["tiempos_inferencia_real"] = timing
        # PCA por modelo (espacios separados)
        rng2 = random.Random(c["seed"])
        multi = {k: v for k, v in ds.identities().items() if len(v) >= 2}
        chosen = rng2.sample(sorted(multi), min(c["pca_identities"], len(multi)))
        recs = [r for i in chosen for r in multi[i]]
        pca = {}
        for m in c["models"]:
            emb = embed_many(ctx, recs, m, c["detector"], c["align"], c["normalization"], c["use_cache"],
                             label=f"PCA {m}")
            ok = [r for r in recs if emb[r.image_id].status == "ok"]
            if len(ok) >= 3:
                pts, var = pca_2d(np.stack([emb[r.image_id].vec for r in ok]))
                pca[m] = (pts, [r.identity for r in ok], var)
                ctx.results.write_csv(h, f"pca_{m}.csv", [{"image": r.image_id, "identity": r.identity,
                                                           "pc1": float(pts[i, 0]), "pc2": float(pts[i, 1])}
                                                          for i, r in enumerate(ok)])
                summary.setdefault("pca_varianza_explicada", {})[m] = [float(v) for v in var]
        summary["_pca"] = pca

    def figures(h, rows, summary):
        st = summary["por_modelo"]
        viz.save_figure(viz.bar_compare_fig(list(st), {"% tripletas correctas": [
            None if s["pct_ordenadas_correctamente"] is None else 100 * s["pct_ordenadas_correctamente"]
            for s in st.values()]}, "Tripletas con d(a,p) < d(a,n) (%)",
            "Tripletas correctamente ordenadas por modelo"), h.figures / "tripletas_correctas")
        viz.save_figure(viz.boxplot_fig(summary.pop("_box"), f"Distancia ({c['metric']})",
                                        "Distancias anchor-positive y anchor-negative (cada modelo en su propio espacio)"),
                        h.figures / "distancias_ap_an")
        for m, (pts, labs, var) in summary.pop("_pca", {}).items():
            viz.save_figure(viz.scatter_groups_fig(
                pts, labs, f"Proyección PCA de embeddings – {m}", f"PC1 ({100 * var[0]:.1f} % var.)",
                f"PC2 ({100 * var[1]:.1f} % var.)"), h.figures / f"pca_{m}")

    return execute(ctx, "architectures", c, body, figures)
