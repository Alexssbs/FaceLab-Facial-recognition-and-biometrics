"""Módulo 1: verificación facial (pares), One-shot y relación con redes siamesas."""
from __future__ import annotations

import random

import numpy as np

from adapters.datasets.lfw import LFWDataset
from core.recognition_engine import identify
from core.similarity_engine import default_threshold, distance
from experiments.common import Context, embed_many, execute
from services import visualization_manager as viz
from services.metrics_engine import best_threshold, binary_metrics, latency_stats
from services.sampling import make_pairs

DEFAULTS = dict(model="Facenet", detector="mtcnn", metric="cosine", align=True, normalization="base",
                n_pos=200, n_neg=200, seed=42, use_cache=True, threshold=None, calibrate_split=True)


def run(ctx: Context, lfw_root, cfg: dict | None = None):
    c = {**DEFAULTS, **(cfg or {})}
    ds = LFWDataset(lfw_root)
    thr = c["threshold"] if c["threshold"] is not None else default_threshold(c["model"], c["metric"])
    c.update(dataset="lfw", n_images=len(ds.records), catalog_rebuilt=ds.rebuilt_catalog, threshold_used=thr,
             threshold_origin="manual" if c["threshold"] is not None else "a priori (DeepFace 0.0.105)",
             protocol="Pares positivos/negativos de LFW; positivo = misma identidad; aceptar si distancia <= umbral")

    def body(h, rows, errors, summary):
        pairs = make_pairs(ds.records, c["n_pos"], c["n_neg"], c["seed"])
        summary["pares_solicitados"] = c["n_pos"] + c["n_neg"]
        summary["pares_generados"] = len(pairs)
        emb = embed_many(ctx, [r for p in pairs for r in p[:2]], c["model"], c["detector"], c["align"],
                         c["normalization"], c["use_cache"])
        for k, (a, b, y) in enumerate(pairs):
            ctx.check()
            ea, eb = emb[a.image_id], emb[b.image_id]
            row = {"pair_id": k, "image_a": a.image_id, "image_b": b.image_id, "identity_a": a.identity,
                   "identity_b": b.identity, "model": c["model"], "detector": c["detector"],
                   "metric": c["metric"], "threshold": thr, "y_true": y,
                   "from_cache_a": ea.from_cache, "from_cache_b": eb.from_cache}
            if ea.status == "ok" and eb.status == "ok":
                d = distance(ea.vec, eb.vec, c["metric"])
                row.update(distance=d, y_pred=int(d <= thr), status="ok",
                           time_ms=sum(e.timings_ms.get("total_ms", 0) for e in (ea, eb)) or None)
            else:
                bad = ea if ea.status != "ok" else eb
                row.update(status="no_evaluable", error=bad.error)
                errors.append({"id": f"{a.image_id}|{b.image_id}", "status": bad.status, "error": bad.error})
            rows.append(row)
        ok = [r for r in rows if r["status"] == "ok"]
        summary["coverage"] = len(ok) / len(rows) if rows else 0.0
        summary["n_evaluables"], summary["n_excluidos"] = len(ok), len(rows) - len(ok)
        if not ok:
            return
        yt, yp = [r["y_true"] for r in ok], [r["y_pred"] for r in ok]
        summary["metrics_a_priori"] = binary_metrics(yt, yp)
        pos = [r["distance"] for r in ok if r["y_true"] == 1]
        neg = [r["distance"] for r in ok if r["y_true"] == 0]
        summary["dist_positivos"], summary["dist_negativos"] = latency_stats(pos), latency_stats(neg)
        real = [r["time_ms"] for r in ok if r.get("time_ms")]
        summary["tiempo_inferencia_par_ms"] = latency_stats(real)
        if c["calibrate_split"] and len(ok) >= 8 and pos and neg:
            rng = random.Random(c["seed"])
            idx = list(range(len(ok)))
            rng.shuffle(idx)
            half = len(idx) // 2
            cal, test = [ok[i] for i in idx[:half]], [ok[i] for i in idx[half:]]
            cp = [r["distance"] for r in cal if r["y_true"] == 1]
            cn = [r["distance"] for r in cal if r["y_true"] == 0]
            if cp and cn:
                t = best_threshold(cp, cn)["threshold"]
                summary["calibrado_mitad"] = {
                    "threshold": t, "n_calibracion": len(cal), "n_prueba": len(test),
                    "metrics_prueba": binary_metrics([r["y_true"] for r in test],
                                                     [int(r["distance"] <= t) for r in test]),
                    "nota": "OPTIMISTA: ambas mitades comparten identidades e imágenes. Use calibrado_por_identidad."}
        # calibración con identidades DISJUNTAS: sin fuga de identidades entre calibración y prueba
        if c["calibrate_split"] and len(ok) >= 8:
            ids = sorted({r["identity_a"] for r in ok} | {r["identity_b"] for r in ok})
            random.Random(c["seed"]).shuffle(ids)
            ga, gb = set(ids[:len(ids) // 2]), set(ids[len(ids) // 2:])
            cal = [r for r in ok if r["identity_a"] in ga and r["identity_b"] in ga]
            tst = [r for r in ok if r["identity_a"] in gb and r["identity_b"] in gb]
            cp = [r["distance"] for r in cal if r["y_true"] == 1]
            cn = [r["distance"] for r in cal if r["y_true"] == 0]
            if cp and cn and tst:
                t = best_threshold(cp, cn)["threshold"]
                summary["calibrado_por_identidad"] = {
                    "threshold": t, "identidades_calibracion": len(ga), "identidades_prueba": len(gb),
                    "n_calibracion": len(cal), "n_prueba": len(tst),
                    "pares_cruzados_excluidos": len(ok) - len(cal) - len(tst),
                    "metrics_prueba": binary_metrics([r["y_true"] for r in tst],
                                                     [int(r["distance"] <= t) for r in tst]),
                    "nota": "Umbral ajustado con unas identidades y evaluado en otras distintas; los pares que "
                            "mezclan ambos grupos se excluyen."}
        summary["_pos"], summary["_neg"] = pos, neg

    def figures(h, rows, summary):
        pos, neg = summary.pop("_pos"), summary.pop("_neg")
        title = f"Distancias de verificación – {c['model']} / {c['detector']}"
        viz.save_figure(viz.distance_histogram_fig(pos, neg, thr, title, c["metric"]), h.figures / "distancias")
        viz.save_figure(viz.confusion_matrix_fig(summary["metrics_a_priori"], ("Distinta", "Misma"),
                                                 "Matriz de confusión (verificación)"),
                        h.figures / "matriz_confusion")

    return execute(ctx, "verification", c, body, figures)


def run_oneshot(ctx: Context, lfw_root, cfg: dict | None = None):
    """One-shot: UNA foto registrada por identidad; el resto son pruebas. No hay reentrenamiento."""
    c = {**DEFAULTS, **(cfg or {}), "protocol": "Registro one-shot con embeddings preentrenados (sin reentrenar)"}
    ds = LFWDataset(lfw_root)
    thr = c["threshold"] if c["threshold"] is not None else default_threshold(c["model"], c["metric"])
    c.update(dataset="lfw", threshold_used=thr, catalog_rebuilt=ds.rebuilt_catalog)

    def body(h, rows, errors, summary):
        rng = random.Random(c["seed"])
        enrolled, tests = {}, []
        for ident, imgs in sorted(ds.identities().items()):
            imgs = sorted(imgs, key=lambda r: r.image_id)
            e = rng.choice(imgs)
            enrolled[ident] = e
            tests += [r for r in imgs if r is not e]
        emb = embed_many(ctx, list(enrolled.values()) + tests, c["model"], c["detector"], c["align"],
                         c["normalization"], c["use_cache"])
        names = [i for i in enrolled if emb[enrolled[i].image_id].status == "ok"]
        gal = np.stack([emb[enrolled[i].image_id].vec for i in names]) if names else np.zeros((0, 1))
        summary["identidades_registradas"] = len(names)
        summary["pruebas_solicitadas"] = len(tests)
        top1 = top5 = ev = acc_ok = 0
        for t in tests:
            ctx.check()
            e = emb[t.image_id]
            if e.status != "ok" or not names:
                errors.append({"id": t.image_id, "status": e.status, "error": e.error})
                rows.append({"image": t.image_id, "true_identity": t.identity, "status": "no_evaluable"})
                continue
            res = identify(e.vec, gal, names, c["model"], c["metric"], thr, top_k=5)
            ids = [x["identity"] for x in res["top_k"]]
            ev += 1
            top1 += ids[0] == t.identity
            top5 += t.identity in ids
            acc_ok += res["decision"] == t.identity
            rows.append({"image": t.image_id, "true_identity": t.identity, "top1": ids[0],
                         "top1_distance": res["top_k"][0]["distance"], "top5": "|".join(ids),
                         "correct_top1": ids[0] == t.identity, "decision_umbral": res["decision"],
                         "status": "ok"})
        summary["coverage"] = ev / len(tests) if tests else 0.0
        summary.update(n_evaluables=ev, top1_accuracy=top1 / ev if ev else None,
                       top5_accuracy=top5 / ev if ev else None,
                       aceptadas_correctas_con_umbral=acc_ok / ev if ev else None,
                       azar_top1=1 / len(names) if names else None)

    def figures(h, rows, summary):
        fig = viz.bar_compare_fig(["Top-1", "Top-5", "Azar (top-1)"],
                                  {"Exactitud": [summary["top1_accuracy"], summary["top5_accuracy"],
                                                 summary["azar_top1"]]}, "Exactitud",
                                  "Evaluación One-shot (1 foto registrada por identidad)")
        viz.save_figure(fig, h.figures / "oneshot_exactitud")

    return execute(ctx, "verification", c, body, figures)
