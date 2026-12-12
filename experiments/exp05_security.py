"""Módulo 5: simulación de control de acceso, anti-spoofing (CelebA-Spoof) y exploración con deepfakes.

Simulación académica: NO es un sistema certificado ni controla ningún dispositivo real.
"""
from __future__ import annotations

import random
from collections import Counter

import numpy as np

from adapters.datasets.lfw import LFWDataset
from adapters.datasets.spoof import CelebASpoofDataset, DeepfakeDataset
from core.antispoofing_engine import PROTOCOLS
from core.similarity_engine import default_threshold
from core.verification_engine import verify
from experiments.common import Context, embed_many, execute
from services import visualization_manager as viz
from services.metrics_engine import binary_metrics, latency_stats, pad_metrics

LIMITES = ("Los ataques de presentación y los deepfakes son problemas distintos. Un modelo puede detectar fotos "
           "impresas o pantallas y fallar ante manipulaciones digitales. Un rostro generado por IA no implica una "
           "identidad sintética fraudulenta. La autenticidad de una identidad exige controles de registro y "
           "validación adicionales. Imágenes estáticas no equivalen a una prueba de vitalidad en tiempo real. "
           "Esta aplicación no demuestra la viabilidad en hardware embebido; los tiempos son de este equipo.")


def decide_access(ctx: Context, ref_path, test_path, model="Facenet", detector="mtcnn", metric="cosine",
                  threshold=None, spoof_protocol="redeteccion", spoof_detector="yolov8n",
                  require_antispoof=True, use_cache=True) -> dict:
    """Flujo: detección -> anti-spoofing -> verificación. Ante duda o error: DENEGADO (denegación segura)."""
    import time
    t0 = time.perf_counter()
    thr = default_threshold(model, metric) if threshold is None else threshold
    out = {"access": "DENEGADO", "reason_code": None, "reason": None, "detection_status": None,
           "antispoof_status": None, "antispoof_score": None, "is_real": None, "distance": None,
           "threshold": thr, "n_faces": None}

    def finish(code, reason):
        out.update(reason_code=code, reason=reason, time_ms=(time.perf_counter() - t0) * 1000)
        return out
    ref = ctx.extractor.embed(ref_path, model, detector, use_cache=use_cache)
    if ref.status != "ok":
        out["detection_status"] = f"referencia:{ref.status}"
        return finish("referencia_invalida", f"La imagen de referencia no es utilizable ({ref.error}).")
    te = ctx.extractor.embed(test_path, model, detector, use_cache=use_cache)
    out.update(detection_status=te.status, n_faces=te.n_faces)
    if te.status == "no_face":
        return finish("sin_rostro", "No se detectó ningún rostro en la imagen de prueba.")
    if te.status == "error":
        return finish("error_inferencia", f"Error de procesamiento (indeterminado → denegado): {te.error}")
    if te.n_faces > 1:
        return finish("multiples_rostros", f"Se detectaron {te.n_faces} rostros; el flujo exige uno (indeterminado → denegado).")
    if require_antispoof:
        sp = ctx.spoof.analyze(test_path, spoof_protocol, spoof_detector)
        out.update(antispoof_status=sp.status, antispoof_score=sp.score, is_real=sp.is_real)
        if sp.status != "ok":
            return finish("antispoof_no_concluyente", f"El anti-spoofing no pudo concluir ({sp.error}).")
        if not sp.is_real:
            return finish("posible_ataque", "El anti-spoofing clasificó la presentación como posible ataque.")
    v = verify(ref.vec, te.vec, model, metric, thr)
    out["distance"] = v.distance
    if not v.verified:
        return finish("identidad_no_coincide", f"Distancia {v.distance:.3f} > umbral {thr:.3f}: identidad no coincide.")
    out["access"] = "PERMITIDO"
    return finish("verificado", f"Rostro único, presentación genuina y distancia {v.distance:.3f} ≤ umbral {thr:.3f}.")


def run_access_simulation(ctx: Context, lfw_root, cfg: dict | None = None):
    c = {"model": "Facenet", "detector": "mtcnn", "metric": "cosine", "threshold": None, "n_genuine": 100,
         "n_impostor": 100, "seed": 42, "spoof_protocol": "redeteccion", "spoof_detector": "yolov8n",
         "require_antispoof": True, **(cfg or {})}
    ds = LFWDataset(lfw_root)
    c.update(dataset="lfw", limites=LIMITES, protocol="Simulación académica: 1 referencia autorizada por identidad")

    def body(h, rows, errors, summary):
        rng = random.Random(c["seed"])
        ids = ds.identities()
        enrolled = {i: rng.choice(sorted(v, key=lambda r: r.image_id)) for i, v in sorted(ids.items())}
        trials = []
        for _ in range(c["n_genuine"]):
            i = rng.choice(sorted(ids))
            cand = [r for r in ids[i] if r is not enrolled[i]]
            if cand:
                trials.append(("genuino", i, rng.choice(cand)))
        for _ in range(c["n_impostor"]):
            i, j = rng.sample(sorted(ids), 2) if len(ids) > 1 else (None, None)
            if i is not None:
                trials.append(("impostor", i, rng.choice(ids[j])))
        for k, (kind, claimed, t) in enumerate(trials, 1):
            ctx.check()
            r = decide_access(ctx, enrolled[claimed].path, t.path, c["model"], c["detector"], c["metric"],
                              c["threshold"], c["spoof_protocol"], c["spoof_detector"], c["require_antispoof"])
            rows.append({"trial": k, "tipo": kind, "identidad_reclamada": claimed, "imagen_prueba": t.image_id,
                         "identidad_real": t.identity, **{x: r[x] for x in (
                             "access", "reason_code", "reason", "detection_status", "antispoof_status",
                             "antispoof_score", "distance", "threshold", "time_ms")}})
            ctx.progress(k, len(trials), f"Intento {k}/{len(trials)}")
        g = [r for r in rows if r["tipo"] == "genuino"]
        im = [r for r in rows if r["tipo"] == "impostor"]
        summary.update(
            intentos_genuinos=len(g), intentos_impostores=len(im),
            genuinos_permitidos=sum(r["access"] == "PERMITIDO" for r in g),
            impostores_permitidos=sum(r["access"] == "PERMITIDO" for r in im),
            tasa_falso_rechazo_simulada=(sum(r["access"] == "DENEGADO" for r in g) / len(g)) if g else None,
            tasa_falsa_aceptacion_simulada=(sum(r["access"] == "PERMITIDO" for r in im) / len(im)) if im else None,
            motivos_genuinos=dict(Counter(r["reason_code"] for r in g)),
            motivos_impostores=dict(Counter(r["reason_code"] for r in im)),
            tiempo_ms=latency_stats([r["time_ms"] for r in rows]), coverage=1.0, limites=LIMITES)

    def figures(h, rows, summary):
        codes = sorted({r["reason_code"] for r in rows})
        viz.save_figure(viz.bar_compare_fig(codes, {
            "Genuinos": [sum(r["reason_code"] == k and r["tipo"] == "genuino" for r in rows) for k in codes],
            "Impostores": [sum(r["reason_code"] == k and r["tipo"] == "impostor" for r in rows) for k in codes]},
            "N.º de intentos", "Distribución de decisiones de la simulación de acceso"),
            h.figures / "distribucion_decisiones")

    return execute(ctx, "access_simulation", c, body, figures)


def _classification_run(ctx, module, ds, root, cfg, positive_note, with_pad):
    """Evalúa anti-spoofing sobre un dataset binario. Positivo = ataque/manipulada (ds.positive_class)."""
    pos = ds.positive_class
    c = {"protocol": "redeteccion", "detector": "yolov8n", **(cfg or {})}
    if c["protocol"] not in PROTOCOLS:
        raise ValueError(f"Protocolo desconocido: {c['protocol']}")
    c.update(dataset=ds.name, protocolo_descripcion=PROTOCOLS[c["protocol"]], clase_positiva=pos,
             clase_negativa=ds.negative_class, mapa_etiquetas=ds.label_map, nota=positive_note,
             prediccion_positiva="is_real == False (según DeepFace anti_spoofing)")

    def body(h, rows, errors, summary):
        recs = ds.records
        if recs:                                   # calentamiento: la 1.ª inferencia incluye carga del modelo
            ctx.spoof.analyze(recs[0].path, c["protocol"], c["detector"])
        for i, r in enumerate(recs, 1):
            ctx.check()
            res = ctx.spoof.analyze(r.path, c["protocol"], c["detector"])
            row = {"image_id": r.image_id, "label": r.label, "y_true": int(r.label == pos), "status": res.status,
                   "is_real_pred": res.is_real, "score": res.score, "time_ms": res.ms, "n_faces": res.n_faces,
                   "protocol": c["protocol"]}
            if res.status == "ok":
                row["y_pred"] = int(not res.is_real)
            else:
                row["error"] = res.error
                errors.append({"id": r.image_id, "status": res.status, "error": res.error})
            rows.append(row)
            ctx.progress(i, len(recs), f"{i}/{len(recs)}")
        ok = [r for r in rows if r["status"] == "ok"]
        summary.update(n_total=len(rows), n_evaluables=len(ok), coverage=len(ok) / len(rows) if rows else 0.0,
                       sin_rostro=sum(r["status"] == "no_face" for r in rows),
                       errores_inferencia=sum(r["status"] == "error" for r in rows),
                       distribucion_clases=dict(Counter(r["label"] for r in rows)),
                       tiempo_ms=latency_stats([r["time_ms"] for r in rows]), limites=LIMITES)
        if ok:
            yt, yp = [r["y_true"] for r in ok], [r["y_pred"] for r in ok]
            summary["metrics"] = binary_metrics(yt, yp)
            if with_pad:
                summary["metrics"].pop("far", None)      # términos de verificación: aquí equivaldrían a BPCER/APCER
                summary["metrics"].pop("frr", None)
                summary["pad"] = {**pad_metrics(yt, yp), "nota": "APCER agregado (sin tipos de ataque); "
                                  "no es una evaluación certificada según ISO/IEC 30107-3."}

    def figures(h, rows, summary):
        ok = [r for r in rows if r["status"] == "ok"]
        viz.save_figure(viz.confusion_matrix_fig(summary["metrics"], (ds.negative_class, pos),
                                                 f"Matriz de confusión – {ds.name} ({c['protocol']})"),
                        h.figures / "matriz_confusion")
        if with_pad and summary["pad"]["acer"] is not None:
            p = summary["pad"]
            viz.save_figure(viz.bar_compare_fig(["APCER", "BPCER", "ACER"], {"Tasa": [p["apcer"], p["bpcer"], p["acer"]]},
                                                "Tasa de error (0–1)", f"APCER / BPCER / ACER – {ds.name}"),
                            h.figures / "apcer_bpcer_acer")
        sc = {k: [r["score"] for r in ok if r["label"] == k and r["score"] is not None] for k in (ds.negative_class, pos)}
        if all(sc.values()):
            viz.save_figure(viz.boxplot_fig(sc, "Score anti-spoofing (de DeepFace)", "Scores por clase real",
                                            "Clase real"), h.figures / "scores_por_clase")
        if not with_pad:
            wrong = [r for r in ok if r["y_true"] == 1 and r["y_pred"] == 0]
            ctx.results.write_csv(h, "fake_clasificadas_como_genuinas.csv", wrong)
            _examples_grid(wrong, {r.image_id: r.path for r in ds.records}, h.figures / "ejemplos_fake_como_genuinas")
    return execute(ctx, module, c, body, figures)


def _examples_grid(wrong, paths, base, n=12):
    from PIL import Image
    sel = wrong[:n]
    if not sel:
        return
    tiles = [Image.open(paths[r["image_id"]]).convert("RGB").resize((130, 130)) for r in sel]
    cols = min(6, len(tiles))
    rws = (len(tiles) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * 130, rws * 130), "white")
    for i, t in enumerate(tiles):
        canvas.paste(t, ((i % cols) * 130, (i // cols) * 130))
    canvas.save(str(base) + ".png", dpi=(300, 300))


def run_antispoofing(ctx: Context, celeba_root, cfg: dict | None = None):
    return _classification_run(ctx, "antispoofing", CelebASpoofDataset(celeba_root), celeba_root, cfg,
                               "Positivo = ataque (spoof). Imágenes ya recortadas.", with_pad=True)


def run_deepfake(ctx: Context, deepfake_root, cfg: dict | None = None):
    return _classification_run(ctx, "deepfake", DeepfakeDataset(deepfake_root), deepfake_root, cfg,
                               "EXPLORATORIO, fuera del dominio de un detector de ataques de presentación. "
                               "Positivo = fake. No se reportan APCER/BPCER. DeepFace NO es un detector de deepfakes.",
                               with_pad=False)
