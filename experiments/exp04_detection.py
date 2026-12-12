"""Módulo 4: comparación de detectores faciales sobre WIDER FACE."""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np

from adapters.datasets.wider import WiderFaceDataset
from core.face_detector import get_detector, read_image_bgr
from core.types import BackendUnavailable
from experiments.common import Context, execute
from services import visualization_manager as viz
from services.metrics_engine import average_precision, detection_prf, latency_stats, match_detections

DEFAULTS = dict(detectors=["mtcnn", "yolov8n", "retinaface", "mediapipe"], iou_thr=0.5, warmup=1,
                categories=None, annotated_per_category=1)
COLORS = {"mtcnn": (255, 120, 0), "yolov8n": (0, 0, 255), "retinaface": (200, 0, 200), "mediapipe": (0, 160, 255)}


def run(ctx: Context, wider_root, cfg: dict | None = None):
    c = {**DEFAULTS, **(cfg or {})}
    ds = WiderFaceDataset(wider_root)
    imgs = [i for i in ds.images if not c["categories"] or i.category in c["categories"]]
    c.update(dataset="wider_face", n_images=len(imgs), bbox_format_interna="xyxy",
             politica_ignorados=("Anotaciones con invalid=1 (y dimensiones positivas) son regiones ignoradas: una "
                                 "predicción sin pareja que las solape con IoU >= umbral no cuenta como FP."),
             emparejamiento="Uno a uno, voraz por confianza decreciente, IoU >= umbral",
             landmarks="Solo visualización; no hay GT de landmarks, no se evalúan",
             fps_nota="FPS = 1000 / tiempo medio de detect(); rendimiento ESTIMADO en este equipo",
             ap_nota="AP50 de clase única, interpolación de todos los puntos; la curva está truncada por el umbral "
                     "de confianza propio de cada detector. No es mAP multiclase.")
    factory = ctx.detector_factory or get_detector

    def body(h, rows, errors, summary):
        dets, unavailable = {}, {}
        for name in c["detectors"]:
            try:
                dets[name] = factory(name)
            except BackendUnavailable as exc:
                unavailable[name] = str(exc)
                errors.append({"id": f"detector:{name}", "status": "no_disponible", "error": str(exc)})
        summary["detectores_no_disponibles"] = unavailable
        summary["config_detectores"] = {n: d.config for n, d in dets.items()}
        if not dets:
            raise RuntimeError("Ningún detector está disponible.")
        samples: dict = defaultdict(dict)
        first_cat: dict = {}
        agg = {n: {"scored": [], "ious": [], "n_gt": 0} for n in dets}
        total = len(imgs) * len(dets)
        done = 0
        for name, det in dets.items():
            try:                                          # calentamiento sin medir
                for _ in range(c["warmup"]):
                    det.detect(read_image_bgr(imgs[0].path))
            except Exception:  # noqa: BLE001 - el fallo real se registra por imagen abajo
                pass
            for im in imgs:
                ctx.check()
                done += 1
                ctx.progress(done, total, f"{name}: {im.path.name}")
                row = {"image_id": im.image_id, "file": im.path.name, "category": im.category,
                       "detector": name, "n_gt": len(im.valid_boxes), "n_ignored": len(im.ignore_boxes)}
                try:
                    img = read_image_bgr(im.path)
                    t0 = time.perf_counter_ns()
                    out = det.detect(img)
                    ms = (time.perf_counter_ns() - t0) / 1e6
                except Exception as exc:  # noqa: BLE001 - error de inferencia != imagen sin detecciones
                    row.update(status="error", error=f"{type(exc).__name__}: {exc}")
                    errors.append({"id": f"{name}:{im.path.name}", "status": "error", "error": row["error"]})
                    rows.append(row)
                    continue
                boxes = [d.bbox_xyxy for d in out]
                scores = [d.confidence for d in out]
                m = match_detections(boxes, [s if s is not None else 1.0 for s in scores],
                                     im.valid_boxes, im.ignore_boxes, c["iou_thr"])
                row.update(status="ok", n_pred=len(out), tp=m["tp"], fp=m["fp"], fn=m["fn"],
                           ignored_preds=m["ignored_predictions"], mean_iou=m["mean_iou"], time_ms=ms)
                rows.append(row)
                a = agg[name]
                a["n_gt"] += len(im.valid_boxes)
                a["ious"] += [x[2] for x in m["matches"]]
                tp_idx = {x[0] for x in m["matches"]}
                for i in range(len(out)):
                    if i in m["fp_indices"] or i in tp_idx:
                        a["scored"].append((scores[i], i in tp_idx))
                if im.category not in first_cat or first_cat[im.category] == im.image_id:
                    first_cat[im.category] = im.image_id
                    samples[im.image_id][name] = (img, out, m)
        ok_rows = [r for r in rows if r["status"] == "ok"]
        # cobertura = imágenes sin error x fracción de detectores solicitados que estuvieron disponibles
        summary["coverage"] = (len(ok_rows) / len(rows) if rows else 0.0) * len(dets) / len(c["detectors"])

        def prf(rs):
            return detection_prf(sum(r["tp"] for r in rs), sum(r["fp"] for r in rs), sum(r["fn"] for r in rs))
        glob, cats = {}, {}
        for n in dets:
            rs = [r for r in ok_rows if r["detector"] == n]
            lat = latency_stats([r["time_ms"] for r in rs])
            sc = agg[n]["scored"]
            has_scores = all(s is not None for s, _ in sc)
            glob[n] = {**prf(rs), "n_imagenes_ok": len(rs),
                       "n_errores_inferencia": sum(r["status"] == "error" for r in rows if r["detector"] == n),
                       "n_imagenes_sin_detecciones": sum(r["n_pred"] == 0 for r in rs),
                       "rostros_anotados_validos": sum(r["n_gt"] for r in rs),
                       "rostros_detectados": sum(r["n_pred"] for r in rs),
                       "iou_medio_coincidencias": float(np.mean(agg[n]["ious"])) if agg[n]["ious"] else None,
                       "latencia_ms": lat, "fps_estimado": 1000 / lat["mean"] if lat["mean"] else None,
                       "ap50": average_precision(sc, agg[n]["n_gt"]) if has_scores else None}
            cats[n] = {cat: prf([r for r in rs if r["category"] == cat])
                       for cat in sorted({r["category"] for r in rs})}
        summary.update(global_por_detector=glob, por_categoria=cats, iou_umbral=c["iou_thr"])
        summary["_samples"] = (dict(samples), {i.image_id: i for i in imgs})

    def figures(h, rows, summary):
        g, cats = summary["global_por_detector"], summary["por_categoria"]
        names = list(g)
        viz.save_figure(viz.bar_compare_fig(names, {"Precision": [g[n]["precision"] for n in names],
                                                    "Recall": [g[n]["recall"] for n in names]}, "Valor (0–1)",
                                            "Precision y recall por detector (WIDER FACE, IoU ≥ 0,5)"),
                        h.figures / "precision_recall")
        viz.save_figure(viz.bar_compare_fig(names, {"F1": [g[n]["f1"] for n in names]}, "F1-score",
                                            "F1-score por detector"), h.figures / "f1")
        viz.save_figure(viz.bar_compare_fig(names, {"Media": [g[n]["latencia_ms"]["mean"] for n in names],
                                                    "Percentil 95": [g[n]["latencia_ms"]["p95"] for n in names]},
                                            "Tiempo (ms)", "Latencia de detección (este equipo)"),
                        h.figures / "latencia")
        viz.save_figure(viz.bar_compare_fig(names, {"Anotados": [g[n]["rostros_anotados_validos"] for n in names],
                                                    "Detectados": [g[n]["rostros_detectados"] for n in names]},
                                            "N.º de rostros", "Rostros detectados frente a anotados"),
                        h.figures / "detectados_vs_anotados")
        allc = sorted({k for n in names for k in cats[n]})
        viz.save_figure(viz.bar_compare_fig(allc, {n: [cats[n].get(k, {}).get("f1") for k in allc] for n in names},
                                            "F1-score", "F1-score por categoría experimental"),
                        h.figures / "f1_por_categoria")
        samples, by_id = summary.pop("_samples")
        for iid, per_det in samples.items():
            im = by_id[iid]
            panels = []
            for n, (img, out, m) in per_det.items():
                t = f"{n} det={len(out)} TP={m['tp']} FP={m['fp']} FN={m['fn']}"
                panels.append(viz.draw_panel(img, im.valid_boxes, out, t, COLORS.get(n, (0, 0, 255))))
            if panels:
                viz.save_bgr(viz.mosaic(panels), h.figures / f"mosaico_{im.category}_{im.path.stem}.png")

    return execute(ctx, "detection", c, body, figures)
