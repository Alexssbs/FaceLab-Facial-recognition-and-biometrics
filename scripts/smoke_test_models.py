"""Smoke test de modelos REALES (sin mocks). Uso:
    python scripts/smoke_test_models.py [--image ruta1.jpg ruta2.jpg ...]
Sin --image toma 2 imágenes de datasets/lfw. Escribe outputs/smoke_test_models.json.
Cada comprobación es independiente: un fallo no detiene las demás.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DEEPFACE_BACKEND_ENGINE", "onnx")   # antes de importar deepface

BLAZE_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
             "blaze_face_short_range/float16/1/blaze_face_short_range.tflite")
EXPECTED_DIM = {"Facenet": 128, "Facenet512": 512, "DeepFace": 4096}


def timed(fn):
    t = time.perf_counter()
    try:
        return True, fn(), time.perf_counter() - t, None
    except Exception as exc:  # noqa: BLE001 - se registra, no se oculta
        return False, None, time.perf_counter() - t, f"{type(exc).__name__}: {str(exc)[:300]}"


def pick_images(args) -> list[str]:
    if args.image:
        return args.image
    from adapters.datasets.lfw import LFWDataset
    recs = LFWDataset(ROOT / "datasets" / "lfw").records[:2]
    if len(recs) < 2:
        sys.exit("Sin imágenes: use --image o coloque datasets/lfw en el proyecto.")
    return [str(r.path) for r in recs]


def mediapipe_blazeface(img_path: str) -> dict:
    """Adaptador MediaPipe vía API Tasks (BlazeFace short-range). Descarga el modelo una vez."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    import cv2
    model = ROOT / "models" / "blaze_face_short_range.tflite"
    if not model.is_file():
        model.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(BLAZE_URL, model)
    opts = vision.FaceDetectorOptions(base_options=BaseOptions(model_asset_path=str(model)),
                                      min_detection_confidence=0.5)
    rgb = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    with vision.FaceDetector.create_from_options(opts) as det:
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    return {"faces": len(res.detections),
            "boxes": [(d.bounding_box.origin_x, d.bounding_box.origin_y, d.bounding_box.width,
                       d.bounding_box.height) for d in res.detections]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", nargs="+")
    args = ap.parse_args()
    imgs = pick_images(args)
    from deepface import DeepFace
    results: list[dict] = []

    def log(name, ok, secs, detail):
        results.append({"check": name, "ok": ok, "seconds": round(secs, 2), "detail": detail})
        print(f"[{'OK' if ok else 'FALLO'}] {name} ({secs:.1f}s) {detail}")

    for model, dim in EXPECTED_DIM.items():
        for det in ("mtcnn", "retinaface", "yolov8n"):
            ok, r, s, err = timed(lambda: DeepFace.represent(imgs[0], model_name=model,
                                                              detector_backend=det))
            if ok:
                got = len(r[0]["embedding"])
                log(f"{model}+{det}", got == dim, s, f"dim={got} (esperada {dim}) rostros={len(r)}")
            else:
                log(f"{model}+{det}", False, s, err)
    ok, r, s, err = timed(lambda: DeepFace.extract_faces(imgs[0], detector_backend="yolov8n",
                                                          anti_spoofing=True))
    log("anti_spoofing(Fasnet)", ok and "is_real" in r[0], s,
        err or {"is_real": r[0].get("is_real"), "score": r[0].get("antispoof_score")})
    ok, r, s, err = timed(lambda: mediapipe_blazeface(imgs[0]))
    log("mediapipe(Tasks, BlazeFace)", ok and r["faces"] >= 1, s, err or r)
    out = ROOT / "outputs" / "smoke_test_models.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"images": imgs, "results": results}, ensure_ascii=False, indent=2,
                              default=str), encoding="utf-8")
    bad = [x["check"] for x in results if not x["ok"]]
    print(f"\n{len(results) - len(bad)}/{len(results)} OK. Fallidos: {bad or 'ninguno'}. Informe: {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
