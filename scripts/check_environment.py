"""Diagnóstico del entorno de FaceLab. Uso: python scripts/check_environment.py"""
from __future__ import annotations

import importlib
import importlib.metadata as md
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# El motor ONNX debe fijarse ANTES de importar deepface (ver docs/COMPATIBILIDAD.md)
os.environ.setdefault("DEEPFACE_BACKEND_ENGINE", "onnx")

REQUIRED = {"numpy": "numpy", "PIL": "pillow", "matplotlib": "matplotlib", "pandas": "pandas",
            "cv2": "opencv-contrib-python-headless", "onnxruntime": "onnxruntime",
            "deepface": "deepface", "retinaface": "retina-face", "PySide6": "PySide6",
            "psutil": "psutil", "mediapipe": "mediapipe"}
OPENCV_DISTS = ["opencv-python", "opencv-python-headless", "opencv-contrib-python",
                "opencv-contrib-python-headless"]


def version(dist: str) -> str | None:
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


def main() -> int:
    rep: dict = {"python": sys.version.split()[0], "os": platform.platform(),
                 "cpu": platform.processor() or platform.machine(), "problems": [], "notes": []}
    try:
        import psutil
        rep["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
        rep["cpu_cores"] = psutil.cpu_count(logical=True)
    except ImportError:
        rep["problems"].append("Falta psutil (pip install psutil)")
    rep["packages"] = {}
    for mod, dist in REQUIRED.items():
        try:
            importlib.import_module(mod)
            rep["packages"][dist] = version(dist) or "instalado"
        except Exception as exc:  # noqa: BLE001 - se informa, no se oculta
            rep["packages"][dist] = None
            rep["problems"].append(f"No se pudo importar '{mod}' ({dist}): {type(exc).__name__}: {exc}")
    # OpenCV duplicado
    cv = {d: version(d) for d in OPENCV_DISTS if version(d)}
    rep["opencv_variants"] = cv
    if len(cv) > 1:
        rep["problems"].append(f"Hay varias variantes de OpenCV instaladas {cv}. Deje solo una: "
                               "pip uninstall -y <todas>; pip install opencv-contrib-python-headless")
    # Motor ONNX / GPU
    try:
        import onnxruntime as ort
        prov = ort.get_available_providers()
        rep["onnx_providers"] = prov
        rep["gpu"] = any(p in prov for p in ("CUDAExecutionProvider", "DmlExecutionProvider"))
        if not rep["gpu"]:
            rep["notes"].append("Sin GPU compatible con onnxruntime: se usará CPU (esperado).")
    except ImportError:
        pass
    rep["deepface_engine"] = os.environ.get("DEEPFACE_BACKEND_ENGINE")
    for heavy in ("tensorflow", "torch"):
        v = version(heavy)
        if v:
            rep["notes"].append(f"{heavy} {v} está instalado: no es necesario; FaceLab fuerza el motor ONNX.")
    # MediaPipe: DeepFace usa mp.solutions (retirado). FaceLab usará la API Tasks.
    try:
        import mediapipe as mp
        has_solutions = hasattr(mp, "solutions")
        from mediapipe.tasks.python import vision  # noqa: F401
        rep["mediapipe"] = {"version": version("mediapipe"), "solutions_api": has_solutions,
                            "tasks_FaceDetector": hasattr(vision, "FaceDetector")}
        if not has_solutions:
            rep["notes"].append("MediaPipe sin 'mp.solutions': el backend 'mediapipe' de DeepFace no "
                                "funciona; FaceLab usa un adaptador propio con la API Tasks (BlazeFace).")
    except Exception as exc:  # noqa: BLE001
        rep["mediapipe"] = {"error": f"{type(exc).__name__}: {exc}"}
    py = sys.version_info
    if py < (3, 10):
        rep["problems"].append("Python < 3.10 no es compatible.")
    rep["ok"] = not rep["problems"]
    out = ROOT / "outputs" / "environment_report.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    print(f"\nInforme guardado en {out}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
