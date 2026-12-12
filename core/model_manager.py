"""Gestor central de modelos: fija el motor ONNX, informa disponibilidad y versiones."""
from __future__ import annotations

import importlib.metadata as md
import os
import time
from pathlib import Path

# El motor se fija ANTES de importar deepface (ver docs/COMPATIBILIDAD.md).
os.environ["DEEPFACE_BACKEND_ENGINE"] = "onnx"
# Silencia ruido informativo de TensorFlow/MediaPipe si están instalados (no afecta a los resultados).
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")

from core.types import BackendUnavailable  # noqa: E402

# Modelos de reconocimiento (dimensión verificada en ejecución real, ver smoke_test_models).
MODELS: dict[str, dict] = {
    "DeepFace": {"dim": 4096, "required": True, "kind": "DeepFace (Facebook, 2014) - pesos ONNX de la librería"},
    "Facenet": {"dim": 128, "required": True, "kind": "FaceNet 128-d (Google, 2015)"},
    "Facenet512": {"dim": 512, "required": False, "kind": "FaceNet 512-d (opcional)"},
}
# Detectores: 'embedding' indica si DeepFace puede usarlos para extraer rostros.
DETECTORS: dict[str, dict] = {
    "mtcnn": {"label": "MTCNN", "embedding": True},
    "retinaface": {"label": "RetinaFace", "embedding": True},
    "yolov8n": {"label": "YOLOv8n-face", "embedding": True},
    "mediapipe": {"label": "MediaPipe BlazeFace (Tasks)", "embedding": False},
}
_DIST = ["deepface", "onnxruntime", "numpy", "opencv-contrib-python-headless", "mediapipe", "PySide6"]


def deepface_home() -> Path:
    return Path(os.environ.get("DEEPFACE_HOME", Path.home())) / ".deepface" / "weights"


def versions() -> dict:
    out = {"engine": os.environ["DEEPFACE_BACKEND_ENGINE"]}
    for d in _DIST:
        try:
            out[d] = md.version(d)
        except md.PackageNotFoundError:
            out[d] = None
    return out


def weights_version() -> str:
    v = versions()
    return f"deepface-{v['deepface']}-{v['engine']}"


class ModelManager:
    """Carga bajo demanda y no recarga modelos ya disponibles (DeepFace los cachea en memoria)."""

    def __init__(self) -> None:
        self._loaded: set[tuple[str, str]] = set()
        self.load_log: list[dict] = []

    def check(self, model: str) -> None:
        if model not in MODELS:
            raise ValueError(f"Modelo desconocido: {model}. Disponibles: {list(MODELS)}")

    def ensure_loaded(self, model: str, detector: str) -> dict:
        """Construye modelo y detector (puede descargar pesos). Devuelve info de carga."""
        self.check(model)
        if detector not in DETECTORS or not DETECTORS[detector]["embedding"]:
            raise ValueError(f"Detector no válido para extraer embeddings: {detector}")
        key = (model, detector)
        if key in self._loaded:
            return {"model": model, "detector": detector, "already_loaded": True, "seconds": 0.0}
        try:
            from deepface.modules import modeling
        except ImportError as exc:
            raise BackendUnavailable(
                "Falta la librería 'deepface'. Ejecute scripts/install_windows.ps1 "
                "(afecta a todos los módulos de reconocimiento).") from exc
        before = set(p.name for p in deepface_home().glob("*")) if deepface_home().is_dir() else set()
        t = time.perf_counter()
        try:
            modeling.build_model(task="facial_recognition", model_name=model)
            modeling.build_model(task="face_detector", model_name=detector)
        except Exception as exc:  # noqa: BLE001
            raise BackendUnavailable(
                f"No se pudo cargar {model}/{detector}: {type(exc).__name__}: {exc}. "
                "Si es una descarga de pesos, compruebe la conexión a Internet.") from exc
        after = set(p.name for p in deepface_home().glob("*")) if deepface_home().is_dir() else set()
        info = {"model": model, "detector": detector, "already_loaded": False,
                "seconds": round(time.perf_counter() - t, 2), "downloaded": sorted(after - before)}
        self._loaded.add(key)
        self.load_log.append(info)
        return info
