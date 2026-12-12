"""Detectores faciales con formato común (Detection). Sin rostros => lista vacía, nunca un fallback."""
from __future__ import annotations

import atexit
import gc
import os
import urllib.request
from pathlib import Path
from typing import Protocol

import numpy as np

import core.model_manager  # noqa: F401  (fija el motor ONNX antes de importar deepface)
from core.types import BackendUnavailable, Detection

ROOT = Path(__file__).resolve().parents[1]
BLAZE_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
             "blaze_face_short_range/float16/1/blaze_face_short_range.tflite")
_LM = ("left_eye", "right_eye", "nose", "mouth_left", "mouth_right")


def read_image_bgr(path: Path | str) -> np.ndarray:
    """Lee una imagen (rutas Windows con tildes/espacios incluidas) como BGR uint8."""
    import cv2
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise ValueError(f"No se pudo leer la imagen: {path}")
    return img


class DetectorBackend(Protocol):
    name: str
    config: dict

    def detect(self, img_bgr: np.ndarray) -> list[Detection]: ...


class DeepFaceDetector:
    """MTCNN, RetinaFace o YOLOv8n-face a través de los clientes de DeepFace (salida cruda)."""

    def __init__(self, name: str):
        self.name = name
        try:
            from deepface.modules import modeling
            self._client = modeling.build_model(task="face_detector", model_name=name)
        except ImportError as exc:
            raise BackendUnavailable("Falta 'deepface' (ejecute scripts/install_windows.ps1).") from exc
        self.config = {"library": "deepface", "engine": os.environ.get("DEEPFACE_BACKEND_ENGINE"),
                       "confidence_threshold": (float(os.getenv("YOLO_MIN_DETECTION_CONFIDENCE", "0.25"))
                                                if name == "yolov8n" else "predeterminado del detector"),
                       "input_size": 640 if name == "yolov8n" else "nativo"}

    def detect(self, img_bgr: np.ndarray) -> list[Detection]:
        out: list[Detection] = []
        for r in self._client.detect_faces(img_bgr):
            x, y, w, h = float(r.x), float(r.y), float(r.w), float(r.h)
            if w <= 0 or h <= 0:
                continue
            lm = {k: (float(v[0]), float(v[1])) for k in _LM
                  if (v := getattr(r, k, None)) is not None}
            out.append(Detection((x, y, x + w, y + h),
                                 None if r.confidence is None else float(r.confidence),
                                 lm or None, self.name))
        return out


class MediaPipeDetector:
    """BlazeFace short-range mediante la API Tasks de MediaPipe (modelo .tflite local)."""
    name = "mediapipe"

    def __init__(self, model_path: Path | None = None, min_confidence: float = 0.5):
        self.model_path = Path(model_path or ROOT / "models" / "blaze_face_short_range.tflite")
        self.min_confidence = min_confidence
        self.config = {"library": "mediapipe-tasks", "model": self.model_path.name,
                       "variant": "BlazeFace short-range (float16)",
                       "confidence_threshold": min_confidence, "input_size": "128x128 (interno)"}
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as exc:
            raise BackendUnavailable("Falta 'mediapipe' (pip install --no-deps mediapipe==1.3.0).") from exc
        if not self.model_path.is_file():
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                urllib.request.urlretrieve(BLAZE_URL, self.model_path)
            except OSError as exc:
                raise BackendUnavailable(
                    f"No se pudo descargar el modelo BlazeFace desde {BLAZE_URL}. Descárguelo "
                    f"manualmente y guárdelo en {self.model_path}.") from exc
        self._mp = mp
        opts = vision.FaceDetectorOptions(base_options=BaseOptions(model_asset_path=str(self.model_path)),
                                          min_detection_confidence=min_confidence)
        self._det = vision.FaceDetector.create_from_options(opts)

    def detect(self, img_bgr: np.ndarray) -> list[Detection]:
        import cv2
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        res = self._det.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        h, w = img_bgr.shape[:2]
        out = []
        for d in res.detections:
            b = d.bounding_box
            if b.width <= 0 or b.height <= 0:
                continue
            kps = {f"kp{i}": (float(k.x * w), float(k.y * h)) for i, k in enumerate(d.keypoints or [])}
            conf = float(d.categories[0].score) if d.categories else None
            out.append(Detection((float(b.origin_x), float(b.origin_y),
                                  float(b.origin_x + b.width), float(b.origin_y + b.height)),
                                 conf, kps or None, self.name))
        return out

    def close(self) -> None:
        """Libera el detector ANTES del cierre del intérprete (evita el aviso de __del__ de MediaPipe)."""
        det, self._det = getattr(self, "_det", None), None
        if det is not None:
            det.close()
            del det
            gc.collect()


_CACHE: dict[str, DetectorBackend] = {}


def get_detector(name: str) -> DetectorBackend:
    """Devuelve (y reutiliza) el detector pedido."""
    if name not in _CACHE:
        if name == "mediapipe":
            _CACHE[name] = MediaPipeDetector()
            atexit.register(_CACHE[name].close)
        else:
            _CACHE[name] = DeepFaceDetector(name)
    return _CACHE[name]
