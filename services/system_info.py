"""Información de hardware y versiones para la reproducibilidad."""
from __future__ import annotations

import platform


def get_info() -> dict:
    from core.model_manager import versions
    info = {"python": platform.python_version(), "os": platform.platform(),
            "cpu": platform.processor() or platform.machine(), "versions": versions()}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
        info["cpu_cores"] = psutil.cpu_count(logical=True)
    except ImportError:
        info["ram_gb"] = None
    try:
        import onnxruntime as ort
        info["onnx_providers"] = ort.get_available_providers()
    except ImportError:
        info["onnx_providers"] = None
    info["compute"] = "GPU" if any(p in (info["onnx_providers"] or []) for p in
                                   ("CUDAExecutionProvider", "DmlExecutionProvider")) else "CPU"
    return info
