"""Caché de embeddings en disco, con clave que incluye modelo, detector y preprocesamiento."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class CacheManager:
    def __init__(self, root: Path, enabled: bool = True):
        self.root = Path(root) / "embeddings"
        self.enabled = enabled
        self.hits = 0
        self.misses = 0
        if enabled:
            self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(image_path: Path, model: str, weights_version: str, detector: str,
                 align: bool, normalization: str, extra: dict | None = None) -> str:
        spec = {"img": file_sha1(image_path), "model": model, "weights": weights_version,
                "detector": detector, "align": align, "norm": normalization, "extra": extra or {}}
        return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()

    def get(self, key: str) -> np.ndarray | None:
        if not self.enabled:
            return None
        p = self.root / f"{key}.npy"
        if p.is_file():
            try:
                v = np.load(p)
                self.hits += 1
                return v
            except (OSError, ValueError):
                p.unlink(missing_ok=True)   # entrada corrupta: se recalcula
        self.misses += 1
        return None

    def put(self, key: str, vec: np.ndarray) -> None:
        if self.enabled:
            np.save(self.root / f"{key}.npy", np.asarray(vec, dtype=np.float32))

    def clear(self) -> int:
        n = 0
        if self.root.is_dir():
            for f in self.root.glob("*.npy"):
                f.unlink()
                n += 1
        return n
