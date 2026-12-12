"""Servicios de la aplicación (sin widgets): ajustes, datasets, motores y contexto de experimentos."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable

from adapters.datasets.lfw import LFWDataset
from adapters.datasets.spoof import CelebASpoofDataset, DeepfakeDataset
from adapters.datasets.wider import WiderFaceDataset
from core.antispoofing_engine import AntiSpoofingEngine
from core.embedding_extractor import EmbeddingExtractor
from experiments.common import Context
from services.cache_manager import CacheManager
from services.results_manager import ResultsManager

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("facelab")
DATASETS = {"lfw": LFWDataset, "wider_face": WiderFaceDataset, "celeba_spoof": CelebASpoofDataset,
            "deepfake": DeepfakeDataset}
DATASET_TITLES = {"lfw": "LFW", "wider_face": "WIDER FACE", "celeba_spoof": "CelebA-Spoof",
                  "deepfake": "Deepfake Identity-Isolated"}


class AppServices:
    def __init__(self, root: Path | None = None, extractor: EmbeddingExtractor | None = None,
                 spoof: AntiSpoofingEngine | None = None, detector_factory: Callable | None = None,
                 is_mock: bool = False, settings_file: Path | None = None):
        self.root = Path(root or ROOT)
        self.settings_file = Path(settings_file or self.root / "config" / "settings.json")
        self.settings = self._load_settings()
        self.results = ResultsManager(self.root / "outputs")
        self.cache = CacheManager(self.root / "cache")
        self.extractor = extractor or EmbeddingExtractor(self.cache)
        self.spoof = spoof or AntiSpoofingEngine()
        self.detector_factory = detector_factory
        self.is_mock = is_mock
        self._ds: dict[str, object] = {}

    # -- ajustes ----------------------------------------------------------
    def _load_settings(self) -> dict:
        s = {"datasets_root": str(self.root / "datasets")}
        try:
            if self.settings_file.is_file():
                s.update(json.loads(self.settings_file.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("No se pudieron leer los ajustes: %s", exc)
        return s

    @property
    def datasets_root(self) -> Path:
        p = Path(self.settings["datasets_root"])
        return p if p.is_absolute() else self.root / p

    def set_datasets_root(self, path: str | Path) -> None:
        self.settings["datasets_root"] = str(path)
        self.settings_file.parent.mkdir(parents=True, exist_ok=True)
        self.settings_file.write_text(json.dumps(self.settings, ensure_ascii=False, indent=2), encoding="utf-8")
        self._ds.clear()

    # -- datasets ---------------------------------------------------------
    def dataset_path(self, key: str) -> Path:
        return self.datasets_root / key

    def dataset(self, key: str):
        if key not in self._ds:
            self._ds[key] = DATASETS[key](self.dataset_path(key))
        return self._ds[key]

    def validate_all(self, check_images: bool = False) -> list[dict]:
        out = []
        for key in DATASETS:
            if not self.dataset_path(key).is_dir():
                out.append({"dataset": key, "root": str(self.dataset_path(key)), "ok": False, "counts": {},
                            "errors": [f"No se encontró la carpeta '{self.dataset_path(key)}'. Copie ahí el dataset "
                                       "o cambie la carpeta raíz en la página Datasets."], "warnings": [], "notes": []})
                continue
            out.append(self.dataset(key).validate(check_images).to_dict())
        return out

    # -- ejecución --------------------------------------------------------
    def make_context(self, progress=lambda d, t, m: None, cancelled=lambda: False) -> Context:
        return Context(self.results, self.extractor, self.spoof, self.detector_factory, progress, cancelled,
                       is_mock=self.is_mock)
