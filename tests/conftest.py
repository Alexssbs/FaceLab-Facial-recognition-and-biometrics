"""Fixtures SINTÉTICOS: imágenes de colores/formas para probar E/S. No son rostros reales."""
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _img(path: Path, size=(64, 64), color=(120, 40, 40)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


@pytest.fixture
def lfw_root(tmp_path):
    root = tmp_path / "lfw"
    rows = ["file_name,label,label_name,identity,image_num,source_filename"]
    for k in range(4):                      # etiquetas NO consecutivas
        for n in range(1, 4):
            name = f"Persona_{k}"
            fn = f"{name}_{n:04d}.jpg"
            _img(root / "train" / "images" / f"{k:03d}" / fn, color=(k * 40, n * 50, 90))
            rows.append(f"train/images/{k:03d}/{fn},{k * 7},{name},{name},{n},{fn}")
    rows.append("images/999/Fantasma_0001.jpg,999,Fantasma,Fantasma,1,Fantasma_0001.jpg")
    (root / "metadata.csv").write_text("\n".join(rows), encoding="utf-8")
    return root


@pytest.fixture
def wider_root(tmp_path):
    root = tmp_path / "wider"
    ann = []
    for i in range(1, 4):
        _img(root / "images" / f"wider_{i:03d}.jpg", (200, 150))
        ann.append({"image_id": i, "file_name": f"images/wider_{i:03d}.jpg", "width": 200,
                    "height": 150, "category": "single_face" if i == 1 else "small_faces",
                    "faces": [{"bbox": [10, 10, 40, 40], "invalid": 0},
                              {"bbox": [100, 50, 30, 30], "invalid": 1},
                              {"bbox": [5, 5, 0, 10], "invalid": 0}]})
    (root / "annotations.json").write_text(json.dumps(ann), encoding="utf-8")
    return root


def _binary(tmp_path, name, mapping, n=3):
    root = tmp_path / name
    rows = ["image_id,file_name,label,class_name,width,height,source_index"]
    k = 0
    for num, cls in mapping.items():
        for i in range(1, n + 1):
            k += 1
            _img(root / "images" / cls / f"{cls}_{i:03d}.png", (260, 260))
            rows.append(f"{k},images/{cls}/{cls}_{i:03d}.png,{num},{cls},260,260,{k}")
    (root / "metadata.csv").write_text("\n".join(rows), encoding="utf-8")
    return root


@pytest.fixture
def spoof_root(tmp_path):
    return _binary(tmp_path, "celeba_spoof", {0: "live", 1: "spoof"})


@pytest.fixture
def deepfake_root(tmp_path):
    return _binary(tmp_path, "deepfake", {0: "fake", 1: "real"})
