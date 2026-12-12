import shutil

from adapters.datasets.lfw import LFWDataset
from adapters.datasets.spoof import CelebASpoofDataset, DeepfakeDataset
from adapters.datasets.wider import WiderFaceDataset
from services.sampling import build_gallery, make_pairs, make_triplets, split_query_reference


def test_lfw_both_path_variants_and_filtering(lfw_root):
    ds = LFWDataset(lfw_root)
    assert len(ds.records) == 12 and len(ds.identities()) == 4
    assert any("filtrados" in w for w in ds.report.warnings)      # la fila 'Fantasma'
    assert not ds.rebuilt_catalog
    # variante `images/` (sin train/): mover imágenes y reescribir CSV
    csvp = lfw_root / "metadata.csv"
    csvp.write_text(csvp.read_text().replace("train/images/", "images/"))
    shutil.move(str(lfw_root / "train" / "images"), str(lfw_root / "images"))
    assert len(LFWDataset(lfw_root).records) == 12


def test_lfw_rebuild_without_csv(lfw_root):
    (lfw_root / "metadata.csv").unlink()
    ds = LFWDataset(lfw_root)
    assert ds.rebuilt_catalog and len(ds.identities()) == 4


def test_lfw_corrupt_image_detected(lfw_root):
    next((lfw_root / "train").rglob("*.jpg")).write_bytes(b"no es imagen")
    rep = LFWDataset(lfw_root).validate()
    assert not rep.ok


def test_wider_invalid_become_ignore(wider_root):
    ds = WiderFaceDataset(wider_root)
    im = ds.images[0]
    assert im.valid_boxes == [(10.0, 10.0, 50.0, 50.0)]
    assert im.ignore_boxes == [(100.0, 50.0, 130.0, 80.0)]   # la de ancho 0 se descarta
    assert ds.validate().counts["valid_faces"] == 3


def test_label_maps_are_independent(spoof_root, deepfake_root):
    s, d = CelebASpoofDataset(spoof_root), DeepfakeDataset(deepfake_root)
    assert s.positive_class == "spoof" and d.positive_class == "fake"
    assert s.report.ok and d.report.ok
    assert d.validate().ok


def test_label_incoherence_detected(spoof_root):
    p = spoof_root / "metadata.csv"
    p.write_text(p.read_text().replace(",0,live,", ",1,live,", 1))
    assert not CelebASpoofDataset(spoof_root).report.ok


def test_pairs_triplets_reproducible(lfw_root):
    recs = LFWDataset(lfw_root).records
    a = make_pairs(recs, 5, 5, seed=42)
    b = make_pairs(recs, 5, 5, seed=42)
    assert [(x.image_id, y.image_id, l) for x, y, l in a] == [(x.image_id, y.image_id, l) for x, y, l in b]
    assert all(x.image_id != y.image_id for x, y, _ in a)
    keys = {tuple(sorted((x.image_id, y.image_id))) for x, y, _ in a}
    assert len(keys) == len(a)
    for x, y, l in a:
        assert (x.identity == y.identity) == bool(l)
    for an, po, ne in make_triplets(recs, 10):
        assert an.identity == po.identity != ne.identity and an.image_id != po.image_id


def test_gallery_excludes_query(lfw_root):
    recs = LFWDataset(lfw_root).records
    queries, refs = split_query_reference(recs)
    assert len(queries) == 4 and len(refs) == 8
    assert not {q.image_id for q in queries} & {r.image_id for r in refs}
    g = build_gallery(refs, queries[0], size=5)
    assert queries[0].image_id not in {r.image_id for r in g.items}
    assert g.has_true_identity and g.n_embeddings == 5 and g.n_identities <= 4
