import math

import numpy as np
import pytest

from services.metrics_engine import (best_threshold, binary_metrics, confusion_counts,
                                     cosine_distance, detection_prf, distance_matrix,
                                     euclidean_distance, iou_xyxy, latency_stats,
                                     match_detections, pad_metrics, sanitize)


def test_distances():
    a, b = np.array([1.0, 0]), np.array([0, 1.0])
    assert cosine_distance(a, b) == pytest.approx(1.0)
    assert cosine_distance(a, a) == pytest.approx(0.0)
    assert euclidean_distance(a, b) == pytest.approx(math.sqrt(2))
    with pytest.raises(ValueError):
        cosine_distance(np.zeros(2), a)


def test_distance_matrix_matches_scalar():
    g = np.random.default_rng(0).normal(size=(5, 8))
    q = np.random.default_rng(1).normal(size=8)
    d = distance_matrix(q, g, "cosine")
    assert d[2] == pytest.approx(cosine_distance(q, g[2]))


def test_iou():
    assert iou_xyxy((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou_xyxy((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert iou_xyxy((0, 0, 0, 10), (0, 0, 10, 10)) == 0.0   # degenerada
    assert iou_xyxy((0, 0, 1, 1), (5, 5, 6, 6)) == 0.0


def test_matching_one_to_one_and_duplicates():
    gts = [(0, 0, 10, 10)]
    preds = [(0, 0, 10, 10), (0, 0, 10, 9)]          # duplicado sobre el mismo rostro
    m = match_detections(preds, [0.9, 0.8], gts)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 0)


def test_matching_ignore_regions_and_empty():
    m = match_detections([(50, 50, 60, 60)], [0.9], [], ignore=[(50, 50, 60, 60)])
    assert (m["tp"], m["fp"], m["fn"], m["ignored_predictions"]) == (0, 0, 0, 1)
    m = match_detections([], None, [(0, 0, 5, 5)])
    assert (m["tp"], m["fp"], m["fn"]) == (0, 0, 1)
    assert detection_prf(0, 0, 0)["precision"] is None


def test_binary_metrics_known():
    y, p = [1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 1, 0]
    m = binary_metrics(y, p)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 3, 1)
    assert m["accuracy"] == pytest.approx(5 / 7)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["far"] == pytest.approx(1 / 4) and m["frr"] == pytest.approx(1 / 3)


def test_pad_metrics_semantics():
    # y=1 ataque. 4 ataques (1 aceptado como genuino), 4 genuinos (2 rechazados)
    y = [1, 1, 1, 1, 0, 0, 0, 0]
    p = [1, 1, 1, 0, 0, 0, 1, 1]
    m = pad_metrics(y, p)
    assert m["apcer"] == pytest.approx(0.25) and m["bpcer"] == pytest.approx(0.5)
    assert m["acer"] == pytest.approx(0.375)


def test_missing_classes_give_none_not_nan():
    m = pad_metrics([1, 1], [1, 0])
    assert m["bpcer"] is None and m["acer"] is None
    assert binary_metrics([], [])["accuracy"] is None


def test_confusion_length_mismatch():
    with pytest.raises(ValueError):
        confusion_counts([1], [1, 0])


def test_threshold_and_latency():
    t = best_threshold([0.1, 0.2, 0.3], [0.6, 0.7, 0.9])
    assert t["accuracy"] == 1.0 and 0.3 <= t["threshold"] < 0.6
    s = latency_stats([1, 2, 3, 4, 100])
    assert s["median"] == 3 and s["max"] == 100 and s["n"] == 5
    assert latency_stats([])["mean"] is None


def test_sanitize_nan_inf():
    out = sanitize({"a": float("nan"), "b": [float("inf"), np.float32(1.5)]})
    assert out == {"a": None, "b": [None, 1.5]}


def test_average_precision_known_values():
    from services.metrics_engine import average_precision
    assert average_precision([(0.9, True), (0.8, True)], 2) == pytest.approx(1.0)
    assert average_precision([(0.9, True), (0.8, False), (0.7, True)], 2) == pytest.approx(0.5 + 0.5 * 2 / 3)
    assert average_precision([], 3) == 0.0 and average_precision([(0.5, False)], 0) is None


def test_wilson_interval_matches_reference():
    from services.metrics_engine import wilson_interval
    lo, hi = wilson_interval(17, 50)
    assert lo == pytest.approx(0.224, abs=1e-3) and hi == pytest.approx(0.478, abs=1e-3)
    assert wilson_interval(0, 0) is None
    assert wilson_interval(0, 10)[0] == 0.0 and wilson_interval(10, 10)[1] == 1.0
    m = pad_metrics([1] * 4 + [0] * 4, [1, 1, 1, 0, 0, 0, 1, 1])
    assert m["apcer_ic95"][0] < m["apcer"] < m["apcer_ic95"][1]


def test_mcnemar_exact_known_values():
    from services.metrics_engine import mcnemar_exact
    assert mcnemar_exact(3, 1) == pytest.approx(0.625)        # 2*(1+4)/16
    assert mcnemar_exact(0, 0) is None
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert mcnemar_exact(5, 5) == 1.0
