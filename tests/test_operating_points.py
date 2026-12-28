"""Hand-counted examples; no corpus, model fit or scheduler."""
import json

import numpy as np
import pytest

from horus_benchmark.metrics.operating_points import (
    point_values, report_rows, summarize_operating_points,
)


def test_hand_counted_confusion_and_rates_include_equal_threshold():
    y = [0, 0, 0, 1, 1, 1]
    value = point_values(y, [.1, .5, .8, .2, .5, .9], .5)
    assert value["counts"] == {"tn": 1, "fp": 2, "fn": 1, "tp": 2}
    assert value["metrics"]["precision"] == .5
    assert value["metrics"]["recall"] == pytest.approx(2 / 3)
    assert value["metrics"]["f1"] == pytest.approx(4 / 7)
    assert value["metrics"]["accuracy"] == .5


def test_undefined_precision_stays_null_without_corrupting_f1_or_json(tmp_path):
    report = summarize_operating_points([0, 0, 1, 1], [[.1, .2, .7, .8]],
        [{"youden": float("inf")}], ["h", "h", "s", "s"], replicates=10, seed=4)
    point = report["operating_points"]["youden"]
    assert point["metrics"]["precision"] is None
    assert point["metrics"]["recall"] == point["metrics"]["f1"] == 0
    assert point["confidence_intervals_95"]["precision"] is None
    assert point["bootstrap_defined_replicates"]["precision"] == 0
    from horus_benchmark.evaluation.research_io import read_json, write_json
    path = tmp_path / 'operating.json'
    write_json(path, report)
    row = report_rows(read_json(path), {"model": "fixture"})[0]
    assert row["precision_defined"] is False
    assert json.loads(row["fold_confusion_json"])[0]["tp"] == 0
    assert json.loads(row["fold_confusion_json"])[0]["threshold"] == '+inf'


def test_repeated_folds_share_rows_and_group_draws_not_double_support():
    y, scores = [0, 0, 1, 1], [.1, .2, .7, .8]
    report = summarize_operating_points(y, [scores, scores], [{"youden": .5}] * 2,
        ["h", "h", "s", "s"], fold_ids=[2, 4], replicates=12, seed=4)
    point = report["operating_points"]["youden"]
    assert report["support"]["rows"] == 4
    assert point["mean_confusion_counts"]["tp"] == 2
    assert [row["fold"] for row in point["confusion_matrices_by_fold"]] == [2, 4]
    assert point["metrics"]["precision"] == point["metrics"]["recall"] == 1
    assert point["confidence_intervals_95"]["f1"] == [1, 1]
    with pytest.raises(ValueError, match="spans labels"):
        summarize_operating_points(y, [scores], [{"youden": .5}],
                                    ["mixed", "h", "mixed", "s"], replicates=2)


def test_undefined_bootstrap_draws_are_counted_instead_of_dropped():
    report = summarize_operating_points([0, 0, 1, 1], [[.1, .2, .3, .9]],
        [{"youden": .8}], ["h0", "h1", "s0", "s1"], replicates=100, seed=4)
    point = report["operating_points"]["youden"]
    assert point["metrics"]["precision"] == 1
    assert 0 < point["bootstrap_defined_replicates"]["precision"] < 100
    assert point["confidence_intervals_95"]["precision"] is None
    assert point["confidence_intervals_95"]["recall"] is not None


def test_mismatched_vectors_and_nan_threshold_are_rejected():
    with pytest.raises(ValueError, match="threshold maps"):
        summarize_operating_points([0, 1], [[.1, .9]], [], ["h", "s"], replicates=2)
    with pytest.raises(ValueError, match="NaN"):
        point_values([0, 1], [.1, .9], np.nan)


def test_legacy_metric_schema_is_unchanged():
    from horus_benchmark.metrics.binary_detection import metric_values
    from horus_benchmark.evaluation.summarize_benchmarks import METRICS
    value = metric_values(np.array([0, 0, 1, 1]), np.array([.1, .2, .7, .9]),
                          {'youden': .5, 'fpr_0.01': .8, 'fpr_0.05': .7})
    assert set(value) == set(METRICS)
