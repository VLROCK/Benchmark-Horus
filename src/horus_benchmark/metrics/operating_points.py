"""Additional operating-point reports without changing legacy metric schemas.

All thresholds are supplied by the validation-calibrated evaluator. An undefined
precision is null, never silently zero. Fold means reuse one test population;
bootstrap draws resample whole groups jointly across folds and thresholds.
"""
from __future__ import annotations

import numpy as np

from horus_benchmark.metrics.binary_detection import _arrays, _group_indices


SCHEMA = "horus-operating-points-v1"
RATE_NAMES = ("precision", "recall", "f1", "accuracy", "balanced_accuracy", "fpr")
COUNT_NAMES = ("tn", "fp", "fn", "tp")


def point_values(labels, scores, threshold: float) -> dict:
    y, s = _arrays(labels, scores)
    threshold = float(threshold)
    if np.isnan(threshold):
        raise ValueError("An operating threshold cannot be NaN")
    positive = s >= threshold
    tp = int(np.count_nonzero(positive & (y == 1)))
    fp = int(np.count_nonzero(positive & (y == 0)))
    fn = int(np.count_nonzero(~positive & (y == 1)))
    tn = int(np.count_nonzero(~positive & (y == 0)))
    recall, fpr = tp / (tp + fn), fp / (fp + tn)
    return {"counts": dict(tn=tn, fp=fp, fn=fn, tp=tp),
            "metrics": {"precision": tp / (tp + fp) if tp + fp else None,
                        "recall": recall, "f1": 2 * tp / (2 * tp + fp + fn),
                        "accuracy": (tp + tn) / len(y),
                        "balanced_accuracy": (recall + 1 - fpr) / 2,
                        "fpr": fpr}}


def _average(points: list[dict]) -> dict:
    return {name: (float(np.mean([item["metrics"][name] for item in points]))
                   if all(item["metrics"][name] is not None for item in points) else None)
            for name in RATE_NAMES}


def summarize_operating_points(labels, scores, thresholds, groups, *, fold_ids=None,
                               replicates: int = 2000, confidence: float = .95,
                               seed: int = 20261109) -> dict:
    scores = [np.asarray(score, dtype=float) for score in scores]
    if not scores or len(scores) != len(thresholds):
        raise ValueError("Aligned score vectors and threshold maps are required")
    y, _ = _arrays(labels, scores[0])
    for score in scores:
        _arrays(y, score)
    groups = np.asarray(groups)
    if groups.shape != y.shape or replicates < 1 or confidence != .95:
        raise ValueError("Invalid operating-point bootstrap settings")
    fold_ids = list(range(len(scores))) if fold_ids is None else list(fold_ids)
    if len(fold_ids) != len(scores) or len(set(fold_ids)) != len(fold_ids):
        raise ValueError("Unique fold IDs must match score vectors")
    names = sorted(thresholds[0])
    if not names or any(set(item) != set(names) for item in thresholds):
        raise ValueError("Every fold must use the same operating-point names")
    by_group = _group_indices(y, groups)
    points = {name: [point_values(y, score, limits[name])
                     for score, limits in zip(scores, thresholds)] for name in names}
    collected = {name: {metric: [] for metric in RATE_NAMES} for name in names}
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        draw = []
        for label in (0, 1):
            cells = by_group[label]
            choices = rng.integers(0, len(cells), size=len(cells))
            draw.extend(cells[int(index)] for index in choices)
        positions = np.concatenate(draw)
        for name in names:
            sample = _average([point_values(y[positions], score[positions], limits[name])
                               for score, limits in zip(scores, thresholds)])
            for metric in RATE_NAMES:
                collected[name][metric].append(sample[metric])
    tail = (1 - confidence) / 2
    records = {}
    for name in names:
        estimates = _average(points[name])
        intervals, defined = {}, {}
        for metric, values in collected[name].items():
            valid = [value for value in values if value is not None]
            defined[metric] = len(valid)
            # Do not condition an interval on silently discarded undefined draws.
            intervals[metric] = ([float(np.quantile(valid, tail)),
                                  float(np.quantile(valid, 1 - tail))]
                                 if len(valid) == replicates else None)
        records[name] = {
            "metrics": estimates, "confidence_intervals_95": intervals,
            "bootstrap_defined_replicates": defined,
            "confusion_matrices_by_fold": [
                {"fold": int(fold), "threshold": float(limits[name]), **item["counts"]}
                for fold, limits, item in zip(fold_ids, thresholds, points[name])],
            "mean_confusion_counts": {
                key: float(np.mean([item["counts"][key] for item in points[name]]))
                for key in COUNT_NAMES}}
    return {"schema": SCHEMA, "positive_class": "synthetic", "prediction_rule": "score >= threshold",
            "threshold_source": "validation_frozen", "folds": len(scores),
            "support": {"rows": len(y), "human": int((y == 0).sum()),
                        "synthetic": int((y == 1).sum())}, "operating_points": records,
            "bootstrap": {"replicates": replicates, "confidence": confidence, "seed": seed,
                          "unit": "probe_group_id", "stratified_by": "label",
                          "shared_draws_across_folds": True},
            "undefined_note": "Precision is null if any fold has no predicted positives. "
                              "A CI is null if any bootstrap draw is undefined; defined counts are reported.",
            "aggregation_note": "Unweighted mean of fold metrics on identical IDs. "
                                "Confusion counts are per fold or fold means, never sums of repeated texts."}


def report_rows(report: dict, identity: dict) -> list[dict]:
    if report.get("schema") != SCHEMA:
        raise ValueError("Unknown operating-point report schema")
    import json
    rows = []
    for name, point in report["operating_points"].items():
        row = {**identity, "operating_point": name, "folds": report["folds"],
               "test_rows": report["support"]["rows"],
               "human_rows": report["support"]["human"],
               "synthetic_rows": report["support"]["synthetic"],
               **{f"mean_{key}": value for key, value in point["mean_confusion_counts"].items()},
               "fold_confusion_json": json.dumps([
                   {**matrix, "threshold": (float(matrix["threshold"]) if np.isfinite(float(matrix["threshold"]))
                                            else '+inf' if float(matrix["threshold"]) > 0 else '-inf')}
                   for matrix in point["confusion_matrices_by_fold"]], sort_keys=True, allow_nan=False),
               "bootstrap_replicates": report["bootstrap"]["replicates"]}
        for metric, value in point["metrics"].items():
            interval = point["confidence_intervals_95"][metric]
            row.update({metric: value, f"{metric}_defined": value is not None,
                        f"{metric}_ci_low": interval[0] if interval else None,
                        f"{metric}_ci_high": interval[1] if interval else None,
                        f"{metric}_bootstrap_defined": point["bootstrap_defined_replicates"][metric]})
        rows.append(row)
    return rows
