"""Ghostbuster grammar, conditional contexts and train-only selection fixtures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from horus_benchmark.detectors import ghostbuster_adapted as module


def _frame(prefix="train", labels=True):
    rows = []
    for fold in range(2):
        for label in ("human", "synthetic"):
            for index in range(3):
                probability = .2 if label == "human" else .8
                rows.append({"record_id": f"{prefix}-{fold}-{label}-{index}",
                             "fold": fold, "label_name": label,
                             "token_ids": [1, 2, 3, 2],
                             "weak_logprobs_0": np.log([.3, .4, .3]),
                             "weak_logprobs_1": np.log([probability] * 3),
                             "weak_token_strings": ["Ġuma", "Ġfrase", "."]})
    result = pd.DataFrame(rows)
    return result if labels else result.drop(columns="label_name")


def test_published_symbolic_grammar_has_2534_depth_three_features() -> None:
    grammar = module.expressions(3)
    assert len(grammar) == 2534
    assert len(set(grammar)) == len(grammar)
    assert max(len(operations) for _, operations, _ in grammar) == 2


def test_ngram_reference_does_not_match_across_document_boundaries() -> None:
    reference = module.HumanNgrams(vocab_size=10).fit([[1, 2], [3, 4]])
    assert (2, 3) not in reference.trigram
    assert reference.bigram.get((2,), {}).get(3, 0) == 0
    assert reference.document_count == 2
    tri, uni = reference.vectors([1, 2, 3])
    assert tri.shape == uni.shape == (2,)
    assert np.isfinite(tri).all() and (tri > 0).all()


def test_feature_matrix_requires_full_token_alignment() -> None:
    frame = _frame()
    reference = module.HumanNgrams(vocab_size=10).fit([[1, 2, 3]])
    values = module.feature_matrix(frame, reference, [(0, (), "avg")])
    assert values.shape == (12, 8)
    frame.at[0, "token_ids"] = [1, 2]
    with pytest.raises(ValueError, match="Misaligned"):
        module.feature_matrix(frame, reference, [])


def test_symbolic_ratios_preserve_large_finite_values_in_double_precision() -> None:
    frame = _frame().iloc[:1].copy()
    frame.at[frame.index[0], 'weak_logprobs_0'] = np.log([1e-30, 2e-30, 4e-30])
    reference = module.HumanNgrams(vocab_size=10).fit([[1, 2, 3]])
    grammar = [(0, (('div', 1),), scalar) for scalar in ('max', 'var', 'l2')]
    ratio = np.exp(frame.iloc[0].weak_logprobs_1) / np.exp(frame.iloc[0].weak_logprobs_0)
    expected = np.asarray([ratio.max(), ratio.var(), np.linalg.norm(ratio)])
    assert expected[1] > np.finfo(np.float32).max
    with np.errstate(over='raise', invalid='raise'):
        values = module.feature_matrix(frame, reference, grammar)
    assert values.dtype == np.float64
    np.testing.assert_allclose(values[0, 7:], expected, rtol=1e-14)
    # The complete published grammar must also survive the same valid cache row.
    with np.errstate(over='raise', invalid='raise'):
        complete = module.feature_matrix(frame, reference)
    assert complete.shape == (1, 2541)
    assert np.isfinite(complete).all()
    scaled = module._pipeline({'c': 10, 'max_iter': 1000}, 7).steps[1][1].fit_transform(
        np.vstack([values, values * .5, values * 2]))
    assert np.isfinite(scaled).all()


@pytest.mark.parametrize('scalar', ['var', 'l2'])
def test_genuinely_overflowing_symbolic_feature_fails_with_record_and_expression(scalar) -> None:
    frame = _frame().iloc[:1].copy()
    frame.at[frame.index[0], 'weak_logprobs_0'] = np.log([1e-250, 2e-250, 4e-250])
    reference = module.HumanNgrams(vocab_size=10).fit([[1, 2, 3]])
    with pytest.raises(ValueError, match='Nonfinite Ghostbuster.*train-0-human-0.*' + scalar):
        module.feature_matrix(frame, reference, [(0, (('div', 1),), scalar)])


def test_inner_ngram_fit_excludes_held_fold_and_outer_labels(monkeypatch) -> None:
    seen = []
    actual = module._ngram_fit

    def fit_reference(frame, cfg):
        seen.append(set(frame.record_id))
        return actual(frame, cfg)

    monkeypatch.setattr(module, "_ngram_fit", fit_reference)
    monkeypatch.setattr(module, "expressions", lambda depth=3: [(0, (), "avg")])
    train = _frame()
    validation = _frame("validation", labels=False)
    test = _frame("test", labels=False)
    result = module.fit_ghostbuster(train, validation, test, {"vocab_size": 10}, 7)
    assert result['metadata']['feature_dtype'] == 'float64'
    assert len(result["validation_scores"]) == len(validation)
    assert len(result["test_scores"]) == len(test)
    assert seen[0] == set(train.loc[train.fold.eq(1), "record_id"])
    assert seen[1] == set(train.loc[train.fold.eq(0), "record_id"])
    assert seen[2] == set(train.record_id)
    assert not any(any(value.startswith("test") or value.startswith("validation") for value in ids) for ids in seen)


def test_resource_observer_preserves_scores_and_selected_features(monkeypatch) -> None:
    monkeypatch.setattr(module, 'expressions', lambda depth=3: [(0, (), 'avg')])
    parts = (_frame(), _frame('val', labels=False), _frame('score', labels=False))
    plain = module.fit_ghostbuster(*parts, {'vocab_size': 10}, 7)
    events = []
    observed = module.fit_ghostbuster(*parts, {'vocab_size': 10}, 7,
                                     progress=lambda event, **values: events.append((event, values)))
    np.testing.assert_array_equal(plain['validation_scores'], observed['validation_scores'])
    np.testing.assert_array_equal(plain['test_scores'], observed['test_scores'])
    assert plain['metadata'] == observed['metadata']
    assert {'features_start', 'search_complete', 'final_fit_complete'} <= {e for e, _ in events}


def test_ghostbuster_rejects_overlapping_ids_before_model_selection() -> None:
    train, validation, test = _frame(), _frame("validation", labels=False), _frame("test", labels=False)
    validation.loc[0, "record_id"] = train.loc[0, "record_id"]
    with pytest.raises(ValueError, match="IDs overlap"):
        module.fit_ghostbuster(train, validation, test, {"vocab_size": 10}, 7)


def test_ghostbuster_rejects_group_crossing_partitions_or_internal_folds() -> None:
    train, validation, test = _frame(), _frame("validation", labels=False), _frame("test", labels=False)
    for frame in (train, validation, test):
        frame["probe_group_id"] = frame.record_id
    validation.loc[0, "probe_group_id"] = train.loc[0, "probe_group_id"]
    with pytest.raises(ValueError, match="groups cross"):
        module.fit_ghostbuster(train, validation, test, {"vocab_size": 10}, 7)
    validation["probe_group_id"] = validation.record_id
    one = train.index[train.fold.eq(0)][0]
    two = train.index[train.fold.eq(1)][0]
    train.loc[two, "probe_group_id"] = train.loc[one, "probe_group_id"]
    with pytest.raises(ValueError, match="crosses inner folds"):
        module.fit_ghostbuster(train, validation, test, {"vocab_size": 10}, 7)
