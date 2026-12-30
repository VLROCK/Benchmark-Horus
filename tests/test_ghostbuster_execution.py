"""Small synthetic equivalence, interruption and checkpoint integrity fixtures."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_info

from horus_benchmark.detectors import ghostbuster_execution as module
from horus_benchmark.evaluation.research_io import read_json, write_json


CFG = {'c': 10, 'max_iter': 1000}


def _inner():
    rng = np.random.default_rng(9)
    result = []
    for fold in range(2):
        yf, yh = np.tile([0, 1], 15), np.tile([0, 1], 8)
        xf, xh = rng.normal(size=(30, 10)), rng.normal(size=(16, 10))
        xf[:, 7], xh[:, 7] = yf, yh
        result.append((xf, yf, xh, yh))
    return result


def _reference(inner):
    baseline = module.candidate_auc(inner, [], CFG, 7, handcrafted=True)[0]
    current, selected, remaining, history = 0., [], [0, 1, 2], []
    while remaining:
        best, value = None, current
        for index in remaining:
            score = module.candidate_auc(inner, [*selected, index], CFG, 7)[0]
            if score > value + 1e-12:
                best, value = index, score
        if best is None:
            break
        selected.append(best)
        remaining.remove(best)
        current = value
        history.append({'expression_index': best, 'inner_roc_auc': value})
    return baseline, selected, history, current


@pytest.mark.parametrize('workers', [1, 2])
def test_serial_and_real_process_search_match_reference(tmp_path, workers):
    inner = _inner()
    with module.SearchSession(module.GhostExecution(tmp_path, workers, 1), {'fixture': 1}, lambda *a, **k: None) as session:
        stored = [session.fold(i, lambda part=part: part) for i, part in enumerate(inner)]
        assert all(isinstance(part[0], np.memmap) and not part[0].flags.writeable for part in stored)
        assert all(part[0].flags.f_contiguous for part in stored)
        assert session.search(stored, CFG, 7, 3) == _reference(inner)
        assert session.metadata()['new_candidate_scores'] == 5
        if workers > 1:
            reports = list(session.pool(module.joblib.delayed(threadpool_info)() for _ in range(2)))
            assert all(item['num_threads'] == 1 for report in reports for item in report)


def test_parallel_arrival_order_does_not_change_near_tie_rule():
    # The original sequential comparison is stricter than simply taking argmax.
    scores = {2: .8000000000008, 1: .8, 0: .8000000000004}
    assert module.choose_candidate([0, 1, 2], scores, .7) == (0, scores[0])


def test_partial_round_and_inner_matrices_are_reused_after_interruption(tmp_path, monkeypatch):
    calls = []
    actual = module._candidate
    def interrupted(index, inner, selected, cfg, seed):
        if not selected and index == 1:
            raise RuntimeError('fixture interruption')
        return actual(index, inner, selected, cfg, seed)
    monkeypatch.setattr(module, '_candidate', interrupted)
    execution = module.GhostExecution(tmp_path, 1, 1)
    with pytest.raises(RuntimeError, match='fixture interruption'):
        with module.SearchSession(execution, {'fixture': 1}, lambda *a, **k: None) as session:
            inner = [session.fold(i, lambda part=p: p) for i, p in enumerate(_inner())]
            session.search(inner, CFG, 7, 3)
    def resumed(index, inner, selected, cfg, seed):
        calls.append((tuple(selected), index))
        return actual(index, inner, selected, cfg, seed)
    monkeypatch.setattr(module, '_candidate', resumed)
    def no_rebuild():
        raise AssertionError('Completed fold matrix was recomputed')
    with module.SearchSession(execution, {'fixture': 1}, lambda *a, **k: None) as session:
        inner = [session.fold(i, no_rebuild) for i in range(2)]
        assert session.search(inner, CFG, 7, 3) == _reference(_inner())
        assert session.reused_folds == 2 and session.reused_candidates == 1
        assert ((), 0) not in calls


def test_changed_identity_and_corrupt_matrix_are_rejected(tmp_path):
    execution = module.GhostExecution(tmp_path)
    with module.SearchSession(execution, {'fixture': 1}, lambda *a, **k: None) as session:
        session.fold(0, lambda: _inner()[0])
    with pytest.raises(ValueError, match='identity changed'):
        with module.SearchSession(execution, {'fixture': 2}, lambda *a, **k: None):
            pass
    with (tmp_path / 'inner-0.joblib').open('ab') as f:
        f.write(b'fixture corruption')
    with module.SearchSession(execution, {'fixture': 1}, lambda *a, **k: None) as session:
        with pytest.raises(ValueError, match='Corrupt Ghostbuster checkpoint'):
            session.load('inner-0')


def test_corrupt_candidate_checkpoint_is_rejected(tmp_path):
    execution = module.GhostExecution(tmp_path)
    with module.SearchSession(execution, {'fixture': 1}, lambda *a, **k: None) as session:
        session.search(_inner(), CFG, 7, 3)
    record = read_json(tmp_path / 'round-0001.json')
    record['payload']['scores']['0'] = .123
    write_json(tmp_path / 'round-0001.json', record)
    with module.SearchSession(execution, {'fixture': 1}, lambda *a, **k: None) as session:
        with pytest.raises(ValueError, match='round checkpoint changed'):
            session.search(_inner(), CFG, 7, 3)


def test_only_one_writer_can_hold_a_checkpoint_directory(tmp_path):
    execution = module.GhostExecution(tmp_path)
    with module.SearchSession(execution, {'fixture': 1}, lambda *a, **k: None):
        with pytest.raises(OSError):
            with module.SearchSession(execution, {'fixture': 1}, lambda *a, **k: None):
                pass


def _parts():
    rows = []
    for fold in range(2):
        for label in ('human', 'synthetic'):
            for i in range(3):
                rows.append({'record_id': f'train-{fold}-{label}-{i}', 'label_name': label,
                             'fold': fold, 'token_ids': [1, 2, 3, 2],
                             'weak_logprobs_0': np.log([.3, .4, .3]),
                             'weak_logprobs_1': np.log([.2 if label == 'human' else .8] * 3),
                             'weak_token_strings': ['Ġuma', 'Ġfrase', '.']})
    train = pd.DataFrame(rows)
    val, test = train.drop(columns='label_name').copy(), train.drop(columns='label_name').copy()
    val['record_id'] = 'val-' + val.record_id
    test['record_id'] = 'test-' + test.record_id
    return train, val, test


def test_identity_covers_training_labels_probabilities_and_folds_but_not_outer_labels():
    parts = _parts()
    original = module.identity(parts, CFG, 7, [(0, (), 'avg')])
    changed = deepcopy(parts)
    changed[0].loc[0, 'fold'] = 1
    assert module.identity(changed, CFG, 7, [(0, (), 'avg')]) != original
    changed = deepcopy(parts)
    changed[0].loc[0, 'label_name'] = 'synthetic'
    assert module.identity(changed, CFG, 7, [(0, (), 'avg')]) != original
    changed = deepcopy(parts)
    changed[0].at[0, 'weak_logprobs_0'] = np.log([.1, .4, .3])
    assert module.identity(changed, CFG, 7, [(0, (), 'avg')]) != original
    parts[1]['label_name'], parts[2]['label_name'] = 'ignored', 'ignored'
    assert module.identity(parts, CFG, 7, [(0, (), 'avg')]) == original


def test_completed_fit_is_restored_without_fitting_or_scoring_again(tmp_path, monkeypatch):
    from horus_benchmark.detectors import ghostbuster_adapted as ghost
    monkeypatch.setattr(ghost, 'expressions', lambda depth=3: [(0, (), 'avg')])
    parts = _parts()
    execution = module.GhostExecution(tmp_path)
    first = ghost.fit_ghostbuster(*parts, {'vocab_size': 10}, 7, execution=execution)
    def no_fit(*args, **kwargs):
        raise AssertionError('Completed final fit was recomputed')
    monkeypatch.setattr(ghost, '_ngram_fit', no_fit)
    monkeypatch.setattr(ghost, 'feature_matrix', no_fit)
    second = ghost.fit_ghostbuster(*parts, {'vocab_size': 10}, 7, execution=execution)
    np.testing.assert_array_equal(first['test_scores'], second['test_scores'])
    assert first['metadata']['selected_expressions'] == second['metadata']['selected_expressions']
    assert second['metadata']['execution']['final_fit_reused'] is True
    assert second['metadata']['original_fit_execution'] == first['metadata']['execution']


def test_worker_count_obeys_allocation(tmp_path, monkeypatch):
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '4')
    monkeypatch.delenv('HORUS_GHOST_WORKERS', raising=False)
    assert module.runtime_settings(tmp_path).workers == 4
    monkeypatch.setenv('HORUS_GHOST_WORKERS', '5')
    with pytest.raises(ValueError, match='SLURM_CPUS_PER_TASK'):
        module.runtime_settings(tmp_path)
