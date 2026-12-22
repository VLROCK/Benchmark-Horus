"""Resource-study protocol tests, exclusively on fabricated documents/scores."""
from pathlib import Path

import pandas as pd
import pytest

from horus_benchmark.evaluation import ghostbuster_scale as module
from horus_benchmark.evaluation.research_io import read_json, sha256, text_hash, write_json


def _development():
    rows = []
    for label in ('human', 'synthetic'):
        for area in range(6):
            for i in range(16):
                rid = f'{label}-{area}-{i}'
                rows.append({'record_id': rid, 'probe_group_id': rid, 'fold': i % 5,
                             'label_name': label, 'broad_area': str(area),
                             'word_count_audit': i + 10, 'split': 'development'})
    return pd.DataFrame(rows)


def test_nested_samples_keep_test_out_and_preserve_frozen_group_roles():
    data = _development()
    pilot = set(data.loc[data.record_id.str.endswith(('-0', '-1')), 'record_id'])
    result = module.cohorts(data, pilot, [4, 8], 20261125)
    assert set(result) == {48, 96}
    assert pilot <= set(result[48].record_id) <= set(result[96].record_id)
    roles = result[96].set_index('record_id').role
    assert result[48].set_index('record_id').role.equals(roles.loc[result[48].record_id])
    for part in result.values():
        assert part.groupby(['label_name', 'broad_area']).size().nunique() == 1
        assert not part.groupby('probe_group_id').role.nunique().gt(1).any()
        assert not part.loc[part.role.eq('train'), 'fold'].eq(0).any()
    data.loc[0, 'split'] = 'test'
    with pytest.raises(ValueError, match='development-only'):
        module.cohorts(data, pilot, [4], 20261125)


def test_resource_sampling_refuses_groups_across_inner_folds():
    data = _development()
    data.loc[1, 'probe_group_id'] = data.loc[0, 'probe_group_id']
    with pytest.raises(ValueError, match='inconsistent folds'):
        module.cohorts(data, set(), [4], 20261125)


def test_stage_times_separate_feature_search_fit_and_scoring():
    events = [{'event': name, 'elapsed_seconds': seconds} for name, seconds in [
        ('features_start', 1), ('inner_fold_ready', 3), ('inner_fold_ready', 8),
        ('search_step_start', 10), ('search_step_start', 15), ('search_complete', 20),
        ('final_fit_complete', 24), ('completed', 25)]]
    assert module.stage_timings(events) == {
        'inner_features_seconds': 7, 'symbolic_search_seconds': 10,
        'final_reference_and_fit_seconds': 4, 'outer_scoring_seconds': 1}


def test_prepare_excludes_frozen_test_and_refuses_invalid_cache_rows(tmp_path, monkeypatch):
    data = _development()
    frozen = data.groupby(['label_name', 'broad_area'], sort=True).tail(1).copy()
    data.loc[frozen.index, 'split'] = 'test'
    data['content'] = data.record_id.map(lambda rid: 'Texto fabricado ' + rid)
    data['content_hash'] = data.content.map(text_hash)
    root, release, output = (tmp_path / name for name in ('campaign', 'release', 'scale'))
    (root / 'inputs').mkdir(parents=True)
    release.mkdir()
    data[['record_id', 'fold', 'split']].to_parquet(release / 'split_seed20261105.parquet', index=False)
    data.to_parquet(root / 'inputs/texts.parquet', index=False)
    pilot = data.loc[data.record_id.str.endswith(('-0', '-1'))]
    pilot.to_parquet(root / 'inputs/pilot_texts.parquet', index=False)
    campaign_config = tmp_path / 'campaign.yaml'
    campaign_config.write_text('fixture: true\n', encoding='utf-8')
    lock = tmp_path / 'lock.json'
    write_json(lock, {'fixture': True})
    cfg = {'output_root': str(output), 'campaign_config': str(campaign_config),
           'selection_seed': 20261125, 'split_seed': 20261105, 'per_class_area': [4, 8]}
    campaign = {'output_root': str(root), 'release_dir': str(release), 'lm_lock': str(lock)}
    write_json(root / 'cpu_pilot.json', {'config_sha256': sha256(campaign_config)})
    pair = root / 'cache/native/ghost_weak'
    pair.mkdir(parents=True)
    scores = data[['record_id', 'content_hash']].copy()
    scores['status'] = 'ok'
    for key, value in {'token_ids': [1, 2], 'weak_logprobs_0': [-.5],
                       'weak_logprobs_1': [-.4], 'weak_token_strings': ['token']}.items():
        scores[key] = [value for _ in range(len(scores))]
    score_path = pair / 'scores.parquet'
    scores.to_parquet(score_path, index=False)
    lm_manifest = {'complete': True, 'identity': {'lock_sha256': sha256(lock),
                   'texts_sha256': sha256(root / 'inputs/texts.parquet')},
                   'scores_path': str(score_path), 'scores_sha256': sha256(score_path)}
    write_json(pair / 'manifest.json', lm_manifest)
    monkeypatch.setattr(module, 'settings', lambda _: (cfg, campaign))
    monkeypatch.setattr(module, 'source_identity', lambda *_: {'fixture': 'fixed'})
    monkeypatch.setattr(module, 'load_release', lambda _: (data.drop(columns=['split', 'fold']), {}))
    marker = module.prepare(tmp_path / 'scale.yaml')
    assert module.prepare(tmp_path / 'scale.yaml') == marker
    for item in read_json(marker)['cohorts'].values():
        cohort = pd.read_parquet(item['path'])
        assert set(cohort.record_id).isdisjoint(frozen.record_id)
        assert set(pilot.record_id) <= set(cohort.record_id)
    cfg['output_root'] = str(tmp_path / 'invalid_scale')
    scores.loc[scores.record_id.eq(pilot.iloc[0].record_id), 'status'] = 'invalid'
    scores.to_parquet(score_path, index=False)
    lm_manifest['scores_sha256'] = sha256(score_path)
    write_json(pair / 'manifest.json', lm_manifest)
    with pytest.raises(ValueError, match='invalid features'):
        module.prepare(tmp_path / 'scale.yaml')


def test_run_exports_resource_progress_not_accuracy_and_resumes(tmp_path, monkeypatch):
    root = tmp_path / 'scale'
    native = tmp_path / 'native'
    native.mkdir()
    root.mkdir()
    rows = []
    for role in ('train', 'validation', 'scoring'):
        for label in ('human', 'synthetic'):
            rid = f'{role}-{label}'
            rows.append({'record_id': rid, 'probe_group_id': rid, 'content_hash': rid,
                         'label_name': label, 'fold': 1, 'role': role})
    cohort = root / 'cohort.parquet'
    pd.DataFrame(rows).to_parquet(cohort, index=False)
    probability = pd.DataFrame(rows)[['record_id', 'content_hash']]
    probability['status'] = 'ok'
    for key, value in {'token_ids': [1, 2], 'weak_logprobs_0': [-.5],
                       'weak_logprobs_1': [-.4], 'weak_token_strings': ['text']}.items():
        probability[key] = [value for _ in rows]
    score_path = native / 'scores.parquet'
    probability.to_parquet(score_path, index=False)
    write_json(native / 'manifest.json', {'scores_path': str(score_path),
                                          'scores_sha256': sha256(score_path)})
    cfg = {'output_root': str(root), 'heartbeat_seconds': .05, 'selection_seed': 20261125}
    campaign = {'lm_cache': str(tmp_path)}
    (tmp_path / 'ghost_weak').mkdir()
    # The runner expects the standard pair directory beneath lm_cache.
    campaign['lm_cache'] = str(native.parent)
    manifest = native / 'manifest.json'
    pair = tmp_path / 'ghost_weak/manifest.json'
    pair.write_bytes(manifest.read_bytes())
    monkeypatch.setattr(module, 'settings', lambda _: (cfg, campaign))
    monkeypatch.setattr(module, 'source_identity', lambda *_: {'fixed': 'fixture'})
    write_json(root / 'manifest.json', {'identity': {'fixed': 'fixture',
               'native_lm_manifest_sha256': sha256(pair)}, 'cohorts': {'1200': {
               'path': str(cohort), 'sha256': sha256(cohort), 'rows': len(rows),
               'counts': {'train': 2, 'validation': 2, 'scoring': 2}}}})
    calls = []
    def fit(train, validation, scoring, _cfg, _seed, *, progress):
        calls.append(len(train))
        assert set(train.record_id).isdisjoint(validation.record_id)
        assert set(train.record_id).isdisjoint(scoring.record_id)
        progress('search_step_selected', step=1, expression_index=0, candidate_evaluations=1)
        return {'metadata': {'candidate_features': 2534, 'selected_features': [0],
                             'forward_selection': [{'expression_index': 0}]}}
    monkeypatch.setattr(module.ghost, 'fit_ghostbuster', fit)
    target = module.run(tmp_path / 'cfg.yaml', 1200)
    result = read_json(target)
    assert result['complete'] is True
    assert result['selected_features_count'] == 1
    assert result['elapsed_seconds'] >= 0
    assert result['peak_process_rss_bytes'] is None or result['peak_process_rss_bytes'] > 0
    assert 'roc_auc' not in str(result) and 'accuracy' not in result
    assert read_json(target.parent / 'progress.json')['status'] == 'complete'
    module.run(tmp_path / 'cfg.yaml', 1200)
    assert calls == [2]
    pair.write_text('{}', encoding='utf-8')
    # A completed resource result remains tied to its immutable study plan;
    # changing the plan cannot silently reuse that completed fit.
    changed = read_json(root / 'manifest.json')
    changed['identity']['fixed'] = 'different'
    write_json(root / 'manifest.json', changed)
    with pytest.raises(ValueError, match='changed after planning'):
        module.run(tmp_path / 'cfg.yaml', 1200)

