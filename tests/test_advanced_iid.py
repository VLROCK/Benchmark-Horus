"""IID dispatch, reuse and report gates using synthetic manifests only."""
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest
import yaml

from horus_benchmark.evaluation import advanced_iid as module
from horus_benchmark.evaluation.advanced_campaign import detector_batches
from horus_benchmark.evaluation.research_io import read_json, sha256, write_json


@pytest.fixture
def setup(tmp_path, monkeypatch):
    original = yaml.safe_load(Path('configs/experiments/advanced_detectors_n2_v1.yaml').read_text())
    campaign_path = tmp_path / 'campaign.yaml'
    campaign_path.write_text('fixture: true\n')
    cfg = {**original, 'output_root': str(tmp_path / 'run'),
           'lm_lock': str(tmp_path / 'lock.json')}
    write_json(Path(cfg['lm_lock']), {'fixture': True})
    execution = yaml.safe_load(module.DEFAULT_EXECUTION.read_text())
    execution['campaign_config'] = str(campaign_path)
    execution_path = tmp_path / 'execution.yaml'
    execution_path.write_text(yaml.safe_dump(execution))
    monkeypatch.setattr(module, 'config', lambda _: cfg)
    _, _, paths = module.settings(execution_path)
    rows = []
    implementation = module.runner.implementation_hash()
    for seed in cfg['seeds']:
        for model in cfg['models_iid']:
            for fold in cfg['iid_folds']:
                row = {'model': model, 'protocol': 'iid', 'target': 'all', 'source_area': '',
                       'seed': seed, 'fold': fold, 'manifest_path': 'fixture.parquet',
                       'manifest_sha256': 'fixture', 'config_sha256': sha256(campaign_path),
                       'text_view': 'native', 'text_view_sha256': '',
                       'classical_config_sha256': 'fixture', 'lm_lock_sha256': sha256(cfg['lm_lock']),
                       'implementation_sha256': implementation}
                row['task_id'] = module.runner.task_id(row)
                rows.append(row)
    paths['plan'].parent.mkdir(parents=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(paths['plan'], index=False)
    write_json(paths['plan'].with_suffix('.json'), {
        'kind': 'horus_advanced_plan', 'rows': len(frame), 'sha256': sha256(paths['plan']),
        'config_sha256': sha256(campaign_path), 'execution_config_sha256': sha256(execution_path)})
    return execution_path, execution, cfg, paths, frame


def _completed_first(setup):
    execution_path, execution, cfg, paths, frame = setup
    task = frame.iloc[module.first_index(execution, frame)].to_dict()
    directory = paths['runs'] / task['task_id']
    directory.mkdir(parents=True)
    prediction = directory / 'predictions.parquet'
    prediction.write_bytes(b'fixture predictions; never read as a real score table')
    write_json(directory / 'metrics.json', {
        'status': 'complete', 'task': task, 'predictions_sha256': sha256(prediction),
        'coverage': {'test_eligible': 4}, 'resources': {'elapsed_seconds': 12.0},
        'operating_points': {'schema': 'horus-operating-points-v1'}})
    return directory


def test_iid_dispatch_covers_exactly_240_tasks_and_never_repeats_first(setup):
    path, execution, _, _, frame = setup
    module._plan(path)
    first = module.command_batches(frame, 'first', execution)
    standard = module.command_batches(frame, 'standard', execution)
    ghost = module.command_batches(frame, 'ghost', execution)
    assert len(first) == 1 and len(first[0]) == 1
    assert len(standard) == 57 and sum(map(len, standard)) == 225
    assert len(ghost) == 14 and all(len(batch) == 1 for batch in ghost)
    indices = [index for batch in first + standard + ghost for index in batch]
    assert sorted(indices) == list(range(240)) and len(set(indices)) == 240
    assert all(frame.iloc[index].model != module.runner.GHOST for batch in standard for index in batch)
    assert all(frame.iloc[batch[0]].model == module.runner.GHOST for batch in ghost)


def test_generic_dispatch_also_isolates_ghost_in_ood_and_common():
    frame = pd.DataFrame({'model': ['stylo_svm', 'alta_vote', module.runner.GHOST,
                                   module.runner.GHOST, 'alta_nb', 'alta_pos']})
    batches = detector_batches(frame)
    assert batches == [[0, 1], [2], [3], [4, 5]]


def test_first_resource_gate_needs_valid_result_but_no_accuracy_target(setup):
    path = setup[0]
    with pytest.raises(FileNotFoundError):
        module.check_first(path)
    directory = _completed_first(setup)
    assert module.check_first(path)['resources']['elapsed_seconds'] == 12
    record = read_json(directory / 'metrics.json')
    record['resources']['elapsed_seconds'] = 0
    write_json(directory / 'metrics.json', record)
    with pytest.raises(ValueError, match='not completed'):
        module.check_first(path)


def test_stage_commands_use_single_ghost_and_cannot_bypass_first_gate(setup):
    path, execution, _, _, _ = setup
    campaign = Path(execution['campaign_config'])
    with pytest.raises(FileNotFoundError):
        module.stage_commands('iid-v4-standard', campaign, path)
    _completed_first(setup)
    for name, expected in [('first', 1), ('standard', 57), ('ghost', 14)]:
        commands = module.stage_commands('iid-v4-' + name, campaign, path)
        assert len(commands) == expected
        assert all(command[0].endswith('advanced_runner') for command in commands)
        for command in commands:
            indices = command[command.index('--indices') + 1:command.index('--output')]
            assert len(indices) <= (4 if name == 'standard' else 1)


def test_stale_or_incomplete_execution_plan_is_not_overwritten(setup):
    path, _, _, paths, frame = setup
    frame.loc[0, 'implementation_sha256'] = 'old-code'
    frame.to_csv(paths['plan'], index=False)
    marker = read_json(paths['plan'].with_suffix('.json'))
    marker['sha256'] = sha256(paths['plan'])
    write_json(paths['plan'].with_suffix('.json'), marker)
    with pytest.raises(ValueError, match='plan changed'):
        module._plan(path)


def test_prepare_reuses_a_valid_existing_plan_without_replanning(setup, monkeypatch):
    path, _, _, paths, _ = setup
    monkeypatch.setattr(module, '_cache_ready', lambda *_args: None)
    def no_plan(*_args, **_kwargs):
        raise AssertionError('A valid resumed plan must not be regenerated')
    monkeypatch.setattr(module.runner, 'create_plan', no_plan)
    digest = sha256(paths['plan'])
    assert module.prepare(path) == paths['plan']
    assert sha256(paths['plan']) == digest


@pytest.mark.parametrize('previous', [2, 3])
def test_v4_execution_preserves_old_failed_plan_and_completion_marker(setup, monkeypatch, previous):
    path, _, _, paths, _ = setup
    legacy = paths['root'] / f'plans/iid-operational-v{previous}.csv'
    legacy.write_text('old immutable execution\n')
    marker = paths['root'] / f'jobs/completed/iid-v{previous}-first/00000.json'
    write_json(marker, {'returncode': 1, 'attempt': 'old float32'})
    before = (sha256(legacy), sha256(marker))
    plan_content = paths['plan'].read_bytes()
    plan_marker = read_json(paths['plan'].with_suffix('.json'))
    paths['plan'].unlink()
    paths['plan'].with_suffix('.json').unlink()
    def create_plan(campaign, output, protocols):
        assert output == paths['plan'] and protocols == ['iid']
        output.write_bytes(plan_content)
        write_json(output.with_suffix('.json'), plan_marker)
    monkeypatch.setattr(module.runner, 'create_plan', create_plan)
    monkeypatch.setattr(module, '_cache_ready', lambda *_args: None)
    assert module.prepare(path) == module.native_iid_plan(paths['root'])
    assert paths['plan'].name == 'iid-operational-v4.csv'
    command = module.stage_commands('iid-v4-plan', Path(setup[1]['campaign_config']), path)
    assert command[0][1] == 'prepare'
    assert (sha256(legacy), sha256(marker)) == before
    with pytest.raises(ValueError, match='Unknown full IID stage'):
        module.stage_commands(f'iid-v{previous}-first', Path(setup[1]['campaign_config']), path)


def test_report_export_contains_only_selected_artifacts_and_hashes(setup, monkeypatch):
    path, _, _, paths, _ = setup
    _completed_first(setup)
    monkeypatch.setattr(module, 'check', lambda *_args: {'finished': True})
    write_json(paths['root'] / 'cache_verification.json', {'complete': True, 'rows': 4})
    paths['summary'].mkdir(parents=True)
    (paths['summary'] / 'operating_points.csv').write_text('precision,recall,f1\n1,1,1\n')
    target = paths['summary'] / 'summary.json'
    write_json(target, {'complete': True, 'artifacts': {'operating_points.csv':
               sha256(paths['summary'] / 'operating_points.csv')}})
    monkeypatch.setattr(module, 'merge', lambda *_args: target)
    report = module.export(path)
    record = read_json(report / 'export_manifest.json')
    assert record['complete'] is True
    assert 'first_ghostbuster_resources.json' in record['artifacts']
    assert all(sha256(report / name) == digest for name, digest in record['artifacts'].items())
    assert not list(report.rglob('*.parquet'))
    assert not list(report.rglob('*.joblib'))
    write_json(target, {'complete': True, 'artifacts': {'../outside.csv': 'irrelevant'}})
    with pytest.raises(ValueError, match='stay within'):
        module.export(path)


def test_cache_preflight_reuses_current_manifests_and_rejects_wrong_lock(setup):
    _, _, cfg, paths, _ = setup
    cfg = deepcopy(cfg)
    cfg['lm_cache'] = str(paths['root'] / 'cache/native')
    cfg['linguistic_cache'] = str(paths['root'] / 'linguistic/native')
    write_json(paths['root'] / 'inputs/manifest.json', {'rows': 4, 'texts_sha256': 'texts'})
    verified = {'complete': True, 'rows': 4, 'lm': {}, 'upos': {'annotations_sha256': 'pos'}}
    for pair in ('falcon', 'gptj_neo', 'qwen', 'ghost_weak'):
        verified['lm'][pair] = {'complete': True, 'rows': 4}
        write_json(Path(cfg['lm_cache']) / pair / 'manifest.json', {
            'complete': True, 'rows': 4,
            'identity': {'texts_sha256': 'texts', 'lock_sha256': sha256(cfg['lm_lock'])}})
    write_json(Path(cfg['linguistic_cache']) / 'manifest.json', {
        'rows': 4, 'texts_sha256': 'texts', 'annotations_sha256': 'pos'})
    write_json(paths['root'] / 'cache_verification.json', verified)
    module._cache_ready(cfg, paths)
    write_json(Path(cfg['lm_cache']) / 'falcon/manifest.json', {
        'complete': True, 'rows': 4, 'identity': {'texts_sha256': 'texts', 'lock_sha256': 'wrong'}})
    with pytest.raises(ValueError, match='falcon'):
        module._cache_ready(cfg, paths)
