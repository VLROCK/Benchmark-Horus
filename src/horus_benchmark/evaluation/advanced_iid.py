"""Resume the full IID campaign with isolated Ghostbuster fits and frozen caches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil

import pandas as pd
import yaml

from horus_benchmark.evaluation import advanced_runner as runner
from horus_benchmark.evaluation.advanced_data import config
from horus_benchmark.evaluation.research_io import read_json, sha256, write_json


DEFAULT_EXECUTION = Path('configs/experiments/advanced_iid_execution_v4.yaml')


def settings(path: Path = DEFAULT_EXECUTION):
    value = yaml.safe_load(path.read_text(encoding='utf-8'))
    if (value.get('schema_version') != 1 or value.get('experiment_id') != 'horus-n2-iid-operational-v4' or
            value.get('first_seed') != 20261105 or value.get('first_fold') != 0 or
            not 1 <= int(value.get('standard_bundle_size', 0)) <= 4):
        raise ValueError('Unreviewed full IID execution settings')
    for key in ('plan_name', 'summary_name', 'report_name'):
        if not re.fullmatch(r'[a-z][a-z0-9_-]+', value.get(key, '')):
            raise ValueError('Execution output names must be simple relative names')
    if (value['plan_name'], value['summary_name'], value['report_name']) != (
            'iid-operational-v4', 'summary_iid_v4', 'iid_report_v4'):
        raise ValueError('Versioned IID output names require a new execution version')
    campaign = config(Path(value['campaign_config']))
    root = Path(campaign['output_root'])
    paths = {'root': root, 'plan': root / 'plans' / f"{value['plan_name']}.csv",
             'summary_plan': root / 'plans' / f"{value['plan_name']}-summary.csv",
             'shards': root / f"{value['summary_name']}_shards",
             'summary': root / value['summary_name'], 'report': root / value['report_name'],
             'runs': root / 'runs'}
    return value, campaign, paths


def native_iid_plan(root: Path) -> Path:
    """The versioned plan leaves any older IID plans/results untouched."""
    return root / 'plans/iid-operational-v4.csv'


def _cache_ready(campaign: dict, paths: dict):
    root = paths['root']
    inputs = read_json(root / 'inputs/manifest.json')
    verified = read_json(root / 'cache_verification.json')
    if verified.get('complete') is not True or verified.get('rows') != inputs['rows']:
        raise ValueError('Complete native cache verification is required before IID')
    lock_sha = sha256(campaign['lm_lock'])
    for pair in ('falcon', 'gptj_neo', 'qwen', 'ghost_weak'):
        record = read_json(Path(campaign['lm_cache']) / pair / 'manifest.json')
        checked = verified['lm'][pair]
        if (record.get('complete') is not True or checked.get('complete') is not True or
                record.get('rows') != inputs['rows'] or checked.get('rows') != inputs['rows'] or
                record['identity']['texts_sha256'] != inputs['texts_sha256'] or
                record['identity']['lock_sha256'] != lock_sha):
            raise ValueError(f'Native probability cache mismatch: {pair}')
    pos = read_json(Path(campaign['linguistic_cache']) / 'manifest.json')
    if (pos['rows'] != inputs['rows'] or pos['texts_sha256'] != inputs['texts_sha256'] or
            pos['annotations_sha256'] != verified['upos']['annotations_sha256']):
        raise ValueError('Native POS cache differs from its verification')


def _plan(execution_path: Path = DEFAULT_EXECUTION):
    execution, campaign, paths = settings(execution_path)
    marker = read_json(paths['plan'].with_suffix('.json'))
    frame = pd.read_csv(paths['plan'], keep_default_na=False)
    expected = {(model, int(seed), int(fold)) for model in campaign['models_iid']
                for seed in campaign['seeds'] for fold in campaign['iid_folds']}
    actual = {(row.model, int(row.seed), int(row.fold)) for row in frame.itertuples()}
    if (marker.get('kind') != 'horus_advanced_plan' or marker.get('rows') != len(frame) or
            marker['sha256'] != sha256(paths['plan']) or
            marker.get('execution_config_sha256') != sha256(execution_path) or
            marker['config_sha256'] != sha256(execution['campaign_config']) or
            not frame.implementation_sha256.eq(runner.implementation_hash()).all() or
            not frame.protocol.eq('iid').all() or not frame.text_view.eq('native').all() or
            len(frame) != len(expected) or actual != expected or frame.task_id.duplicated().any() or
            any(row['task_id'] != runner.task_id(row) for row in frame.to_dict('records'))):
        raise ValueError('IID execution plan changed or incomplete; do not overwrite existing plans')
    return execution, campaign, paths, frame


def prepare(execution_path: Path = DEFAULT_EXECUTION) -> Path:
    execution, campaign, paths = settings(execution_path)
    _cache_ready(campaign, paths)
    if paths['plan'].exists():
        _plan(execution_path)
        return paths['plan']
    if paths['plan'].with_suffix('.json').exists():
        raise FileExistsError('An incomplete versioned IID plan already exists')
    runner.create_plan(Path(execution['campaign_config']), paths['plan'], ['iid'])
    marker = read_json(paths['plan'].with_suffix('.json'))
    marker['execution_config_sha256'] = sha256(execution_path)
    marker['operating_point_schema'] = 'horus-operating-points-v1'
    write_json(paths['plan'].with_suffix('.json'), marker)
    _plan(execution_path)
    return paths['plan']


def first_index(execution: dict, frame: pd.DataFrame) -> int:
    chosen = frame.index[frame.model.eq(runner.GHOST) &
                         frame.seed.eq(execution['first_seed']) & frame.fold.eq(execution['first_fold'])]
    if len(chosen) != 1:
        raise ValueError('Exactly one planned first full Ghostbuster task is required')
    return int(chosen[0])


def check_first(execution_path: Path = DEFAULT_EXECUTION) -> dict:
    execution, _, paths, frame = _plan(execution_path)
    task = frame.iloc[first_index(execution, frame)].to_dict()
    directory = paths['runs'] / task['task_id']
    result = read_json(directory / 'metrics.json')
    if (result.get('status') != 'complete' or result.get('task') != task or
            result.get('operating_points', {}).get('schema') != 'horus-operating-points-v1' or
            result.get('predictions_sha256') != sha256(directory / 'predictions.parquet') or
            not result.get('resources', {}).get('elapsed_seconds', 0) > 0):
        raise ValueError('The first full Ghostbuster task has not completed successfully')
    return {'complete': True, 'task_id': task['task_id'], 'seed': task['seed'], 'fold': task['fold'],
            'coverage': result['coverage'], 'resources': result['resources'],
            'note': 'Resource gate only; no accuracy threshold or automatic method change.'}


def command_batches(frame: pd.DataFrame, section: str, execution: dict) -> list[list[int]]:
    first = first_index(execution, frame)
    if section == 'first':
        return [[first]]
    if section == 'ghost':
        return [[int(index)] for index in frame.index[frame.model.eq(runner.GHOST)] if index != first]
    if section != 'standard':
        raise ValueError('Unknown IID detector section')
    indices = [int(index) for index in frame.index[~frame.model.eq(runner.GHOST)]]
    size = int(execution['standard_bundle_size'])
    return [indices[index:index + size] for index in range(0, len(indices), size)]


def stage_commands(stage: str, campaign_path: Path, execution_path: Path = DEFAULT_EXECUTION):
    execution, campaign, paths = settings(execution_path)
    if sha256(campaign_path) != sha256(execution['campaign_config']):
        raise ValueError('Full IID wrapper and execution config refer to different campaigns')
    def command(module, *args):
        return ['horus_benchmark.' + module, *map(str, args)]
    own = ('--config', execution_path)
    if stage == 'iid-v4-plan':
        return [command('evaluation.advanced_iid', 'prepare', *own)]
    if stage in {'iid-v4-first', 'iid-v4-standard', 'iid-v4-ghost'}:
        execution, _, paths, frame = _plan(execution_path)
        section = stage.removeprefix('iid-v4-')
        if section != 'first':
            check_first(execution_path)
        return [command('evaluation.advanced_runner', 'run-bundle', '--config', campaign_path,
                        '--plan', paths['plan'], '--indices', *batch, '--output', paths['runs'])
                for batch in command_batches(frame, section, execution)]
    if stage == 'iid-v4-check':
        return [command('evaluation.advanced_iid', 'check', *own)]
    if stage == 'iid-v4-summary-plan':
        return [command('evaluation.advanced_iid', 'summary-plan', *own)]
    if stage == 'iid-v4-summary':
        marker = read_json(paths['summary_plan'].with_suffix('.json'))
        if marker['plan_sha256'] != sha256(paths['summary_plan']):
            raise ValueError('IID summary command plan changed')
        return [command('evaluation.summarize_advanced', 'shard', '--plan', paths['summary_plan'],
                        '--index', index, '--runs', paths['runs'], '--output', paths['shards'])
                for index in range(int(marker['rows']))]
    if stage == 'iid-v4-summary-merge':
        return [command('evaluation.advanced_iid', 'summary-merge', *own)]
    raise ValueError(f'Unknown full IID stage: {stage}')


def check(execution_path: Path = DEFAULT_EXECUTION) -> dict:
    _, _, paths, frame = _plan(execution_path)
    status = runner.check_plan(paths['plan'], paths['runs'])
    for row in frame.itertuples():
        path = paths['runs'] / row.task_id / 'metrics.json'
        if path.exists():
            result = read_json(path)
            if result.get('status') == 'complete' and result.get('operating_points', {}).get('schema') != 'horus-operating-points-v1':
                raise ValueError('Completed IID task is missing the new operational metrics')
    return status


def summary_plan(execution_path: Path = DEFAULT_EXECUTION) -> Path:
    from horus_benchmark.evaluation import summarize_advanced as summary
    execution, _, paths, _ = _plan(execution_path)
    if not check(execution_path)['finished']:
        raise ValueError('IID runs are incomplete; summary will not silently skip them')
    if paths['summary_plan'].exists():
        summary._shard_plan(paths['summary_plan'])
        return paths['summary_plan']
    return summary.plan(Path(execution['campaign_config']), [paths['plan']], paths['summary_plan'])


def merge(execution_path: Path = DEFAULT_EXECUTION) -> Path:
    from horus_benchmark.evaluation import summarize_advanced as summary
    _, _, paths, _ = _plan(execution_path)
    target = paths['summary'] / 'summary.json'
    if target.exists():
        record = read_json(target)
        if record.get('complete') is not True or record['plan_sha256'] != sha256(paths['summary_plan']):
            raise ValueError('Existing IID summary has another plan')
        for name, expected in record['artifacts'].items():
            if sha256(paths['summary'] / name) != expected:
                raise ValueError('Existing IID summary artifact changed')
        return target
    return summary.merge(paths['summary_plan'], paths['shards'], paths['summary'])


def export(execution_path: Path = DEFAULT_EXECUTION) -> Path:
    execution, campaign, paths, _ = _plan(execution_path)
    if not check(execution_path)['finished']:
        raise ValueError('IID runs are incomplete')
    first = check_first(execution_path)
    target = merge(execution_path)
    record = read_json(target)
    files = {name: paths['summary'] / name for name in record['artifacts']}
    files.update({'summary.json': target, 'plans/iid.csv': paths['plan'],
                  'plans/iid.json': paths['plan'].with_suffix('.json'),
                  'execution.yaml': execution_path, 'campaign.yaml': Path(execution['campaign_config']),
                  'models.lock.json': Path(campaign['lm_lock']),
                  'cache_verification.json': paths['root'] / 'cache_verification.json'})
    from horus_benchmark.detectors.ghostbuster_execution import DEFAULT_CONFIG
    files['ghostbuster_execution.yaml'] = DEFAULT_CONFIG
    # Whitelisted summary artifacts only; no Parquet, model or probability journals.
    for name, source in files.items():
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('IID report artifacts must stay within the export directory')
        if source.suffix not in {'.csv', '.json', '.yaml', '.png', '.svg'}:
            raise ValueError('Unexpected file in IID report export')
        if not source.is_file():
            raise FileNotFoundError(f'Required IID report input missing: {source}')
    for name, source in files.items():
        destination = paths['report'] / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    write_json(paths['report'] / 'first_ghostbuster_resources.json', first)
    write_json(paths['report'] / 'export_manifest.json', {
        'kind': 'horus_iid_operational_report', 'complete': True,
        'plan_sha256': sha256(paths['plan']), 'implementation_sha256': runner.implementation_hash(),
        'artifacts': {name: sha256(paths['report'] / name)
                      for name in [*files, 'first_ghostbuster_resources.json']}})
    return paths['report']


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'first', 'check', 'summary-plan',
                                           'summary-merge', 'export', 'status'])
    parser.add_argument('--config', type=Path, default=DEFAULT_EXECUTION)
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        print(prepare(args.config))
    elif args.command == 'first':
        print(json.dumps(check_first(args.config), indent=2))
    elif args.command in {'check', 'status'}:
        _, _, paths = settings(args.config)
        if not paths['plan'].exists():
            print('IID not prepared:', paths['plan'])
            return 1 if args.command == 'check' else 0
        _, _, paths, frame = _plan(args.config)
        result = check(args.config)
        missing = set(result['missing_indices'])
        for model, rows in frame.groupby('model', sort=True):
            print(f'{model}: {sum(index not in missing for index in rows.index)}/{len(rows)} finished')
        print(json.dumps({**result, 'missing_count': len(result['missing_indices']),
                          'missing_indices': result['missing_indices'][:15]}, indent=2))
        execution, _, _, frame = _plan(args.config)
        first = frame.iloc[first_index(execution, frame)]
        progress_path = paths['runs'] / first.task_id / 'progress.json'
        if progress_path.exists():
            progress = read_json(progress_path)
            print('First Ghostbuster progress:', json.dumps({key: progress.get(key) for key in (
                'stage', 'status', 'elapsed_seconds', 'cpu_seconds', 'peak_process_rss_bytes')}))
        if args.command == 'check' and not result['finished']:
            return 1
    elif args.command == 'summary-plan':
        print(summary_plan(args.config))
    elif args.command == 'summary-merge':
        print(merge(args.config))
    else:
        print(export(args.config))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
