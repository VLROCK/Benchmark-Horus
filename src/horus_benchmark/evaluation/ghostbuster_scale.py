"""Development-only nested resource study; consumes the completed native cache."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import threading
import time

import pandas as pd
import yaml

from horus_benchmark.detectors import ghostbuster_adapted as ghost
from horus_benchmark.evaluation.advanced_data import config, load_release
from horus_benchmark.evaluation.advanced_runner import merge_features
from horus_benchmark.evaluation.research_io import checked_texts, read_json, sha256, text_hash, write_json


def settings(path: Path) -> tuple[dict, dict]:
    value = yaml.safe_load(path.read_text(encoding='utf-8'))
    if (value.get('experiment_id') != 'horus-ghostbuster-resource-scale-v1' or
            value.get('schema_version') != 1 or value.get('outer_fold') != 0 or
            value.get('per_class_area') != [100, 400] or value.get('split_seed') != 20261105 or
            value.get('selection_seed') != 20261125 or value.get('heartbeat_seconds', 0) < 1):
        raise ValueError('Unreviewed resource study settings')
    return value, config(Path(value['campaign_config']))


def source_identity(path: Path, cfg: dict) -> dict:
    campaign = config(Path(cfg['campaign_config']))
    return {'scale_config_sha256': sha256(path),
            'campaign_config_sha256': sha256(cfg['campaign_config']),
            'lm_lock_sha256': sha256(campaign['lm_lock']),
            'implementation_sha256': sha256(__file__),
            'ghostbuster_sha256': sha256(ghost.__file__)}


def cohorts(frame: pd.DataFrame, pilot_ids: set[str], levels: list[int], seed: int
            ) -> dict[int, pd.DataFrame]:
    """Nested, length-spread row samples; original group/fold roles persist."""
    if (frame.record_id.duplicated().any() or not frame.split.eq('development').all() or
            not pilot_ids <= set(frame.record_id)):
        raise ValueError('Resource cohorts require unique development-only parents')
    if (frame.groupby('probe_group_id').fold.nunique().gt(1).any() or
            frame.groupby('probe_group_id').label_name.nunique().gt(1).any() or
            frame.probe_group_id.isna().any()):
        raise ValueError('Resource source groups have inconsistent folds/labels')
    strata = list(frame.groupby(['label_name', 'broad_area'], sort=True))
    if len(strata) != 12 or set(frame.label_name) != {'human', 'synthetic'}:
        raise ValueError('Resource study requires the twelve class/area strata')
    chosen = set(pilot_ids)
    result = {}
    for count in levels:
        for _key, cell in strata:
            selected = cell.loc[cell.record_id.isin(chosen)]
            if len(selected) > count or len(cell) < count:
                raise ValueError('Insufficient or inconsistent support for nested cohort')
            extra = cell.loc[~cell.record_id.isin(chosen)].copy()
            extra['tie'] = extra.record_id.map(lambda rid: text_hash(f'{seed}|{rid}'))
            extra = extra.sort_values(['word_count_audit', 'tie', 'record_id'])
            need = count - len(selected)
            positions = [(2 * i + 1) * len(extra) // (2 * need) for i in range(need)]
            chosen.update(extra.iloc[positions].record_id)
        part = frame.loc[frame.record_id.isin(chosen)].copy()
        # Hash the GROUP rather than row, keeping roles fixed across levels.
        routing = part.probe_group_id.map(lambda group: int(text_hash(f'{seed}|{group}')[:16], 16) % 2)
        part['role'] = 'train'
        part.loc[part.fold.eq(0) & routing.eq(0), 'role'] = 'validation'
        part.loc[part.fold.eq(0) & routing.eq(1), 'role'] = 'scoring'
        if part.groupby('probe_group_id').role.nunique().gt(1).any():
            raise ValueError('Resource group crosses roles')
        for role in ('train', 'validation', 'scoring'):
            if set(part.loc[part.role.eq(role), 'label_name']) != {'human', 'synthetic'}:
                raise ValueError(f'Resource cohort has no binary support in {role}')
        result[count * 12] = part.sort_values('record_id').reset_index(drop=True)
    return result


def prepare(path: Path) -> Path:
    cfg, campaign = settings(path)
    output = Path(cfg['output_root'])
    texts, _release = load_release(campaign)
    root = Path(campaign['output_root'])
    pilot = checked_texts(root / 'inputs/pilot_texts.parquet')
    expected_hashes = texts.set_index('record_id').content_hash.to_dict()
    if any(expected_hashes.get(row.record_id) != row.content_hash for row in pilot.itertuples()):
        raise ValueError('Pilot content differs from native parents')
    split = pd.read_parquet(Path(campaign['release_dir']) / f"split_seed{cfg['split_seed']}.parquet")
    frame = texts.merge(split[['record_id', 'split', 'fold']], on='record_id', validate='one_to_one')
    development = frame.loc[frame.split.eq('development')].copy()
    if not set(pilot.record_id) <= set(development.record_id):
        raise ValueError('The resource pilot contains a frozen test ID')
    source = root / 'cache/native/ghost_weak/manifest.json'
    lm = read_json(source)
    if (lm.get('complete') is not True or
            lm['identity']['lock_sha256'] != sha256(campaign['lm_lock']) or
            lm['identity']['texts_sha256'] != sha256(root / 'inputs/texts.parquet')):
        raise ValueError('A complete native Ghostbuster cache is required')
    identity = {**source_identity(path, cfg), 'native_lm_manifest_sha256': sha256(source),
                'split_sha256': sha256(Path(campaign['release_dir']) / f"split_seed{cfg['split_seed']}.parquet"),
                'pilot_sha256': sha256(root / 'inputs/pilot_texts.parquet'),
                'baseline_cpu_sha256': sha256(root / 'cpu_pilot.json')}
    if read_json(root / 'cpu_pilot.json')['config_sha256'] != sha256(cfg['campaign_config']):
        raise ValueError('Baseline CPU pilot uses another campaign configuration')
    target = output / 'manifest.json'
    if target.exists():
        old = read_json(target)
        if old['identity'] != identity:
            raise ValueError('Existing resource plan changed; use a new experiment version')
        for entry in old['cohorts'].values():
            if sha256(entry['path']) != entry['sha256']:
                raise ValueError('Resource cohort artifact changed')
        return target
    samples = cohorts(development, set(pilot.record_id), cfg['per_class_area'], cfg['selection_seed'])
    # Validate content identities/status before allocating long-running fits.
    chosen = pd.concat(list(samples.values())).drop_duplicates('record_id')
    features = merge_features(chosen, Path(lm['scores_path']), lm['scores_sha256'],
                              ['token_ids', 'weak_logprobs_0', 'weak_logprobs_1', 'weak_token_strings'])
    if not features.feature_status.eq('ok').all():
        raise ValueError('Selected resource IDs have invalid features; inspect without replacing by scores')
    output.mkdir(parents=True, exist_ok=True)
    entries = {}
    for size, sample in samples.items():
        cohort = output / f'cohort-{size}.parquet'
        sample.drop(columns='content').to_parquet(cohort, index=False, compression='zstd')
        entries[str(size)] = {'path': str(cohort), 'sha256': sha256(cohort), 'rows': len(sample),
                              'counts': {role: len(sample.loc[sample.role.eq(role)])
                                         for role in ('train', 'validation', 'scoring')}}
    write_json(target, {'kind': 'ghostbuster_resource_scale_plan', 'identity': identity,
                        'cohorts': entries, 'baseline_pilot': str(root / 'cpu_pilot.json'),
                        'note': 'Development only; no test accuracy; original 240 CPU timing reused, not refitted.'})
    return target


def peak_rss_bytes() -> int | None:
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if platform.system() == 'Darwin' else value * 1024)
    except ImportError:
        try:
            import psutil
            return int(psutil.Process().memory_info().peak_wset)
        except (ImportError, AttributeError):
            return None


class Monitor:
    def __init__(self, directory: Path, interval: float):
        self.directory, self.interval = directory, interval
        self.start, self.cpu = time.monotonic(), time.process_time()
        self.stage, self.status = 'starting', 'running'
        self.events = []
        self.lock, self.stop = threading.Lock(), threading.Event()

    def __call__(self, event: str, **details) -> None:
        with self.lock:
            if event != 'heartbeat':
                self.stage = event
            item = {'event': event, 'stage': self.stage, 'status': self.status,
                    'elapsed_seconds': time.monotonic() - self.start,
                    'cpu_seconds': time.process_time() - self.cpu,
                    'peak_process_rss_bytes': peak_rss_bytes(), **details}
            with (self.directory / 'progress.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')
            write_json(self.directory / 'progress.json', item)
            if event != 'heartbeat':
                self.events.append(item)

    def pulse(self):
        while not self.stop.wait(self.interval):
            self('heartbeat')


def stage_timings(events: list[dict]) -> dict:
    def elapsed(name, last=False):
        values = [event['elapsed_seconds'] for event in events if event['event'] == name]
        return (values[-1] if last else values[0]) if values else None
    def delta(start, end):
        return end - start if start is not None and end is not None else None
    return {'inner_features_seconds': delta(elapsed('features_start'), elapsed('inner_fold_ready', True)),
            'symbolic_search_seconds': delta(elapsed('search_step_start'), elapsed('search_complete')),
            'final_reference_and_fit_seconds': delta(elapsed('search_complete'), elapsed('final_fit_complete')),
            'outer_scoring_seconds': delta(elapsed('final_fit_complete'), elapsed('completed'))}


def run(path: Path, size: int) -> Path:
    cfg, campaign = settings(path)
    root = Path(cfg['output_root'])
    plan = read_json(root / 'manifest.json')
    if any(plan['identity'][k] != v for k, v in source_identity(path, cfg).items()):
        raise ValueError('Scale implementation/config changed after planning')
    if str(size) not in plan['cohorts']:
        raise ValueError('Unplanned cohort size')
    entry = plan['cohorts'][str(size)]
    if sha256(entry['path']) != entry['sha256']:
        raise ValueError('Changed resource cohort')
    directory = root / f'level-{size}'
    target = directory / 'result.json'
    if target.exists():
        old = read_json(target)
        if old.get('complete') is True and old['plan_sha256'] == sha256(root / 'manifest.json'):
            return target
        raise ValueError('Existing resource result has another plan')
    source = Path(campaign['lm_cache']) / 'ghost_weak/manifest.json'
    if sha256(source) != plan['identity']['native_lm_manifest_sha256']:
        raise ValueError('Changed native probability cache')
    lm = read_json(source)
    sample = pd.read_parquet(entry['path'])
    data = merge_features(sample, Path(lm['scores_path']), lm['scores_sha256'],
                          ['token_ids', 'weak_logprobs_0', 'weak_logprobs_1', 'weak_token_strings'])
    if not data.feature_status.eq('ok').all():
        raise ValueError('Invalid features in resource cohort')
    directory.mkdir(parents=True, exist_ok=True)
    monitor = Monitor(directory, float(cfg['heartbeat_seconds']))
    monitor('fit_start', cohort_rows=len(data))
    thread = threading.Thread(target=monitor.pulse, daemon=True)
    thread.start()
    try:
        result = ghost.fit_ghostbuster(data.loc[data.role.eq('train')],
                                      data.loc[data.role.eq('validation')],
                                      data.loc[data.role.eq('scoring')], campaign,
                                      int(cfg['selection_seed']), progress=monitor)
        monitor.status = 'complete'
        monitor('completed')
        info = result['metadata']
        record = {'kind': 'ghostbuster_resource_scale_result', 'complete': True,
                  'plan_sha256': sha256(root / 'manifest.json'), 'cohort_rows': len(data),
                  'counts': entry['counts'], 'elapsed_seconds': time.monotonic() - monitor.start,
                  'cpu_seconds': time.process_time() - monitor.cpu,
                  'peak_process_rss_bytes': peak_rss_bytes(),
                  'candidate_features': info['candidate_features'],
                  'selected_features_count': len(info['selected_features']),
                  'selected_feature_indices': info['selected_features'],
                  'forward_steps': len(info['forward_selection']), 'events': monitor.events,
                  'stage_seconds': stage_timings(monitor.events),
                  'train_ids_sha256': info.get('train_ids_sha256'),
                  'human_ngram_train_documents': info.get('human_ngram_train_documents'),
                  'method_config': info.get('config'),
                  'allocated_cpus': os.environ.get('SLURM_CPUS_PER_TASK'),
                  'software': {name: importlib.metadata.version(name) for name in
                               ('numpy', 'pandas', 'scikit-learn')},
                  'note': 'Resource measurement only. No outer accuracy/AUC/thresholds reported.'}
        write_json(target, record)
    except BaseException as error:
        monitor.status = 'failed'
        monitor('failed', reason=type(error).__name__ + ':' + str(error)[:500])
        raise
    finally:
        monitor.stop.set()
        thread.join(timeout=2)
    return target


def check(path: Path, output: Path) -> Path:
    cfg, _campaign = settings(path)
    root = Path(cfg['output_root'])
    plan = read_json(root / 'manifest.json')
    if any(plan['identity'][k] != v for k, v in source_identity(path, cfg).items()):
        raise ValueError('Scale implementation/config changed after planning')
    results = []
    if sha256(plan['baseline_pilot']) != plan['identity']['baseline_cpu_sha256']:
        raise ValueError('Baseline CPU pilot changed')
    for size in plan['cohorts']:
        data = read_json(root / f'level-{size}/result.json')
        if data.get('complete') is not True or data['plan_sha256'] != sha256(root / 'manifest.json'):
            raise ValueError('Resource scale measurement incomplete')
        results.append(data)
    write_json(output, {'kind': 'ghostbuster_resource_scale_summary', 'complete': True,
                        'measurements': results,
                        'baseline': read_json(plan['baseline_pilot']),
                        'note': 'Resource trends only; no automatic approval/extrapolation to full training.'})
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'run', 'check', 'status'):
        item = sub.add_parser(name)
        item.add_argument('--config', type=Path, required=True)
        if name == 'run':
            item.add_argument('--size', type=int, required=True)
        elif name == 'check':
            item.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'status':
        cfg, _campaign = settings(args.config)
        root = Path(cfg['output_root'])
        print(json.dumps({str(size): read_json(root / f'level-{size}/progress.json')
                          if (root / f'level-{size}/progress.json').exists() else {'status': 'not_started'}
                          for size in (1200, 4800)}, indent=2))
        return 0
    target = (prepare(args.config) if args.command == 'prepare' else
              run(args.config, args.size) if args.command == 'run' else
              check(args.config, args.output))
    print(target)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
