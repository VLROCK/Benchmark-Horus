"""Execution-only parallelism and verified checkpoints for the full search."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time

import joblib
import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from horus_benchmark.evaluation.research_io import read_json, sha256, write_json


DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / 'configs/experiments/ghostbuster_execution_v1.yaml'


@dataclass(frozen=True)
class GhostExecution:
    directory: Path | None = None
    workers: int = 1
    checkpoint_every: int = 32


def runtime_settings(directory: Path) -> GhostExecution:
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding='utf-8'))
    if (cfg.get('schema_version') != 1 or cfg.get('backend') != 'loky' or
            cfg.get('inner_threads') != 1 or cfg.get('matrix_order') != 'F' or cfg.get('workers') != 8 or
            cfg.get('checkpoint_every') != 32):
        raise ValueError('Unreviewed Ghostbuster execution settings')
    allocation = int(os.environ.get('SLURM_CPUS_PER_TASK', cfg['workers']))
    workers = int(os.environ.get('HORUS_GHOST_WORKERS', min(cfg['workers'], allocation)))
    if not 1 <= workers <= allocation:
        raise ValueError('Ghostbuster workers must fit SLURM_CPUS_PER_TASK')
    return GhostExecution(directory, workers, cfg['checkpoint_every'])


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def identity(parts, cfg, seed, grammar) -> dict:
    """Hash cached observations and training labels; never read outer labels."""
    digest = hashlib.sha256()
    for role, frame in zip(('train', 'validation', 'test'), parts):
        digest.update(role.encode())
        for row in frame.itertuples(index=False):
            metadata = [str(row.record_id), list(row.weak_token_strings)]
            if role == 'train':
                metadata += [str(row.label_name), int(row.fold), str(getattr(row, 'probe_group_id', ''))]
            digest.update(json.dumps(metadata, ensure_ascii=False).encode())
            for name, dtype in (('token_ids', '<i8'), ('weak_logprobs_0', '<f8'),
                                ('weak_logprobs_1', '<f8')):
                values = np.asarray(getattr(row, name), dtype=dtype)
                digest.update(len(values).to_bytes(8, 'little'))
                digest.update(values.tobytes())
    sources = [Path(__file__), Path(__file__).with_name('ghostbuster_adapted.py')]
    return {'schema': 'horus-ghost-search-v1', 'observations': digest.hexdigest(),
            'config': cfg, 'seed': int(seed), 'grammar': _digest(grammar),
            'sources': {path.name: sha256(path) for path in sources},
            'software': {name: importlib.metadata.version(name)
                         for name in ('numpy', 'scipy', 'scikit-learn', 'joblib')}}


def candidate_auc(inner, columns, cfg, seed, handcrafted=False):
    from horus_benchmark.detectors.ghostbuster_adapted import _pipeline
    from sklearn.metrics import roc_auc_score
    started = time.process_time()
    included = ([*range(7)] if handcrafted else []) + [7 + index for index in columns]
    scores = []
    for xfit, yfit, xheld, yheld in inner:
        model = _pipeline(cfg, seed)
        model.fit(xfit[:, included], yfit)
        scores.append(roc_auc_score(yheld, model.predict_proba(xheld[:, included])[:, 1]))
    return float(np.mean(scores)), time.process_time() - started


def _candidate(index, inner, selected, cfg, seed):
    value, cpu = candidate_auc(inner, [*selected, index], cfg, seed)
    return index, value, cpu


def choose_candidate(remaining, scores, current):
    """Reduce in the original grammar order, independent of worker arrival."""
    best, value = None, current
    for index in remaining:
        if scores[index] > value + 1e-12:
            best, value = index, scores[index]
    return best, value


class SearchSession:
    def __init__(self, execution: GhostExecution, signature: dict, emit):
        if execution.workers < 1 or execution.checkpoint_every < 1:
            raise ValueError('Positive workers and checkpoint interval required')
        if execution.workers > 1 and execution.directory is None:
            raise ValueError('Parallel search requires persistent memory-mapped matrices')
        self.execution, self.signature, self.emit = execution, signature, emit
        self.root = execution.directory
        self.stack = ExitStack()
        self.lock = None
        self.reused_folds = self.reused_candidates = self.new_candidates = 0
        self.worker_cpu_seconds = 0.0
        self.pool = None

    def __enter__(self):
        try:
            if self.root is not None:
                self.root.mkdir(parents=True, exist_ok=True)
                self.lock = (self.root / 'writer.lock').open('a+b')
                if self.lock.tell() == 0:
                    self.lock.write(b'0')
                    self.lock.flush()
                self.lock.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(self.lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                path = self.root / 'identity.json'
                if path.exists() and read_json(path) != self.signature:
                    raise ValueError('Ghostbuster checkpoint identity changed; refusing reuse')
                if not path.exists():
                    write_json(path, self.signature)
            self.stack.enter_context(threadpool_limits(limits=1))
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        try:
            self.stack.close()
        finally:
            if self.lock is not None:
                self.lock.close()  # OS releases the lock even after process termination.
                self.lock = None

    def load(self, name, *, mmap=False):
        if self.root is None:
            return None
        marker = self.root / f'{name}.json'
        if not marker.exists():
            return None
        value = read_json(marker)
        path = self.root / f'{name}.joblib'
        if value.get('identity') != _digest(self.signature) or sha256(path) != value['sha256']:
            raise ValueError(f'Corrupt Ghostbuster checkpoint: {name}')
        return joblib.load(path, mmap_mode='r' if mmap else None)

    def save(self, name, value, *, compress=0):
        if self.root is None:
            return
        path = self.root / f'{name}.joblib'
        temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
        try:
            joblib.dump(value, temporary, compress=compress)
            os.replace(temporary, path)
            write_json(self.root / f'{name}.json', {
                'identity': _digest(self.signature), 'sha256': sha256(path)})
        finally:
            temporary.unlink(missing_ok=True)

    def fold(self, number, build):
        name = f'inner-{number}'
        stored = self.load(name, mmap=True)
        if stored is not None:
            self.reused_folds += 1
            self.emit('inner_fold_reused', fold=int(number))
            return stored
        value = tuple(np.asfortranarray(part) if part.ndim == 2 else part for part in build())
        self.save(name, value)
        return self.load(name, mmap=True) if self.root is not None else value

    def _round(self, step, selected, remaining):
        path = None if self.root is None else self.root / f'round-{step:04d}.json'
        scores = {}
        if path is not None and path.exists():
            record = read_json(path)
            payload = record['payload']
            if (record['sha256'] != _digest(payload) or payload['selected'] != selected or
                    payload['identity'] != _digest(self.signature)):
                raise ValueError('Ghostbuster round checkpoint changed')
            scores = {int(index): value for index, value in payload['scores'].items()}
            if (not set(scores) <= set(remaining) or
                    any(not math.isfinite(value) or not 0 <= value <= 1 for value in scores.values())):
                raise ValueError('Invalid cached Ghostbuster candidate score')
        self.reused_candidates += len(scores)
        return path, scores

    def _save_round(self, path, selected, scores):
        if path is not None:
            payload = {'identity': _digest(self.signature), 'selected': selected,
                       'scores': {str(index): value for index, value in sorted(scores.items())}}
            write_json(path, {'payload': payload, 'sha256': _digest(payload)})

    def search(self, inner, cfg, seed, count):
        baseline = self.load('baseline')
        if baseline is None:
            baseline = candidate_auc(inner, [], cfg, seed, handcrafted=True)[0]
            self.save('baseline', baseline)
        selected, remaining, history, current = [], list(range(count)), [], 0.0
        evaluations = 1
        while remaining:
            step = len(selected) + 1
            path, scores = self._round(step, selected, remaining)
            evaluations += len(scores)
            self.emit('search_step_start', step=step, remaining=len(remaining),
                      candidate_evaluations=evaluations, cached_candidates=len(scores),
                      workers=self.execution.workers)
            missing = [index for index in remaining if index not in scores]
            if missing and self.execution.workers > 1 and self.pool is None:
                self.stack.enter_context(joblib.parallel_config(backend='loky', inner_max_num_threads=1))
                self.pool = self.stack.enter_context(joblib.Parallel(
                    n_jobs=self.execution.workers, return_as='generator_unordered',
                    batch_size=1, pre_dispatch='2*n_jobs', max_nbytes=None))
            results = (self.pool(joblib.delayed(_candidate)(i, inner, selected, cfg, seed) for i in missing)
                       if missing and self.pool is not None else
                       (_candidate(i, inner, selected, cfg, seed) for i in missing))
            dirty = 0
            try:
                for index, value, cpu in results:
                    if not math.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError('Nonfinite or invalid Ghostbuster candidate ROC-AUC')
                    scores[index] = value
                    self.new_candidates += 1
                    if self.execution.workers > 1:
                        self.worker_cpu_seconds += cpu
                    evaluations += 1
                    dirty += 1
                    if dirty >= self.execution.checkpoint_every:
                        self._save_round(path, selected, scores)
                        dirty = 0
                    if evaluations % 100 == 0:
                        self.emit('search_progress', step=step, candidate_evaluations=evaluations,
                                  cached_candidates=self.reused_candidates, workers=self.execution.workers)
            finally:
                if dirty:
                    self._save_round(path, selected, scores)
            best, value = choose_candidate(remaining, scores, current)
            if best is None:
                break
            selected.append(best)
            remaining.remove(best)
            history.append({'expression_index': best, 'inner_roc_auc': value})
            current = value
            self.emit('search_step_selected', step=len(selected), expression_index=int(best),
                      candidate_evaluations=evaluations)
        self.emit('search_complete', selected_features=len(selected), candidate_evaluations=evaluations)
        return baseline, selected, history, current

    def metadata(self, final_reused=False):
        return {'schema': 'horus-ghost-execution-v1', 'workers': self.execution.workers,
                'inner_threads': 1, 'checkpoint_every': self.execution.checkpoint_every,
                'reused_inner_folds': self.reused_folds, 'reused_candidate_scores': self.reused_candidates,
                'new_candidate_scores': self.new_candidates, 'final_fit_reused': final_reused,
                'worker_candidate_cpu_seconds_this_attempt': self.worker_cpu_seconds,
                'checkpoint_identity': _digest(self.signature)}
