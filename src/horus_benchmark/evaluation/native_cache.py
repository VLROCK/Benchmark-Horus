"""Reuse frozen pilot rows without changing the identity of the LM scorer.

The original lm_cache.py/linguistic_cache.py are intentionally unchanged so
their existing pilot hashes and checkpoints remain usable.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import pandas as pd

from horus_benchmark.evaluation import linguistic_cache as pos, lm_cache as lm
from horus_benchmark.evaluation.advanced_data import config
from horus_benchmark.evaluation.research_io import checked_texts, read_json, sha256, write_json


def _pilot_pos(texts_path: Path, resources: Path, source: Path) -> pd.DataFrame:
    pos._locked(resources)
    marker = read_json(source / 'manifest.json')
    frame = pd.read_parquet(source / 'annotations.parquet')
    texts = checked_texts(texts_path)
    if (marker['resources_sha256'] != sha256(resources / 'horus_pt_resources.lock.json') or
            marker['texts_sha256'] != sha256(texts_path) or
            marker['annotations_sha256'] != sha256(source / 'annotations.parquet') or
            marker['rows'] != len(frame) or frame.record_id.duplicated().any()):
        raise ValueError('Pilot POS cache identity changed')
    if (frame.record_id.tolist() != texts.record_id.tolist() or
            frame.content_hash.tolist() != texts.content_hash.tolist() or
            not set(frame.status) <= {'ok', 'invalid'}):
        raise ValueError('Pilot POS rows differ from source texts')
    return frame


def seed_lm(config_path: Path, output: Path) -> Path:
    """Seed only unfinished native journals, keyed by ID AND content hash."""
    cfg = config(config_path)
    root = Path(cfg['output_root'])
    native_path, pilot_path = root / 'inputs/texts.parquet', root / 'inputs/pilot_texts.parquet'
    native = checked_texts(native_path)
    pilot = checked_texts(pilot_path)
    expected = native.set_index('record_id').content_hash.to_dict()
    if any(expected.get(row.record_id) != row.content_hash for row in pilot.itertuples()):
        raise ValueError('Pilot texts are not unchanged members of native population')
    size = int(cfg['shard_size'])
    destinations = {rid: i // size for i, rid in enumerate(native.record_id)}
    reports = {}
    for pair in ('falcon', 'gptj_neo', 'qwen', 'ghost_weak'):
        source, target = root / 'cache/pilot' / pair, root / 'cache/native' / pair
        checked = lm.check(Path(cfg['lm_config']), Path(cfg['lm_lock']), pilot_path,
                           pair, source, size)
        if not checked['complete']:
            raise ValueError(f'Incomplete pilot: {pair}')
        table = lm.load_scores(source)
        marker = read_json(source / 'manifest.json')
        if marker['identity'] != lm._identity(Path(cfg['lm_config']), Path(cfg['lm_lock']),
                                              pilot_path, pair, size, None):
            raise ValueError('Pilot probability implementation or inputs changed')
        identity = lm._identity(Path(cfg['lm_config']), Path(cfg['lm_lock']),
                                native_path, pair, size, None)
        target.mkdir(parents=True, exist_ok=True)
        identity_path = target / 'cache_identity.json'
        if identity_path.exists() and read_json(identity_path) != identity:
            raise ValueError('Existing native cache has another identity')
        if not identity_path.exists():
            write_json(identity_path, identity)
        # Use the original journal records, avoiding array/type conversions.
        records = []
        for i in range(math.ceil(len(pilot) / size)):
            records.extend(lm._journal(source / 'shards' / f'{i:05d}.jsonl', repair=False))
        if set(table.record_id) != {row['record_id'] for row in records}:
            raise ValueError('Pilot merged table and journals disagree')
        added = existing = 0
        for index in sorted({destinations[row['record_id']] for row in records}):
            folder = target / 'shards'
            folder.mkdir(exist_ok=True)
            journal = folder / f'{index:05d}.jsonl'
            completion = journal.with_suffix('.json')
            prior = lm._journal(journal, repair=not completion.exists())
            assigned = set(native.iloc[index * size:(index + 1) * size].record_id)
            if (len({row['record_id'] for row in prior}) != len(prior) or
                    any(row['record_id'] not in assigned or
                        row.get('content_hash') != expected[row['record_id']] for row in prior)):
                raise ValueError('Existing native journal has wrong IDs/content')
            if completion.exists():
                done = read_json(completion)
                if (done['identity'] != identity or done['journal_sha256'] != sha256(journal) or
                        {row['record_id'] for row in prior} != assigned):
                    raise ValueError('Completed native shard changed')
            seen = {row['record_id'] for row in prior}
            extra = [row for row in records if destinations[row['record_id']] == index
                     and row['record_id'] not in seen]
            existing += sum(destinations[row['record_id']] == index and row['record_id'] in seen
                            for row in records)
            if extra:
                if completion.exists():
                    raise ValueError('Refusing to modify a completed native shard')
                temporary = journal.with_suffix('.seed.tmp')
                temporary.write_text(''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n'
                                             for row in [*prior, *extra]), encoding='utf-8')
                os.replace(temporary, journal)
                added += len(extra)
        reports[pair] = {'added_rows': added, 'already_available_rows': existing,
                         'pilot_rows': len(records), 'source_manifest_sha256': sha256(source / 'manifest.json')}
    write_json(output, {'kind': 'native_lm_pilot_reuse', 'native_texts_sha256': sha256(native_path),
                        'reuse_implementation_sha256': sha256(__file__),
                        'pairs': reports, 'note': 'Only matching IDs/content reused; completed shards unchanged.'})
    return output


def annotate(config_path: Path, resources: Path, index: int) -> Path:
    cfg = config(config_path)
    root, size = Path(cfg['output_root']), int(cfg['shard_size'])
    texts_path = root / 'inputs/texts.parquet'
    texts = checked_texts(texts_path)
    subset = texts.iloc[index * size:(index + 1) * size]
    if index < 0 or subset.empty:
        raise IndexError('Native POS index outside population')
    lock = pos._locked(resources)
    output = root / 'linguistic/native'
    output.mkdir(parents=True, exist_ok=True)
    target = output / f'shard-{index:05d}.parquet'
    marker = target.with_suffix('.json')
    identity = {'texts_sha256': sha256(texts_path),
                'resource_lock_sha256': sha256(resources / 'horus_pt_resources.lock.json'),
                'shard_index': index, 'shard_size': size, 'rows': len(subset)}
    if marker.exists():
        prior = read_json(marker)
        if any(prior.get(k) != v for k, v in identity.items()) or prior['sha256'] != sha256(target):
            raise ValueError('Existing native POS shard changed')
        frame = pd.read_parquet(target)
        if (frame.record_id.tolist() != subset.record_id.tolist() or
                frame.content_hash.tolist() != subset.content_hash.tolist()):
            raise ValueError('Existing native POS row identities changed')
        return marker
    pilot = _pilot_pos(root / 'inputs/pilot_texts.parquet', resources, root / 'linguistic/pilot')
    cache = pilot.set_index('record_id').to_dict('index')
    started, rows, reused, nlp = time.monotonic(), [], 0, None
    for row in subset.itertuples(index=False):
        if row.record_id in cache:
            old = cache[row.record_id]
            if old['content_hash'] != row.content_hash:
                raise ValueError('Native/Pilot POS content differs')
            rows.append({'record_id': row.record_id, **old})
            reused += 1
            continue
        if nlp is None:
            import stanza
            nlp = stanza.Pipeline('pt', dir=str(resources), package=None,
                                  processors=lock['processors'], use_gpu=False,
                                  download_method=None, verbose=False)
        try:
            parsed = nlp(row.content)
            tags = [word.upos for sent in parsed.sentences for word in sent.words]
            if not tags:
                raise ValueError('no_pos_tokens')
            rows.append({'record_id': row.record_id, 'content_hash': row.content_hash,
                         'upos': tags, 'status': 'ok', 'reason': ''})
        except (ValueError, RuntimeError, IndexError) as error:
            rows.append({'record_id': row.record_id, 'content_hash': row.content_hash,
                         'upos': [], 'status': 'invalid',
                         'reason': type(error).__name__ + ':' + str(error)[:250]})
    temporary = target.with_suffix('.parquet.part')
    pd.DataFrame(rows).to_parquet(temporary, index=False, compression='zstd')
    os.replace(temporary, target)
    write_json(marker, {**identity, 'sha256': sha256(target), 'seconds': time.monotonic() - started,
                        'reuse_implementation_sha256': sha256(__file__),
                        'reused_pilot_rows': reused, 'computed_rows': len(rows) - reused})
    return marker


def check(config_path: Path, resources: Path, output: Path) -> Path:
    cfg = config(config_path)
    root = Path(cfg['output_root'])
    path = root / 'inputs/texts.parquet'
    texts = checked_texts(path)
    values = {}
    for pair in ('falcon', 'gptj_neo', 'qwen', 'ghost_weak'):
        directory = root / 'cache/native' / pair
        status = lm.check(Path(cfg['lm_config']), Path(cfg['lm_lock']), path,
                          pair, directory, int(cfg['shard_size']))
        frame = lm.load_scores(directory)
        if (not status['complete'] or frame.record_id.tolist() != texts.record_id.tolist() or
                frame.content_hash.tolist() != texts.content_hash.tolist()):
            raise ValueError('Incomplete or changed native LM population')
        values[pair] = status
        shard_records = [read_json(file) for file in sorted((directory / 'shards').glob('*.json'))]
        values[pair]['preexisting_or_seeded_rows'] = sum(r['rows'] - r['new_rows'] for r in shard_records)
    pos.merge(path, resources, root / 'linguistic/native', int(cfg['shard_size']))
    annotation_records = [read_json(file) for file in sorted((root / 'linguistic/native').glob('shard-*.json'))]
    write_json(output, {'kind': 'native_cache_verification', 'complete': True, 'rows': len(texts),
                        'lm': values, 'upos': read_json(root / 'linguistic/native/manifest.json'),
                        'upos_reused_pilot_rows': sum(r.get('reused_pilot_rows', 0) for r in annotation_records)})
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('seed-lm', 'annotate', 'check'):
        part = sub.add_parser(command)
        part.add_argument('--config', type=Path, required=True)
        if command != 'seed-lm':
            part.add_argument('--resources', type=Path, required=True)
        if command != 'annotate':
            part.add_argument('--output', type=Path, required=True)
        else:
            part.add_argument('--index', type=int, required=True)
    args = parser.parse_args(argv)
    if args.command == 'seed-lm':
        result = seed_lm(args.config, args.output)
    elif args.command == 'annotate':
        result = annotate(args.config, args.resources, args.index)
    else:
        result = check(args.config, args.resources, args.output)
    print(result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
