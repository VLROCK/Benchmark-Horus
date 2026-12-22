"""Cache migration fixtures; no LM, Stanza download or original corpus."""
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from horus_benchmark.evaluation import native_cache as module
from horus_benchmark.evaluation.research_io import checked_texts, read_json, sha256, write_json


def _inputs(tmp_path, monkeypatch):
    root = tmp_path / 'campaign'
    (root / 'inputs').mkdir(parents=True)
    texts = pd.DataFrame({'record_id': ['a', 'b', 'c', 'd'], 'content': ['one', 'two', 'three', 'four']})
    texts.to_parquet(root / 'inputs/texts.parquet', index=False)
    texts.iloc[[0, 2]].to_parquet(root / 'inputs/pilot_texts.parquet', index=False)
    model_cfg = tmp_path / 'models.yaml'
    model_cfg.write_text('fixture: true\n', encoding='utf-8')
    lock = tmp_path / 'lock.json'
    write_json(lock, {'fixture': True})
    cfg = {'output_root': str(root), 'shard_size': 2,
           'lm_config': str(model_cfg), 'lm_lock': str(lock)}
    monkeypatch.setattr(module, 'config', lambda _: cfg)
    return root, cfg


def test_seed_reuses_exact_pilot_rows_and_keeps_new_native_results(tmp_path, monkeypatch):
    root, cfg = _inputs(tmp_path, monkeypatch)
    source_texts = root / 'inputs/pilot_texts.parquet'
    pilot = checked_texts(source_texts)
    monkeypatch.setattr(module.lm, 'check', lambda *_args, **_kwargs: {'complete': True})
    for pair in ('falcon', 'gptj_neo', 'qwen', 'ghost_weak'):
        source = root / 'cache/pilot' / pair
        (source / 'shards').mkdir(parents=True)
        identity = module.lm._identity(Path(cfg['lm_config']), Path(cfg['lm_lock']),
                                        source_texts, pair, 2, None)
        rows = [{'record_id': row.record_id, 'content_hash': row.content_hash,
                 'status': 'ok', 'score': .7, 'token_ids': [0, 1]}
                for row in pilot.itertuples()]
        (source / 'shards/00000.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        scores = source / 'scores.parquet'
        pd.DataFrame(rows).to_parquet(scores, index=False)
        write_json(source / 'manifest.json', {'kind': 'horus_frozen_lm_score_cache',
                   'complete': True, 'identity': identity, 'rows': 2,
                   'scores': {'path': str(scores), 'sha256': sha256(scores)}})
    report = tmp_path / 'reuse.json'
    module.seed_lm(tmp_path / 'config.yaml', report)
    for pair in ('falcon', 'gptj_neo', 'qwen', 'ghost_weak'):
        journals = root / 'cache/native' / pair / 'shards'
        assert module.lm._journal(journals / '00000.jsonl', repair=False)[0]['record_id'] == 'a'
        assert module.lm._journal(journals / '00001.jsonl', repair=False)[0]['record_id'] == 'c'
    module.seed_lm(tmp_path / 'config.yaml', report)
    assert read_json(report)['pairs']['falcon']['added_rows'] == 0
    assert read_json(report)['pairs']['falcon']['already_available_rows'] == 2
    # Wrong content is rejected before seeding; old probabilities cannot move
    # to changed texts merely because their document IDs match.
    changed = pd.read_parquet(root / 'inputs/texts.parquet')
    changed.loc[changed.record_id.eq('a'), 'content'] = 'changed'
    changed.to_parquet(root / 'inputs/texts.parquet', index=False)
    with pytest.raises(ValueError, match='unchanged members'):
        module.seed_lm(tmp_path / 'config.yaml', report)


def test_native_pos_only_computes_missing_texts_and_resumes(tmp_path, monkeypatch):
    import sys
    root, _cfg = _inputs(tmp_path, monkeypatch)
    pilot = checked_texts(root / 'inputs/pilot_texts.parquet')
    pilot['upos'], pilot['status'], pilot['reason'] = [['PILOT'], ['PILOT']], 'ok', ''
    monkeypatch.setattr(module, '_pilot_pos', lambda *_args: pilot)
    monkeypatch.setattr(module.pos, '_locked', lambda _: {'processors': {}})
    resources = tmp_path / 'resources'
    resources.mkdir()
    write_json(resources / 'horus_pt_resources.lock.json', {'fixture': True})
    seen = []
    def pipeline(*_args, **_kwargs):
        def annotate(text):
            seen.append(text)
            return SimpleNamespace(sentences=[SimpleNamespace(words=[SimpleNamespace(upos='NEW')])])
        return annotate
    monkeypatch.setitem(sys.modules, 'stanza', SimpleNamespace(Pipeline=pipeline))
    marker = module.annotate(tmp_path / 'cfg.yaml', resources, 0)
    first = pd.read_parquet(root / 'linguistic/native/shard-00000.parquet')
    assert first.record_id.tolist() == ['a', 'b']
    assert list(first.iloc[0].upos) == ['PILOT']
    assert seen == ['two']
    assert read_json(marker)['reused_pilot_rows'] == 1
    module.annotate(tmp_path / 'cfg.yaml', resources, 0)
    assert seen == ['two']
    first.loc[0, 'content_hash'] = 'wrong'
    first.to_parquet(root / 'linguistic/native/shard-00000.parquet', index=False)
    with pytest.raises(ValueError, match='changed'):
        module.annotate(tmp_path / 'cfg.yaml', resources, 0)

