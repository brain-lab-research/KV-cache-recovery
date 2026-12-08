"""Read and validate the LongBench assets available in the local project."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

CELLS = ('llama_kivi', 'llama_qjl', 'qwen_kivi', 'qwen_qjl')
ARCHIVE_RELATIVE = Path('artifacts/results/05_longbench_archived')


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_asset_manifest(repo):
    repo = Path(repo)
    archive = repo / ARCHIVE_RELATIVE
    source_path = archive / 'SOURCE.json'
    source = json.loads(source_path.read_text())
    snapshot = json.loads((repo / 'recovery_manifest.json').read_text())
    snapshot_hashes = {record['path']: record['sha256'] for record in snapshot['copied_files']}
    return archive, source, snapshot_hashes


def asset_path(repo, cell, name):
    if cell not in CELLS or Path(name).name != name:
        raise ValueError((cell, name))
    archive, source, snapshot_hashes = load_asset_manifest(repo)
    path = archive / cell / name
    if not path.is_file():
        raise FileNotFoundError(path)
    key = str(path.relative_to(Path(repo)))
    expected = snapshot_hashes.get(key)
    if expected is None:
        relative = str(path.relative_to(archive))
        expected = next((r['sha256'] for r in source['files'] if r['path'] == relative), None)
    if expected is None:
        raise ValueError(f'File is absent from the local snapshot manifest: {path}')
    return path


def asset_inventory(repo):
    archive, source, snapshot_hashes = load_asset_manifest(repo)
    records = []
    for record in source['files']:
        path = archive / record['path']
        exists = path.is_file()
        actual = sha256_file(path) if exists else None
        snapshot_expected = snapshot_hashes.get(str(path.relative_to(Path(repo))))
        records.append({
            'file': record['path'],
            'available': exists,
            'matches_saved_snapshot': actual == snapshot_expected if exists and snapshot_expected else None,
            'matches_historical_source_manifest': actual == record['sha256'] if exists else None,
        })
    return pd.DataFrame(records)


def expected_coverage(identity):
    config = identity['config']
    rows = []
    limit = config.get('max_examples_per_task')
    for checkpoint in config['checkpoints']:
        for task in config['tasks']:
            size = int(identity['datasets'][task]['rows'])
            if limit is not None:
                size = min(size, int(limit))
            rows.append({'checkpoint': checkpoint, 'task': task, 'expected': size})
    return pd.DataFrame(rows)


def validate_example_population(frame, identity, cell):
    keys = ['checkpoint', 'task', 'index']
    if frame.duplicated(keys).any():
        raise ValueError(f'{cell}: duplicate example identities')
    expected = expected_coverage(identity)
    actual = frame.groupby(['checkpoint', 'task']).size().rename('actual').reset_index()
    coverage = expected.merge(actual, on=['checkpoint', 'task'], how='outer', validate='one_to_one')
    if coverage.isna().any().any() or not coverage.expected.eq(coverage.actual).all():
        raise ValueError(f'{cell}: task/checkpoint coverage differs from run_identity.json')
    if len(frame) != 9500 or frame.task.nunique() != 21:
        raise ValueError(f'{cell}: expected 9,500 example scores across 21 tasks')
    expected_index = expected.set_index(['checkpoint', 'task'])['expected']
    for key, group in frame.groupby(['checkpoint', 'task']):
        size = int(expected_index.loc[key])
        if set(group['index']) != set(range(size)):
            raise ValueError(f'{cell}: non-contiguous example indices for {key}')
        if 'example_id' in frame and group.example_id.nunique() != size:
            raise ValueError(f'{cell}: repeated example_id values for {key}')
    if not np.isfinite(frame.official_score.to_numpy(dtype=float)).all():
        raise ValueError(f'{cell}: nonfinite example scores')
    paired = frame.pivot(index=['task', 'index'], columns='checkpoint', values='official_score')
    if set(paired.columns) != {'W0', 'Wfinal'} or paired.isna().any().any() or len(paired) != 4750:
        raise ValueError(f'{cell}: incomplete W0/Wfinal pairing')
    coverage['missing'] = coverage['expected'] - coverage['actual']
    return coverage


def load_available_scores(repo, cell):
    identity = json.loads(asset_path(repo, cell, 'run_identity.json').read_text())
    return identity


def historical_validation(repo, cell):
    archive = Path(repo) / ARCHIVE_RELATIVE
    path = archive / cell / 'validation.json'
    if not path.is_file():
        return None
    path = asset_path(repo, cell, 'validation.json')
    validation = json.loads(path.read_text())
    if validation.get('status') != 'PASS':
        raise ValueError(f'{cell}: archived validation report is not PASS')
    return validation
