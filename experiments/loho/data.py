"""Fixed-split loading and read-only LOHO integrity checks.

Target Train/Val signals and target baseline targets are never read. Metadata
identifiers may be checked across all splits solely for isolation auditing.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from data_loading.schema import validate_metadata_columns
from data_loading.dataset import CTGDataset


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def load_metadata(config):
    frames, provenance = {}, {}
    root = Path(config['data_root'])
    for hospital, paths in config['hospitals'].items():
        path = root / paths['metadata']
        frame = pd.read_excel(path, dtype={'record_id': str})
        validate_metadata_columns(frame, {'record_id', 'set', 'label'})
        if frame['record_id'].isna().any() or frame['record_id'].str.strip().eq('').any():
            raise ValueError(f'{hospital}: missing record ID')
        if frame['record_id'].duplicated().any():
            raise ValueError(f'{hospital}: duplicated record ID across fixed splits')
        if not frame['record_id'].map(lambda x: Path(x).name == x and x not in {'.', '..'} and '\\' not in x).all():
            raise ValueError(f'{hospital}: unsafe record ID')
        if not frame['set'].isin(['train', 'val', 'test']).all():
            raise ValueError(f'{hospital}: invalid split name')
        if not frame['label'].isin([0, 1]).all():
            raise ValueError(f'{hospital}: labels must already be binary, Normal=0, Suspicious/Abnormal=1')
        frame = frame.copy()
        frame['label'] = frame['label'].astype(np.int64)
        frame['hospital'] = hospital
        for split in ('train', 'val', 'test'):
            if set(frame.loc[frame['set'] == split, 'label']) != {0, 1}:
                raise ValueError(f'{hospital}/{split}: both classes are required')
        frames[hospital] = frame
        provenance[hospital] = {'path': str(path.resolve()), 'sha256': sha256_file(path),
                               'label_column': 'label', 'split_sizes': frame['set'].value_counts().to_dict()}
    return frames, provenance


def select_fold(frames, target, smoke=False):
    sources = sorted(set(frames) - {target})
    active = {}
    for hospital in sources + [target]:
        for split in (('test',) if hospital == target else ('train', 'val')):
            frame = frames[hospital].loc[frames[hospital]['set'] == split].copy()
            if smoke:
                # Plumbing check only; never use these results as external evidence.
                frame = frame.groupby('label', sort=True).head(2).copy()
            active[(hospital, split)] = frame.reset_index(drop=True)
    return sources, active


def audit_fold(config, active, output_dir):
    """Check every active signal before training; no baseline access for Test.

    Distinct patients and nonduplicate records must be established by the data provider.
    Signal hashes track input versions, not patient identity.
    """
    root = Path(config['data_root'])
    rows = []
    for (hospital, split), frame in active.items():
        data_dir = root / config['hospitals'][hospital]['processed_dir']
        print(f'Auditing {hospital}/{split}: {len(frame)} records', flush=True)
        for _, row in frame.iterrows():
            path = data_dir / (row['record_id'] + '.npz')
            with np.load(path, allow_pickle=False) as data:
                raw = np.asarray(data['raw_fhr'])
                if raw.shape not in {(4800,), (4800, 1)} or not np.isfinite(raw).all():
                    raise ValueError(f'{hospital}/{split}: invalid raw_fhr shape or values: {path.name}')
                label = np.asarray(data['label'])
                if label.size != 1 or label.item() != row['label']:
                    raise ValueError(f'{hospital}/{split}: NPZ/metadata label mismatch: {path.name}')
                if split != 'test':
                    baseline = np.asarray(data['baseline'])
                    if baseline.shape != raw.shape or not np.isfinite(baseline).all():
                        raise ValueError(f'{hospital}/{split}: invalid baseline target: {path.name}')
                for key in ('sampling_rate', 'sampling_rate_hz', 'fs'):
                    if key in data and float(np.asarray(data[key]).item()) != 4.0:
                        raise ValueError(f'{hospital}/{split}: sampling rate is not 4 Hz')
                digest = hashlib.sha256(np.ascontiguousarray(raw.reshape(-1), dtype='<f8').tobytes()).hexdigest()
            rows.append({'hospital': hospital, 'split': split, 'record_id': row['record_id'],
                         'label': int(row['label']), 'path': str(path.resolve()),
                         'raw_sha256': digest, 'npz_sha256': sha256_file(path)})
    manifest = pd.DataFrame(rows)
    manifest.to_csv(Path(output_dir) / 'data_manifest.csv', index=False)
    report = {'status': 'PASSED_ACTIVE_RECORD_CHECKS', 'n_records': len(rows),
              'roles': [{'hospital': h, 'split': s, 'n': len(f)} for (h, s), f in active.items()],
              'sequence_length': 4800, 'normalization': '(r-135)/85',
              'sampling_rate': '4 Hz from preprocessing; checked when NPZ rate field exists',
              'target_baseline_loaded': False,
              'patient_basis': 'Independent, nonduplicate patient records are required; this audit does not establish patient identity.',
              'signal_hash_purpose': 'Input provenance and change detection; no patient identity matching.'}
    write_json(Path(output_dir) / 'audit.json', report)
    return manifest


def verify_manifest(manifest):
    """Fail if an audited data file changed before external evaluation."""
    for row in manifest.itertuples(index=False):
        if sha256_file(row.path) != row.npz_sha256:
            raise ValueError(f'Audited input changed: {row.hospital}/{row.record_id}')


def seed_worker(worker_id):
    import random
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loaders(config, sources, active, seed):
    root = Path(config['data_root'])
    datasets = {}
    for (hospital, split), frame in active.items():
        if split == 'test':
            continue
        datasets[(hospital, split)] = CTGDataset(
            frame, str(root / config['hospitals'][hospital]['processed_dir']),
            feature_channels=['raw_fhr', 'baseline'])
    train_dataset = ConcatDataset([datasets[(h, 'train')] for h in sources])
    labels = np.concatenate([active[(h, 'train')]['label'].to_numpy() for h in sources])
    counts = np.bincount(labels, minlength=2)
    if (counts == 0).any():
        raise ValueError('Merged source Train must contain both classes')
    sampler = WeightedRandomSampler(1.0 / counts[labels], len(labels), replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    common = dict(batch_size=config['batch_size'], num_workers=config['num_workers'],
                  worker_init_fn=seed_worker)
    train_loader = DataLoader(train_dataset, sampler=sampler,
                              generator=torch.Generator().manual_seed(seed + 1), **common)
    val_loaders = {h: DataLoader(datasets[(h, 'val')], shuffle=False,
                                generator=torch.Generator().manual_seed(seed + 1), **common) for h in sources}
    pretrain_val = DataLoader(ConcatDataset([datasets[(h, 'val')] for h in sources]), shuffle=False,
                             generator=torch.Generator().manual_seed(seed + 1), **common)
    return train_loader, val_loaders, pretrain_val, counts
