"""Load the published BabyBeat split and prepare the existing CTG training targets."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

from preprocessing.signal.signal_quality import assess_signal_quality
from preprocessing.signal.artifact_correction import correct_artifacts
from preprocessing.signal.fhr_baseline_optimized import analyse_baseline_optimized

HERE = Path(__file__).resolve().parent
EXPECTED = {'TRAIN': (9360, [4681, 4679]), 'TEST': (1040, [519, 521])}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def baseline_target(fhr):
    """Same algorithmic reference as the CTG preprocessing pipeline; not a clinical label."""
    mask, _ = assess_signal_quality(fhr, sample_rate=4.0)
    clean, _ = correct_artifacts(fhr, mask)
    baseline = analyse_baseline_optimized(clean, mask=mask)
    if baseline.shape != (4800,) or not np.isfinite(baseline).all():
        raise ValueError('Invalid algorithm-derived baseline')
    return ((baseline - 135.0) / 85.0).astype(np.float32)


def load_dataset(split, source_file, cache_dir):
    """TRAIN includes auxiliary baseline targets; TEST contains only FHR."""
    path, cache_dir = Path(source_file), Path(cache_dir)
    provenance = {'file': str(path), 'sha256': sha256_file(path), 'split': split,
                  'normalization': '(stored_fhr * 11.838785 + 142.63593 - 135) / 85',
                  'baseline_target': 'existing quality/correction/baseline pipeline' if split == 'TRAIN' else None,
                  'preprocessing_version': 1}
    # Invalidate cached targets when their implementation changes.
    if split == 'TRAIN':
        code_root = HERE.parents[1] / 'preprocessing' / 'signal'
        provenance['preprocessing_sha256'] = {
            p.name: sha256_file(p) for p in sorted(code_root.glob('*.py'))}
    cache = cache_dir / f'{split}.npz'
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if json.loads(str(data['provenance'].item())) == provenance:
                signals = data['signals'].copy()
                labels = data['labels'].copy()
                print(f'Loaded cached {split}: {len(labels)} samples', flush=True)
                return TensorDataset(torch.from_numpy(signals), torch.from_numpy(labels)), provenance
    fhr_rows, labels, header = [], [], []
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith(('#', '@')):
                header.append(line)
                continue
            fhr_text, _, label = line.split(':')
            stored = np.fromstring(fhr_text, sep=',', dtype=np.float64)
            if (stored.size != 4800 or fhr_text.count(',') != 4799
                    or not np.isfinite(stored).all() or label not in {'0', '1'}):
                raise ValueError(f'{split}: invalid sample on line {line_number}')
            fhr_rows.append(stored * 11.838785 + 142.63593)
            labels.append(int(label))
    labels = np.asarray(labels, dtype=np.int64)
    count, counts = EXPECTED[split]
    if len(labels) != count or np.bincount(labels, minlength=2).tolist() != counts:
        raise ValueError(f'{split}: unexpected sample count or labels')
    if not any('normalization process has been performed' in s.lower() for s in header):
        raise ValueError('Expected the standardized BabyBeat release')
    fhr = np.stack(fhr_rows)
    normalized = ((fhr - 135.0) / 85.0).astype(np.float32)
    if split == 'TRAIN':
        print('Preparing algorithmic baseline targets for TRAIN only...', flush=True)
        baselines = []
        with ProcessPoolExecutor(max_workers=4, mp_context=get_context('spawn')) as pool:
            for i, baseline in enumerate(pool.map(baseline_target, fhr, chunksize=32), 1):
                baselines.append(baseline)
                if i % 500 == 0 or i == len(fhr):
                    print(f'Baseline targets: {i}/{len(fhr)}', flush=True)
        signals = np.stack([normalized, np.stack(baselines)], axis=1)
    else:
        signals = normalized[:, np.newaxis, :]
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = cache_dir / f'{split}.tmp.npz'
    np.savez(temporary, signals=signals, labels=labels,
             provenance=json.dumps(provenance, sort_keys=True))
    temporary.replace(cache)
    return TensorDataset(torch.from_numpy(signals), torch.from_numpy(labels)), provenance
