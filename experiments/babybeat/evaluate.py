"""Evaluate original CTG checkpoints on all BabyBeat TRAIN and TEST samples."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from evaluation.evaluate import evaluate
from evaluation.metrics import MetricsTracker
from models.loading import load_model

DATA_FILES = None
MAIN_MANIFEST = None
RESULTS = None
MODELS = ('ExplainableCTGClassifier',)
SPLITS = {'TRAIN': (9360, [4681, 4679]), 'TEST': (1040, [519, 521])}
DATA_SHA256 = {
    'TRAIN': 'c9985750acd3fd4d9565b6f095c015a456abd0c66e9d1793a95555b82e7b6926',
    'TEST': 'cc00f6e83bb7c722b9506e69167879cf3ae1e60f9efc90818b6d2f29abeacff0'
}
METRICS = ['accuracy', 'precision', 'sensitivity', 'specificity',
           'balanced_accuracy', 'f1', 'gmean', 'auroc', 'auprc']


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_data(split, source_file):
    """Load one published file; restore BPM before the model's fixed normalization."""
    path = Path(source_file)
    signals, labels, header = [], [], []
    with path.open('rb') as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.decode('utf-8').strip()
            if not line or line.startswith(('#', '@')):
                header.append(line)
                continue
            fhr_text, _, label = line.split(':')
            fhr = np.fromstring(fhr_text, sep=',', dtype=np.float64)
            if (fhr.size != 4800 or fhr_text.count(',') != 4799
                    or not np.isfinite(fhr).all() or label not in {'0', '1'}):
                raise ValueError(f'{split}: invalid sample at line {line_number}')
            fhr_bpm = fhr * 11.838785 + 142.63593
            signals.append(((fhr_bpm - 135.0) / 85.0).astype(np.float32))
            labels.append(int(label))
    if not any('normalization process has been performed' in s.lower() for s in header):
        raise ValueError(f'{split}: expected the standardized BabyBeat release')
    labels = np.asarray(labels, dtype=np.int64)
    count, counts = SPLITS[split]
    if len(labels) != count or np.bincount(labels, minlength=2).tolist() != counts:
        raise ValueError(f'{split}: file differs from the audited release')
    digest = sha256(path)
    if digest != DATA_SHA256[split]:
        raise ValueError(f'{split}: data SHA-256 differs from the audited release')
    signals = np.stack(signals)[:, np.newaxis, :]
    return TensorDataset(torch.from_numpy(signals), torch.from_numpy(labels)), {
        'file': str(path), 'sha256': digest, 'samples': count,
        'normal': counts[0], 'abnormal': counts[1]
    }


def score(labels, probabilities):
    predictions = (probabilities > 0.5).astype(np.int64)
    tracker = MetricsTracker()
    tracker.update(0.0, torch.from_numpy(predictions), torch.from_numpy(labels),
                   torch.from_numpy(probabilities))
    values = tracker.compute()
    values.pop('loss')
    values.update(tp=tracker.tp, tn=tracker.tn, fp=tracker.fp, fn=tracker.fn,
                  total=len(labels))
    return values, predictions


def checkpoints_for(model_name, checkpoint_path=None):
    """Use exactly the original, preselected batch/seed checkpoints."""
    manifest = pd.read_csv(MAIN_MANIFEST)
    rows = [dict(model=model_name, batch=int(row.batch), seed=int(row.seed),
                 checkpoint=Path(row.checkpoint).resolve(),
                 checkpoint_sha256=row.checkpoint_sha256,
                 source=Path(row.classification_report).resolve(),
                 source_sha256=row.classification_report_sha256)
            for row in manifest.itertuples()]
    expected = {(batch, seed) for batch in (1, 2, 3) for seed in (42, 43, 44)}
    if len(rows) != 9 or {(row['batch'], row['seed']) for row in rows} != expected:
        raise ValueError(f'{model_name}: expected nine unique original checkpoints')
    if checkpoint_path is not None:
        path = Path(checkpoint_path).resolve()
        rows = [row for row in rows if row['checkpoint'] == path]
        if len(rows) != 1:
            raise ValueError(f'Checkpoint is not in the original manifest: {path}')
    return sorted(rows, key=lambda row: (row['batch'], row['seed']))


def check_source(row):
    path = row['checkpoint']
    if not path.is_file():
        raise FileNotFoundError(path)
    if sha256(row['source']) != row['source_sha256']:
        raise ValueError(f'Original test report differs from manifest: {row["source"]}')
    digest = sha256(path)
    if row['checkpoint_sha256'] and digest != row['checkpoint_sha256']:
        raise ValueError(f'Checkpoint differs from main-experiment manifest: {path}')
    return digest


def existing_report(row):
    path = RESULTS / row['model'] / row['checkpoint'].parent.parent.name / 'metrics.json'
    if not path.exists():
        return False
    report = json.loads(path.read_text())
    if (report['model'] != row['model'] or report['batch'] != row['batch']
            or report['seed'] != row['seed']
            or Path(report['checkpoint']).resolve() != row['checkpoint']
            or report['data_files']['TRAIN']['sha256'] != DATA_SHA256['TRAIN']
            or report['data_files']['TEST']['sha256'] != DATA_SHA256['TEST']
            or report['threshold'] != 0.5 or report['comparison'] != '>'
            or not (path.parent / 'predictions.csv').is_file()):
        raise ValueError(f'Existing result does not match this experiment: {path}')
    return True


def summarize():
    rows = []
    for model_name in MODELS:
        for path in sorted((RESULTS / model_name).glob('*/metrics.json')):
            report = json.loads(path.read_text())
            for split, values in [('ALL', report['metrics']), *report['split_metrics'].items()]:
                rows.append({'model': report['model'], 'batch': report['batch'],
                             'seed': report['seed'], 'split': split,
                             'checkpoint': report['checkpoint'], **values})
    if not rows:
        raise ValueError('No evaluation results found')
    per_seed = pd.DataFrame(rows).sort_values(['split', 'batch', 'model', 'seed'])
    if per_seed.duplicated(['model', 'batch', 'seed', 'split']).any():
        raise ValueError('Duplicate model/batch/seed/split results')
    per_seed.to_csv(RESULTS / 'per_seed.csv', index=False)
    grouped = per_seed.groupby(['split', 'batch', 'model'], sort=True)
    summary = grouped[METRICS].agg(['mean', 'std'])
    summary.columns = ['_'.join(column) for column in summary.columns]
    summary.insert(0, 'n_runs', grouped.size())
    summary.to_csv(RESULTS / 'summary.csv')
    comparison = summary.reset_index()
    comparison = comparison.loc[comparison.split == 'ALL',
                                ['batch', 'model', 'n_runs',
                                 'accuracy_mean', 'accuracy_std',
                                 'sensitivity_mean', 'sensitivity_std',
                                 'specificity_mean', 'specificity_std',
                                 'f1_mean', 'f1_std', 'gmean_mean', 'gmean_std',
                                 'auroc_mean', 'auroc_std', 'auprc_mean', 'auprc_std']]
    comparison['model'] = pd.Categorical(comparison['model'], categories=MODELS, ordered=True)
    comparison = comparison.sort_values(['batch', 'model'])
    comparison['model'] = comparison['model'].astype(str)
    comparison.to_csv(RESULTS / 'comparison_all.csv', index=False)
    text = ('BabyBeat TRAIN+TEST, FHR only, fixed threshold > 0.5\n'
            'Mean and sample standard deviation across seeds; no ensemble.\n\n'
            + summary.to_string(float_format=lambda x: f'{x:.6f}') + '\n')
    (RESULTS / 'summary.txt').write_text(text)
    print(text, flush=True)
    print(f'Results saved to {RESULTS}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train_file', type=Path, required=True, help='Path to the REFM training split file.')
    parser.add_argument('--test_file', type=Path, required=True, help='Path to the REFM test split file.')
    parser.add_argument('--manifest', type=Path, required=True, help='CSV listing the nine selected main-model checkpoints and report hashes.')
    parser.add_argument('--output_dir', type=Path, required=True, help='Directory for numerical evaluation results.')
    parser.add_argument('--model', choices=['all', *MODELS], default='all',
                        help='Model to evaluate; default: all missing original runs')
    parser.add_argument('--checkpoint', default=None,
                        help='One original best_model.pt from the manifest')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--summary_only', action='store_true',
                        help='Rebuild tables from existing results without inference')
    return parser.parse_args()


def main():
    args = parse_args()
    global DATA_FILES, MAIN_MANIFEST, RESULTS
    DATA_FILES = {'TRAIN': args.train_file, 'TEST': args.test_file}
    MAIN_MANIFEST, RESULTS = args.manifest, args.output_dir
    if args.batch_size < 1:
        raise ValueError('batch_size must be positive')
    if args.checkpoint and args.model == 'all':
        raise ValueError('--checkpoint requires --model')
    if args.summary_only:
        summarize()
        return
    names = MODELS if args.model == 'all' else (args.model,)
    rows = [row for name in names for row in checkpoints_for(name, args.checkpoint)]
    pending = []
    for row in rows:
        if existing_report(row):
            print(f'Skipping existing {row["model"]} batch{row["batch"]} seed{row["seed"]}', flush=True)
        else:
            pending.append(row)
    if not pending:
        summarize()
        return
    device = torch.device(args.device)
    datasets, data_files = {}, {}
    for split in SPLITS:
        datasets[split], data_files[split] = load_data(split, DATA_FILES[split])
        print(f'BabyBeat {split}: {len(datasets[split])} samples', flush=True)
    loaders = {split: DataLoader(data, batch_size=args.batch_size, shuffle=False,
                                 num_workers=0) for split, data in datasets.items()}
    print(f'Combined: 10400 samples; device: {device}; pending checkpoints: {len(pending)}', flush=True)
    for row in pending:
        path = row['checkpoint']
        checkpoint_sha256 = check_source(row)
        model, checkpoint = load_model(path, device)
        config = checkpoint['config']
        if (config['model_name'] != row['model']
                or config.get('features', ['raw_fhr']) not in (['raw_fhr'], ['raw_fhr', 'baseline'])
                or int(config['seed']) != row['seed']
                or config['batch_split_name'] != f"CTG-H{row['batch']}"):
            raise ValueError(f'Checkpoint configuration differs from manifest: {path}')
        print(f'Evaluating {row["model"]} batch{row["batch"]} seed{row["seed"]}', flush=True)
        all_labels, all_probabilities, split_metrics, prediction_frames = [], [], {}, []
        for split, loader in loaders.items():
            labels, probabilities = evaluate(model, loader, device)
            if (len(labels) != SPLITS[split][0] or not np.isfinite(probabilities).all()
                    or not np.array_equal(labels, datasets[split].tensors[1].numpy())
                    or (probabilities < 0).any() or (probabilities > 1).any()):
                raise ValueError(f'{split}: invalid inference output')
            split_metrics[split], predictions = score(labels, probabilities)
            all_labels.append(labels)
            all_probabilities.append(probabilities)
            prediction_frames.append(pd.DataFrame({
                'source_split': split, 'split_index': np.arange(1, len(labels) + 1),
                'label': labels, 'probability': probabilities, 'prediction': predictions
            }))
        combined_metrics, _ = score(np.concatenate(all_labels), np.concatenate(all_probabilities))
        report = {
            'model': row['model'], 'batch': row['batch'], 'seed': row['seed'],
            'checkpoint': str(path), 'checkpoint_sha256': checkpoint_sha256,
            'checkpoint_epoch': int(checkpoint['epoch']) + 1,
            'data_files': data_files, 'scope': 'TRAIN+TEST', 'input': 'FHR only',
            'normalization': '(stored_fhr * 11.838785 + 142.63593 - 135) / 85',
            'threshold': 0.5, 'comparison': '>', 'test_threshold_search': False,
            'metrics': combined_metrics, 'split_metrics': split_metrics
        }
        output = RESULTS / row['model'] / path.parent.parent.name
        output.mkdir(parents=True, exist_ok=True)
        pd.concat(prediction_frames, ignore_index=True).to_csv(output / 'predictions.csv', index=False)
        (output / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print('  ALL: ' + ', '.join(f'{name}={combined_metrics[name]:.4f}' for name in METRICS), flush=True)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    summarize()
    print('All requested checkpoints evaluated.', flush=True)


if __name__ == '__main__':
    main()
