"""Evaluate a CTG checkpoint on test data at the original fixed threshold 0.5."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_loading.schema import validate_metadata_columns
from data_loading.paths import cohort_paths, resolve_dataset_paths
from data_loading.dataset import CTGDataset
from evaluation.metrics import binary_ranking_metrics
from models.loading import load_model
from evaluation.metrics import MetricsTracker


def variable_length_collate_fn(batch):
    """Pad normalized signals exactly as in the main trainer."""
    signals, labels = zip(*batch)
    padded = signals[0].new_zeros(len(signals), signals[0].shape[0],
                                  max(signal.shape[1] for signal in signals))
    for index, signal in enumerate(signals):
        padded[index, :, :signal.shape[1]] = signal
    return padded, torch.stack(labels).long()




@torch.no_grad()
def evaluate(model, loader, device):
    """Collect test probabilities once; no fitting or threshold search."""
    labels, probabilities = [], []
    for inputs, target in loader:
        logits = model(inputs.to(device))
        probabilities.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
        labels.extend(target.tolist())
    return np.asarray(labels, dtype=np.int64), np.asarray(probabilities, dtype=np.float64)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, help='Selected best_model.pt')
    parser.add_argument('--batch', type=int, choices=[1, 2, 3], required=True)
    parser.add_argument('--data_root', required=True)
    parser.add_argument('--metadata', help='Metadata workbook override; defaults to processed_metadata.xlsx in the processed directory.')
    parser.add_argument('--processed_dir', help='Processed recording directory override.')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--output_dir', default=None)
    return parser.parse_args()


def format_metrics_text(model_name, checkpoint, batch, features, values):
    """Format the compact, human-readable test summary."""
    names = (
        'accuracy', 'precision', 'recall', 'sensitivity', 'specificity',
        'balanced_accuracy', 'f1', 'gmean', 'auroc', 'auprc',
        'tp', 'tn', 'fp', 'fn', 'total'
    )
    values = dict(values)
    values['total'] = sum(values[name] for name in ('tp', 'tn', 'fp', 'fn'))
    checkpoint = Path(checkpoint)
    try:
        checkpoint = checkpoint.resolve().relative_to(Path(__file__).resolve().parents[1])
    except ValueError:
        pass
    lines = [
        f'# {model_name} Test Performance', '',
        f'Checkpoint: {checkpoint}', f'Batch: {batch}', f'Features: {features}',
        '=' * 34, ''
    ]
    lines.extend(f'{name}: {values[name]}' for name in names)
    return '\n'.join(lines) + '\n'


def main():
    args = parse_args()
    path = Path(args.checkpoint).resolve()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, checkpoint = load_model(path, device)
    config = checkpoint['config']
    _, processed_dir = cohort_paths(args.batch)
    metadata_path, processed_path = resolve_dataset_paths(
        args.data_root, processed_dir, args.metadata, args.processed_dir)
    frame = pd.read_excel(metadata_path, dtype={'record_id': str})
    validate_metadata_columns(frame, {'record_id', 'set', 'label'})
    frame = frame.loc[frame['set'] == 'test'].copy()
    if frame.empty:
        raise ValueError('Test split is empty')
    # Auxiliary targets are not required for classification inference.
    dataset = CTGDataset(frame, str(processed_path), feature_channels=['raw_fhr'])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=variable_length_collate_fn)
    labels, probabilities = evaluate(model, loader, device)
    tracker = MetricsTracker()
    predictions_fixed = (probabilities > 0.5).astype(np.int64)
    tracker.update(0.0, torch.from_numpy(predictions_fixed), torch.from_numpy(labels),
                   torch.from_numpy(probabilities))
    values = tracker.compute()
    values.pop('loss', None)
    values.update(threshold=0.5, tp=tracker.tp, tn=tracker.tn, fp=tracker.fp, fn=tracker.fn)
    metrics = pd.DataFrame([{'Setting': 'fixed_0_5', **{'Test_' + k: v for k, v in values.items()}}])
    ranking = binary_ranking_metrics(labels, probabilities)
    metrics['Test_AUPRC'] = ranking['auprc']
    metrics['Test_AUROC'] = ranking['auroc']
    metrics['Model'] = config['model_name']
    metrics['Batch'] = args.batch
    metrics['Seed'] = config.get('seed')
    metrics['Checkpoint_Epoch'] = int(checkpoint['epoch']) + 1
    metrics['Selection_Metric'] = config.get('selection_metric', 'unspecified')
    metrics['Training_Protocol'] = config.get('training_protocol', 'unspecified')
    metrics['Training_Evaluation_Protocol'] = config.get('evaluation_protocol', 'unspecified')
    metrics['Evaluation_Protocol'] = 'fixed_0_5'
    metrics['Checkpoint'] = str(path)
    output_dir = Path(args.output_dir) if args.output_dir else path.parent.parent / 'test'
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ('txt', 'json'):
        existing = output_dir / f'test_metrics_batch{args.batch}.{suffix}'
        if existing.exists():
            raise FileExistsError(f'Test results already exist: {existing}. Choose a new --output_dir to preserve them.')
    prediction_path = output_dir / f'predictions_batch{args.batch}.csv'
    if prediction_path.exists():
        raise FileExistsError(f'Predictions already exist: {prediction_path}')
    pd.DataFrame({'record_id': frame['record_id'].astype(str).to_numpy(),
                  'y_true': labels, 'y_prob': probabilities,
                  'y_pred': predictions_fixed}).to_csv(prediction_path, index=False)
    # Serialize missing metadata as JSON null.
    report = {'checkpoint': str(path), 'threshold': 0.5, 'saved_threshold_ignored': 'decision_threshold' in checkpoint,
              'comparison': '>', 'test_threshold_search': False,
              'results': json.loads(metrics.to_json(orient='records', double_precision=15))}
    (output_dir / f'test_metrics_batch{args.batch}.json').write_text(json.dumps(report, indent=2) + '\n')
    text = format_metrics_text(
        config['model_name'], path, args.batch,
        config.get('features', ['raw_fhr', 'baseline']), values
    )
    (output_dir / f'test_metrics_batch{args.batch}.txt').write_text(text)
    print(text)
    print(f'Results saved to {output_dir}')


if __name__ == '__main__':
    main()
