"""Summarize complete LOHO seeds without pooling predictions or changing results."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from experiments.loho.data import sha256_file, write_json
from evaluation.metrics import MetricsTracker

METRICS = ['gmean', 'balanced_accuracy', 'auprc', 'auroc', 'sensitivity', 'specificity', 'f1', 'precision', 'accuracy']
NAMES = ['G-Mean', 'BACC', 'AUPRC', 'AUROC', 'Sensitivity', 'Specificity', 'F1', 'Precision', 'Accuracy']


def summarize_rows(frame):
    if frame.duplicated(['external_hospital', 'seed']).any():
        raise ValueError('Duplicate hospital/seed results; never choose a run by external score')
    rows = []
    for hospital, group in frame.groupby('external_hospital', sort=True):
        if set(group['seed']) != {42, 43, 44} or len(group) != 3:
            raise ValueError(f'{hospital}: all three seeds 42,43,44 are required for sample SD')
        if group['n_test'].nunique() != 1 or group['threshold'].ne(0.5).any():
            raise ValueError('Inconsistent test sizes or thresholds')
        for metric, name in zip(METRICS, NAMES):
            values = group[metric].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f'Non-finite metric: {hospital}/{metric}')
            mean, sd = float(values.mean()), float(values.std(ddof=1))
            rows.append({'external_hospital': hospital, 'metric': name, 'n_seeds': 3,
                         'mean': mean, 'sample_sd': sd, 'mean_sd': f'{mean:.4f} ± {sd:.4f}'})
    return pd.DataFrame(rows)



def verify_predictions(report, predictions):
    """Recompute the nine saved metrics from the exact exported Test records."""
    if len(predictions) != report['n_test'] or predictions['record_id'].duplicated().any():
        raise ValueError('Test prediction count or IDs are invalid')
    if predictions['hospital'].ne(report['external_hospital']).any() or predictions['seed'].ne(report['seed']).any():
        raise ValueError('Prediction hospital/seed does not match report')
    if not predictions['y_true'].isin([0, 1]).all() or not predictions['y_prob'].between(0, 1).all():
        raise ValueError('Invalid labels or probabilities')
    labels = torch.as_tensor(predictions['y_true'].to_numpy(), dtype=torch.long)
    probabilities = torch.as_tensor(predictions['y_prob'].to_numpy(), dtype=torch.float64)
    predicted = (probabilities > 0.5).long()
    if not np.array_equal(predicted.numpy(), predictions['y_pred'].to_numpy()):
        raise ValueError('Predictions do not use the fixed p > 0.5 rule')
    tracker = MetricsTracker()
    tracker.update(0., predicted, labels, probabilities)
    values = tracker.compute()
    for metric in METRICS:
        if not np.isclose(values[metric], report[metric], rtol=0., atol=1e-10):
            raise ValueError(f'Exported predictions disagree with saved {metric}')
    for key in ('tn', 'tp', 'fn', 'fp'):
        if getattr(tracker, key) != report[key]:
            raise ValueError('Exported predictions disagree with saved confusion matrix')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    base = args.run_dir.resolve()
    if not base.is_relative_to(Path(__file__).resolve().parent):
        raise ValueError('Summary output must stay under LOHO')
    paths = sorted(base.glob('external_H*/sources_H*_H*/seed*/metrics.json'))
    if not paths:
        raise ValueError('No completed external metrics found')
    rows, manifests, test_ids, protocol_signatures = [], [], {}, {}
    for path in paths:
        report = json.loads(path.read_text())
        if report['status'] != 'COMPLETED':
            raise ValueError('Smoke outputs cannot enter a paper summary')
        hospital = report['external_hospital']
        if sorted(report['sources']) != sorted({'H1', 'H2', 'H3'} - {hospital}):
            raise ValueError('Invalid source/target assignment')
        predictions = pd.read_csv(path.with_name('predictions.csv'), dtype={'record_id': str}, float_precision='round_trip')
        verify_predictions(report, predictions)
        signature = list(zip(predictions['record_id'], predictions['y_true']))
        if hospital in test_ids and signature != test_ids[hospital]:
            raise ValueError('Different external test records/order across seeds')
        test_ids[hospital] = signature
        protocol = json.loads(path.with_name('protocol.json').read_text())
        for key in ('seed', 'checkpoint_dir', 'pretrain_output_dir', 'pretrain_best_epoch', 'device',
                    'seeds', 'num_workers', 'cuda_device', 'source_code_sha256'):
            protocol.pop(key, None)
        signature_protocol = json.dumps(protocol, sort_keys=True)
        if hospital in protocol_signatures and signature_protocol != protocol_signatures[hospital]:
            raise ValueError('Training protocol differs between seeds')
        protocol_signatures[hospital] = signature_protocol
        if report['checkpoint_sha256'] != sha256_file(path.parent / 'checkpoints/best_model.pt'):
            raise ValueError('Selected checkpoint changed')
        rows.append({**report, 'sources': '+'.join(report['sources'])})
        manifests.append({'path': str(path), 'sha256': sha256_file(path),
                          'predictions_sha256': sha256_file(path.with_name('predictions.csv')),
                          'protocol_sha256': sha256_file(path.with_name('protocol.json'))})
    frame = pd.DataFrame(rows)
    summary = summarize_rows(frame)
    output = base / 'summary'
    output.mkdir(exist_ok=False)
    frame.to_csv(output / 'metrics_per_seed.csv', index=False)
    summary.to_csv(output / 'metrics_summary.csv', index=False)
    summary.pivot(index='external_hospital', columns='metric', values='mean_sd').reindex(columns=NAMES).to_csv(output / 'results_table.csv')
    write_json(output / 'provenance.json', {'loho_reports': manifests, 'sd_ddof': 1,
               'aggregation': 'equal-weight per-seed metrics, no pooled predictions or ensemble',
               'completed_hospitals': sorted(frame['external_hospital'].unique()),
               'patient_independence_basis': [r['patient_basis'] for r in rows]})
    protocols = [json.loads(path.with_name('protocol.json').read_text()) for path in paths]
    parameter_keys = ('batch_size', 'epochs', 'pretrain_epochs', 'patience', 'pretrain_patience',
                      'learning_rate', 'pretrain_lr', 'weight_decay', 'warmup_epochs',
                      'baseline_loss_weight', 'baseline_smoothness_weight', 'evidence_smoothness_weight',
                      'base_channels', 'final_channels', 'use_amp')
    method_lines = [
        '# Executed LOHO protocol', '',
        'Completed external hospitals: ' + ', '.join(sorted(frame['external_hospital'].unique())) + '.',
        'Seeds: 42, 43, 44. Original fixed Train/Val/Test assignments were retained.',
        'One randomly initialized shared model per source pair and seed. Source-only baseline pretraining '
        'preceded joint training. Pretraining selection used sample-weighted source validation SmoothL1; '
        'joint selection and early stopping used the arithmetic mean of the two source validation G-Means.',
        'Input: raw FHR, 4800 points at 4 Hz, fixed (r-135)/85 normalization. '
        'Labels: Normal=0; Suspicious/Abnormal=1. Test used only raw FHR in frozen eval mode.',
        'Sampling: inverse class frequency from merged source Train only, with replacement. '
        'Validation and external Test were not resampled. Threshold: p > 0.5.',
        'Metrics: G-Mean, BACC, AUPRC (average precision), AUROC, sensitivity, specificity, F1, '
        'precision and accuracy. Summary: mean and sample SD (ddof=1) across independent seeds; no ensemble.',
        '', 'Actual parameter values by external hospital (shared across seeds):', ''
    ]
    for hospital in sorted(frame['external_hospital'].unique()):
        protocol = next(p for p in protocols if p['external_hospital'] == hospital)
        method_lines.append(hospital + ': ' + json.dumps({k: protocol[k] for k in parameter_keys}, sort_keys=True))
        method_lines.append('Patient independence basis: ' + json.dumps(protocol['patient_basis'], ensure_ascii=False))
        method_lines.append('')
    method_lines.append('The protocol requires nonduplicate records from distinct patients. '
                        'Original fixed splits were retained; patient identity information was not required.')
    (output / 'methods.md').write_text('\n'.join(method_lines) + '\n')
    (output / 'results_notes.md').write_text(
        'Results are mean ± sample SD across seeds 42, 43, 44. SD reflects training randomness, '
        'not patient-level confidence intervals. '
        'AUPRC is non-interpolated average precision. No threshold optimization, probability ensemble, '
        'or cross-seed prediction pooling was performed. The distinct-patient premise is recorded in provenance.json as an input data requirement.\n')
    print(f'Summary saved to {output}')


if __name__ == '__main__':
    main()
