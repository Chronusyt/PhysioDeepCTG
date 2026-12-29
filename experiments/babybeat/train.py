"""Baseline pretraining and joint training on BabyBeat using the original CTG trainer."""

import os
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler, random_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from experiments.babybeat.data import load_dataset
from models.ExplainableCTGClassifier import ExplainableCTGClassifier
from training.train import train, pretrain_baseline, seed_worker, variable_length_collate_fn
from evaluation.evaluate import evaluate, format_metrics_text
from utils.logger import setup_logging
from evaluation.metrics import MetricsTracker
from models.loading import load_model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train_file', type=Path, required=True, help='Path to the REFM training split file.')
    parser.add_argument('--test_file', type=Path, required=True, help='Path to the REFM test split file.')
    parser.add_argument('--cache_dir', type=Path, required=True, help='Directory for generated preprocessing caches.')
    parser.add_argument('--output_dir', type=Path, required=True, help='Root directory for training outputs.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--patience', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--pretrain_epochs', type=int, default=1000)
    parser.add_argument('--pretrain_patience', type=int, default=50)
    parser.add_argument('--pretrain_lr', type=float, default=1e-4)
    parser.add_argument('--pretrain', action='store_true', default=True,
                        help='Baseline pretraining is enabled by default for this experiment')
    return parser.parse_args()


def main():
    args = parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.pretrain_epochs, args.pretrain_patience) < 1:
        raise ValueError('Epoch counts, patience and batch_size must be positive')
    if args.pretrain_lr <= 0 or args.num_workers < 0:
        raise ValueError('pretrain_lr must be positive and num_workers nonnegative')
    device = torch.device(args.device)
    # Prepare CPU targets before initializing CUDA. TEST is not read until training ends.
    dataset, provenance = load_dataset('TRAIN', args.train_file, args.cache_dir)
    training, validation = random_split(dataset, [8424, 936],
                                        generator=torch.Generator().manual_seed(2024))
    labels = dataset.tensors[1].numpy()
    train_labels = labels[training.indices]
    class_counts = np.bincount(train_labels, minlength=2)
    if (class_counts == 0).any() or set(labels[validation.indices]) != {0, 1}:
        raise ValueError('Both training and validation require both classes')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = args.output_dir / 'ExplainableCTGClassifier' / f'{timestamp}_BabyBeat_seed{args.seed}_pretrain'
    output.mkdir(parents=True, exist_ok=False)
    logger = setup_logging(str(output), 'train')
    config = {
        'model_name': 'ExplainableCTGClassifier', 'batch_split_name': 'BabyBeat',
        'training_protocol': 'baseline_pretraining_then_joint',
        'skip_pretraining': False, 'seed': args.seed, 'split_seed': 2024,
        'features': ['raw_fhr', 'baseline'], 'input_channels': 1,
        'base_channels': 32, 'final_channels': 128, 'dropout': 0.1,
        'evidence_hidden': 64, 'evidence_temperature': 1.0,
        'baseline_window': 31, 'deviation_window': 31, 'deviation_channels': 32,
        'detach_baseline': True, 'baseline_source': 'predicted',
        'deviation_space': 'feature_and_directional_signal',
        'feature_deviation_channels': 128, 'feature_reference_detached': True,
        'invalid_mask_source': 'nonpositive_raw_fhr_only',
        'baseline_target': 'algorithm-derived; not an expert annotation',
        'epochs': args.epochs, 'patience': args.patience, 'batch_size': args.batch_size,
        'learning_rate': 1e-4, 'weight_decay': 0.01, 'warmup_epochs': 5,
        'baseline_loss_weight': 1.0, 'baseline_smoothness_weight': 0.05,
        'evidence_smoothness_weight': 0.05, 'use_amp': False,
        'selection_metric': 'gmean', 'evaluation_protocol': 'fixed_0_5_gmean',
        'scheduler_protocol': 'original_warmup_cosine', 'num_workers': args.num_workers,
        'pretrain_epochs': args.pretrain_epochs, 'pretrain_patience': args.pretrain_patience,
        'pretrain_lr': args.pretrain_lr,
        'pretrain_output_dir': str(output / 'pretraining'),
        'checkpoint_dir': str(output / 'checkpoints'),
        'train_count': len(training), 'val_count': len(validation),
        'data': provenance, 'torch_version': str(torch.__version__)
    }
    split_names = np.full(len(dataset), 'train', dtype='<U5')
    split_names[validation.indices] = 'val'
    pd.DataFrame({'sample_index': np.arange(1, len(dataset) + 1), 'label': labels,
                  'set': split_names}).to_csv(output / 'train_val_split.csv', index=False)
    logger.info('Original TRAIN only: train=%d, val=%d; original TEST reserved for final evaluation',
                len(training), len(validation))
    sampler = WeightedRandomSampler(1.0 / class_counts[train_labels], len(training),
                                    replacement=True, generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(training, batch_size=args.batch_size, sampler=sampler,
                              num_workers=args.num_workers, collate_fn=variable_length_collate_fn,
                              worker_init_fn=seed_worker,
                              generator=torch.Generator().manual_seed(args.seed + 1))
    val_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=variable_length_collate_fn,
                            worker_init_fn=seed_worker,
                            generator=torch.Generator().manual_seed(args.seed + 1))
    model = ExplainableCTGClassifier().to(device)
    logger.info(f'Using split: {config["batch_split_name"]}')
    logger.info(f'Model: {config["model_name"]}')
    logger.info("Using fixed features: ['raw_fhr', 'baseline']")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'Model parameters: {total_params:,} total, {trainable_params:,} trainable')
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    config['stage'] = 'baseline_pretraining'
    config['pretrain_best_epoch'] = pretrain_baseline(
        model, train_loader, val_loader, config, device, logger
    )
    random.seed(args.seed + 2)
    np.random.seed(args.seed + 2)
    torch.manual_seed(args.seed + 2)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed + 2)
    sampler.generator.manual_seed(args.seed)
    train_loader.generator.manual_seed(args.seed + 1)
    val_loader.generator.manual_seed(args.seed + 1)
    config['stage'] = 'joint_finetuning'
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    logger.info('Joint training with a fresh optimizer, scheduler and scaler')
    history = train(model, train_loader, val_loader, config, device, logger)
    np.savez(output / 'history.npz', **history)
    pd.DataFrame(history).to_csv(output / 'history.csv', index=False)
    best_epoch = int(np.argmax(history['val_gmean']))
    summary = {
        'Model': config['model_name'], 'Batch': 'BabyBeat', 'Split': 'BabyBeat',
        'Features': 'raw_fhr+baseline', 'Best_Epoch': best_epoch + 1,
        'Selection_Metric': 'gmean', 'Selection_Score': history['val_gmean'][best_epoch],
        'Threshold': 0.5, 'Seed': args.seed,
        'Baseline_Smooth_Weight': config['baseline_smoothness_weight'],
        'Evidence_Smooth_Weight': config['evidence_smoothness_weight']
    }
    for column, key in {
        'Val_GMean': 'val_gmean', 'Val_Balanced_Accuracy': 'val_bal_acc',
        'Val_AUPRC': 'val_auprc', 'Val_AUROC': 'val_auroc', 'Val_F1': 'val_f1',
        'Val_Sens': 'val_sens', 'Val_Spec': 'val_spec', 'Val_Acc': 'val_acc'
    }.items():
        summary[column] = history[key][best_epoch]
    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(output / 'summary.csv', index=False)
    summary_text = ('ExplainableCTGClassifier Joint Fine-tuning Summary\n'
                    + '=' * 60 + '\n' + summary_df.to_string(index=False) + '\n')
    (output / 'summary.txt').write_text(summary_text)
    logger.info(summary_text)
    # Select only on validation G-Mean. The original TEST is evaluated once afterward.
    del model
    checkpoint_path = output / 'checkpoints' / 'best_model.pt'
    model, checkpoint = load_model(checkpoint_path, device)
    test_dataset, test_provenance = load_dataset('TEST', args.test_file, args.cache_dir)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    targets, probabilities = evaluate(model, test_loader, device)
    predictions = (probabilities > 0.5).astype(np.int64)
    tracker = MetricsTracker()
    tracker.update(0.0, torch.from_numpy(predictions), torch.from_numpy(targets), torch.from_numpy(probabilities))
    metrics = tracker.compute()
    metrics.pop('loss')
    metrics.update(tp=tracker.tp, tn=tracker.tn, fp=tracker.fp, fn=tracker.fn, total=len(targets))
    report = {'checkpoint': str(checkpoint_path), 'best_epoch': int(checkpoint['epoch']) + 1,
              'seed': args.seed, 'data': test_provenance, 'threshold': 0.5, 'comparison': '>',
              'test_threshold_search': False, 'metrics': metrics}
    test_output = output / 'test'
    test_output.mkdir()
    (test_output / 'test_metrics_babybeat.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    pd.DataFrame({'sample_index': np.arange(1, len(targets) + 1), 'label': targets,
                  'probability': probabilities, 'prediction': predictions}).to_csv(test_output / 'predictions.csv', index=False)
    text = format_metrics_text(config['model_name'], checkpoint_path, 'BabyBeat', ['raw_fhr'], metrics)
    (test_output / 'test_metrics_babybeat.txt').write_text(text)
    logger.info(text)
    logger.info('Results saved to %s', output)


if __name__ == '__main__':
    main()
