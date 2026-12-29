"""Standalone LOHO two-stage training.

Epoch losses, baseline pretraining and scheduling are local copies of the main
trainer protocol (training/train.py). They are intentionally kept here rather
than importing or monkeypatching the original training entry point. Shared model,
dataset and metric implementations remain the original project classes.
"""
import os
os.environ['CUDA_DEVICE_ORDER'] = "PCI_BUS_ID"

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from data_loading.dataset import CTGDataset
from models.ExplainableCTGClassifier import ExplainableCTGClassifier
from evaluation.metrics import EarlyStopping, MetricsTracker, smoothness_term
from utils.logger import setup_logging
from experiments.loho.data import (load_metadata, select_fold, audit_fold,
                       verify_manifest, make_loaders, sha256_file, write_json)


def mean_source_metrics(source_metrics):
    if len(source_metrics) != 2:
        raise ValueError('Exactly two source validation hospitals are required')
    result = {key: float(np.mean([metrics[key] for metrics in source_metrics.values()]))
              for key in next(iter(source_metrics.values()))}
    if not np.isfinite(result['gmean']):
        raise ValueError('Non-finite mean source validation G-Mean')
    return result


def train_epoch(
	model: nn.Module,
	dataloader: DataLoader,
	cls_criterion: nn.Module,
	baseline_criterion: nn.Module,
	optimizer: optim.Optimizer,
	device: torch.device,
	scaler: Optional[GradScaler] = None,
	use_amp: bool = False,
	baseline_loss_weight: float = 0.1,
	baseline_smoothness_weight: float = 0.01,
	evidence_smoothness_weight: float = 0.01
) -> Dict[str, float]:
	"""Train one epoch with multi-task loss."""
	model.train()
	metrics = MetricsTracker()
	total_baseline_loss = 0.0
	total_baseline_smooth_loss = 0.0
	total_evidence_smooth_loss = 0.0
	num_batches = 0

	for inputs, labels in dataloader:
		inputs = inputs.to(device)
		labels = labels.to(device)

		raw_fhr = inputs[:, 0:1, :]
		gt_baseline = inputs[:, 1:, :]

		optimizer.zero_grad()

		if use_amp and scaler is not None:
			with autocast(device_type='cuda'):
				outputs = model(raw_fhr, return_interpretability=True)
				logits = outputs['logits']
				pred_baseline = outputs['baseline']
				evidence = outputs['evidence']

				l_pred = pred_baseline.shape[-1]
				gt_baseline_ds = F.adaptive_avg_pool1d(gt_baseline, l_pred)

				cls_loss = cls_criterion(logits, labels)
				baseline_loss = baseline_criterion(pred_baseline, gt_baseline_ds)
				baseline_smooth_loss = smoothness_term(pred_baseline)
				evidence_smooth_loss = smoothness_term(evidence)

				loss = (
					cls_loss
					+ baseline_loss_weight * baseline_loss
					+ baseline_smoothness_weight * baseline_smooth_loss
					+ evidence_smoothness_weight * evidence_smooth_loss
				)

			scaler.scale(loss).backward()
			scaler.unscale_(optimizer)
			torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
			scaler.step(optimizer)
			scaler.update()
		else:
			outputs = model(raw_fhr, return_interpretability=True)
			logits = outputs['logits']
			pred_baseline = outputs['baseline']
			evidence = outputs['evidence']

			l_pred = pred_baseline.shape[-1]
			gt_baseline_ds = F.adaptive_avg_pool1d(gt_baseline, l_pred)

			cls_loss = cls_criterion(logits, labels)
			baseline_loss = baseline_criterion(pred_baseline, gt_baseline_ds)
			baseline_smooth_loss = smoothness_term(pred_baseline)
			evidence_smooth_loss = smoothness_term(evidence)

			loss = (
				cls_loss
				+ baseline_loss_weight * baseline_loss
				+ baseline_smoothness_weight * baseline_smooth_loss
				+ evidence_smoothness_weight * evidence_smooth_loss
			)

			loss.backward()
			torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
			optimizer.step()

		preds = logits.argmax(dim=1)
		probs = torch.softmax(logits.detach(), dim=1)[:, 1]
		metrics.update(cls_loss.item(), preds.cpu(), labels.cpu(), probs.cpu())
		total_baseline_loss += baseline_loss.item()
		total_baseline_smooth_loss += baseline_smooth_loss.item()
		total_evidence_smooth_loss += evidence_smooth_loss.item()
		num_batches += 1

	result = metrics.compute()
	result['baseline_loss'] = total_baseline_loss / max(num_batches, 1)
	result['baseline_smooth_loss'] = total_baseline_smooth_loss / max(num_batches, 1)
	result['evidence_smooth_loss'] = total_evidence_smooth_loss / max(num_batches, 1)
	return result

@torch.no_grad()
def validate(
	model: nn.Module,
	dataloader: DataLoader,
	cls_criterion: nn.Module,
	baseline_criterion: nn.Module,
	device: torch.device
) -> Dict[str, float]:
	"""Validate one epoch with multi-task losses reported."""
	model.eval()
	metrics = MetricsTracker()
	total_baseline_loss = 0.0
	total_baseline_smooth_loss = 0.0
	total_evidence_smooth_loss = 0.0
	num_batches = 0

	for inputs, labels in dataloader:
		inputs = inputs.to(device)
		labels = labels.to(device)

		raw_fhr = inputs[:, 0:1, :]
		gt_baseline = inputs[:, 1:, :]

		outputs = model(raw_fhr, return_interpretability=True)
		logits = outputs['logits']
		pred_baseline = outputs['baseline']
		evidence = outputs['evidence']

		l_pred = pred_baseline.shape[-1]
		gt_baseline_ds = F.adaptive_avg_pool1d(gt_baseline, l_pred)

		cls_loss = cls_criterion(logits, labels)
		baseline_loss = baseline_criterion(pred_baseline, gt_baseline_ds)
		baseline_smooth_loss = smoothness_term(pred_baseline)
		evidence_smooth_loss = smoothness_term(evidence)

		preds = logits.argmax(dim=1)
		probs = torch.softmax(logits, dim=1)[:, 1]
		metrics.update(cls_loss.item(), preds.cpu(), labels.cpu(), probs.cpu())
		total_baseline_loss += baseline_loss.item()
		total_baseline_smooth_loss += baseline_smooth_loss.item()
		total_evidence_smooth_loss += evidence_smooth_loss.item()
		num_batches += 1

	result = metrics.compute()
	result['baseline_loss'] = total_baseline_loss / max(num_batches, 1)
	result['baseline_smooth_loss'] = total_baseline_smooth_loss / max(num_batches, 1)
	result['evidence_smooth_loss'] = total_evidence_smooth_loss / max(num_batches, 1)


	return result

def baseline_epoch(
	model: nn.Module,
	dataloader: DataLoader,
	device: torch.device,
	baseline_loss_weight: float = 1.0,
	baseline_smoothness_weight: float = 0.05,
	optimizer: Optional[optim.Optimizer] = None,
	scaler: Optional[GradScaler] = None,
	use_amp: bool = False
) -> Dict[str, float]:
	"""Train or evaluate baseline prediction without executing the classifier."""
	training = optimizer is not None
	model.train(training)
	criterion = nn.SmoothL1Loss()
	parameters = list(model.encoder.parameters()) + list(model.baseline_branch.parameters())
	totals = {'loss': 0.0, 'baseline_loss': 0.0, 'baseline_smooth_loss': 0.0}
	total_samples = 0
	total_absolute_error = 0.0
	total_points = 0

	for inputs, _ in dataloader:
		inputs = inputs.to(device)
		if training:
			optimizer.zero_grad(set_to_none=True)
		with torch.set_grad_enabled(training):
			with autocast(device_type=device.type, enabled=use_amp and device.type == 'cuda'):
				prediction = model.forward_baseline(inputs[:, 0:1, :])
				target = F.adaptive_avg_pool1d(inputs[:, 1:2, :], prediction.shape[-1])
				baseline_loss = criterion(prediction, target)
				smooth_loss = smoothness_term(prediction)
				loss = baseline_loss_weight * baseline_loss + baseline_smoothness_weight * smooth_loss
			if not torch.isfinite(loss):
				raise ValueError("Non-finite baseline loss")
			if training:
				if use_amp and scaler is not None and device.type == 'cuda':
					scaler.scale(loss).backward()
					scaler.unscale_(optimizer)
					torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
					scaler.step(optimizer)
					scaler.update()
				else:
					loss.backward()
					torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
					optimizer.step()

		batch_size = inputs.shape[0]
		totals['loss'] += loss.item() * batch_size
		totals['baseline_loss'] += baseline_loss.item() * batch_size
		totals['baseline_smooth_loss'] += smooth_loss.item() * batch_size
		total_samples += batch_size
		# PHYSIOLOGICAL_CENTERED normalization is (FHR - 135) / 85.
		total_absolute_error += (prediction.detach().float() - target.float()).abs().sum().item() * 85.0
		total_points += target.numel()

	if total_samples == 0:
		raise ValueError("Baseline training and validation loaders must be non-empty")
	result = {key: value / total_samples for key, value in totals.items()}
	result['baseline_mae_bpm'] = total_absolute_error / total_points
	return result

def pretrain_baseline(model, train_loader, val_loader, config, device, logger):
	"""Pretrain baseline estimation and restore the best validation weights."""
	output_dir = Path(config['pretrain_output_dir'])
	checkpoint_dir = output_dir / 'checkpoints'
	checkpoint_dir.mkdir(parents=True, exist_ok=True)
	parameters = list(model.encoder.parameters()) + list(model.baseline_branch.parameters())
	optimizer = optim.AdamW(parameters, lr=config['pretrain_lr'], weight_decay=config['weight_decay'])
	warmup_epochs = config.get('warmup_epochs', 5)
	warmup_scheduler = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
	main_scheduler = CosineAnnealingLR(
		optimizer, T_max=max(config['pretrain_epochs'] - warmup_epochs, 1),
		eta_min=config['pretrain_lr'] * 0.01
	)
	scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[warmup_epochs])
	use_amp = config.get('use_amp', False) and device.type == 'cuda'
	scaler = GradScaler('cuda') if use_amp else None
	early_stopping = EarlyStopping(patience=config['pretrain_patience'], mode='min')
	history = {f'{split}_{metric}': [] for split in ('train', 'val')
		for metric in ('loss', 'baseline_loss', 'baseline_smooth_loss', 'baseline_mae_bpm')}
	logger.info("=" * 70)
	logger.info("Stage 1: Baseline Pretraining (encoder and baseline branch only)")
	logger.info(f"Epochs: {config['pretrain_epochs']}, Learning rate: {config['pretrain_lr']}")
	logger.info("Selection: minimum validation baseline SmoothL1 loss")
	logger.info("=" * 70)

	for epoch in range(config['pretrain_epochs']):
		train_metrics = baseline_epoch(
			model, train_loader, device, config['baseline_loss_weight'],
			config['baseline_smoothness_weight'], optimizer, scaler, use_amp
		)
		# Validate in full precision, matching joint validation.
		val_metrics = baseline_epoch(
			model, val_loader, device, config['baseline_loss_weight'], config['baseline_smoothness_weight']
		)
		scheduler.step()
		for split, metrics in (('train', train_metrics), ('val', val_metrics)):
			for key, value in metrics.items():
				history[f'{split}_{key}'].append(value)
		logger.info(
			f"Pretrain Epoch [{epoch + 1}/{config['pretrain_epochs']}] | "
			f"Train - BsL: {train_metrics['baseline_loss']:.6f}, MAE: {train_metrics['baseline_mae_bpm']:.3f} bpm | "
			f"Val - BsL: {val_metrics['baseline_loss']:.6f}, MAE: {val_metrics['baseline_mae_bpm']:.3f} bpm"
		)
		if early_stopping(val_metrics['baseline_loss']):
			torch.save({
				'epoch': epoch, 'stage': 'baseline_pretraining',
				'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
				'val_baseline_loss': val_metrics['baseline_loss'],
				'val_baseline_mae_bpm': val_metrics['baseline_mae_bpm'], 'config': config
			}, checkpoint_dir / 'best_baseline.pt')
			logger.info("  -> New best baseline model saved!")
		if early_stopping.early_stop:
			logger.info(f"Baseline early stopping triggered at epoch {epoch + 1}")
			break

	torch.save({'epoch': epoch, 'stage': 'baseline_pretraining',
		'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
		'history': history, 'config': config}, checkpoint_dir / 'final_baseline.pt')
	np.savez(output_dir / 'history.npz', **{key: np.array(value) for key, value in history.items()})
	best_path = checkpoint_dir / 'best_baseline.pt'
	checkpoint = torch.load(best_path, map_location=device, weights_only=True)
	model.load_state_dict(checkpoint['model_state_dict'], strict=True)
	model.zero_grad(set_to_none=True)
	summary = pd.DataFrame([{
		'Model': config['model_name'], 'Stage': 'baseline_pretraining',
		'Best_Epoch': checkpoint['epoch'] + 1,
		'Val_Baseline_Loss': checkpoint['val_baseline_loss'],
		'Val_Baseline_MAE_bpm': checkpoint['val_baseline_mae_bpm']
	}])
	summary.to_csv(output_dir / 'summary.csv', index=False)
	(output_dir / 'summary.txt').write_text(summary.to_string(index=False) + '\n')
	logger.info(f"Restored baseline checkpoint from epoch {checkpoint['epoch'] + 1}: {best_path}")
	return checkpoint['epoch'] + 1

def make_joint_scheduler(optimizer, config):
	"""Use the same warmup and full-duration cosine schedule as train.py."""
	warmup_epochs = config.get('warmup_epochs', 5)
	warmup_scheduler = LinearLR(
		optimizer,
		start_factor=0.1,
		end_factor=1.0,
		total_iters=warmup_epochs
	)
	main_scheduler = CosineAnnealingLR(
		optimizer,
		T_max=max(config['epochs'] - warmup_epochs, 1),
		eta_min=config['learning_rate'] * 0.01
	)
	scheduler = SequentialLR(
		optimizer,
		schedulers=[warmup_scheduler, main_scheduler],
		milestones=[warmup_epochs]
	)

	return scheduler

def train(
	model: nn.Module,
	train_loader: DataLoader,
	val_loader: Dict[str, DataLoader],
	config: dict,
	device: torch.device,
	logger
) -> Dict[str, list]:
	"""Main training loop."""
	cls_criterion = nn.CrossEntropyLoss()
	baseline_criterion = nn.SmoothL1Loss()
	baseline_loss_weight = config.get('baseline_loss_weight', 0.1)
	baseline_smoothness_weight = config.get('baseline_smoothness_weight', 0.01)
	evidence_smoothness_weight = config.get('evidence_smoothness_weight', 0.01)

	optimizer = optim.AdamW(
		model.parameters(),
		lr=config['learning_rate'],
		weight_decay=config['weight_decay']
	)

	scheduler = make_joint_scheduler(optimizer, config)

	use_amp = config.get('use_amp', False) and device.type == 'cuda'
	scaler = GradScaler('cuda') if use_amp else None

	early_stopping = EarlyStopping(patience=config.get('patience', 10), mode='max')

	history = {
		'train_loss': [], 'train_baseline_loss': [],
		'train_baseline_smooth_loss': [], 'train_evidence_smooth_loss': [],
		'train_acc': [], 'train_bal_acc': [], 'train_f1': [],
		'train_sens': [], 'train_spec': [], 'train_gmean': [],
		'train_auprc': [], 'train_auroc': [],
		'val_loss': [], 'val_baseline_loss': [],
		'val_baseline_smooth_loss': [], 'val_evidence_smooth_loss': [],
		'val_acc': [], 'val_bal_acc': [], 'val_f1': [],
		'val_sens': [], 'val_spec': [], 'val_gmean': [],
		'val_auprc': [], 'val_auroc': [], 'learning_rate': []
	}

	checkpoint_dir = Path(config.get('checkpoint_dir', 'checkpoints'))
	checkpoint_dir.mkdir(parents=True, exist_ok=True)

	logger.info("=" * 70)
	logger.info("ExplainableCTGClassifier LOHO Joint Fine-tuning")
	logger.info("=" * 70)
	logger.info(f"Device: {device}")
	logger.info(f"Batch split: {config['batch_split_name']}")
	logger.info(f"Features: {config['features']}")
	logger.info(f"Epochs: {config['epochs']}")
	logger.info(f"Learning rate: {config['learning_rate']}")
	logger.info(f"Baseline loss weight: {baseline_loss_weight}")
	logger.info(f"Baseline smoothness weight: {baseline_smoothness_weight}")
	logger.info(f"Evidence smoothness weight: {evidence_smoothness_weight}")
	logger.info(f"Mixed precision: {use_amp}")
	logger.info("=" * 70)

	validation_rows = []
	selection_metric = 'gmean'
	best_score = -float('inf')
	logger.info(f"Checkpoint selection: arithmetic mean of two source-hospital validation G-Means; classification metrics use fixed threshold 0.5; no threshold search")
	logger.info("Original warmup/cosine schedule; early stopping counts from the first epoch")

	for epoch in range(config['epochs']):
		current_lr = optimizer.param_groups[0]['lr']
		history['learning_rate'].append(current_lr)
		train_metrics = train_epoch(
			model=model,
			dataloader=train_loader,
			cls_criterion=cls_criterion,
			baseline_criterion=baseline_criterion,
			optimizer=optimizer,
			device=device,
			scaler=scaler,
			use_amp=use_amp,
			baseline_loss_weight=baseline_loss_weight,
			baseline_smoothness_weight=baseline_smoothness_weight,
			evidence_smoothness_weight=evidence_smoothness_weight
		)

		source_metrics = {
			hospital: validate(model, loader, cls_criterion, baseline_criterion, device)
			for hospital, loader in val_loader.items()
		}
		val_metrics = mean_source_metrics(source_metrics)
		for hospital, metrics in source_metrics.items():
			validation_rows.append({'epoch': epoch + 1, 'hospital': hospital, **metrics})
		logger.info(f"Source validation G-Mean: { {h: m['gmean'] for h, m in source_metrics.items()} }")

		scheduler.step()

		logger.info(
			f"Epoch [{epoch + 1}/{config['epochs']}] LR: {current_lr:.2e} | "
			f"Train - ClsL: {train_metrics['loss']:.4f}, BsL: {train_metrics['baseline_loss']:.4f}, "
			f"BsSmL: {train_metrics['baseline_smooth_loss']:.4f}, EvSmL: {train_metrics['evidence_smooth_loss']:.4f}, "
			f"Acc: {train_metrics['accuracy']:.4f}, F1: {train_metrics['f1']:.4f}, "
			f"Sens: {train_metrics['sensitivity']:.4f}, Spec: {train_metrics['specificity']:.4f}, "
			f"BalAcc: {train_metrics['balanced_accuracy']:.4f}, "
			f"AUPRC: {train_metrics['auprc']:.4f}, AUROC: {train_metrics['auroc']:.4f}, "
			f"G-Mean: {train_metrics['gmean']:.4f} | "
			f"Val - ClsL: {val_metrics['loss']:.4f}, BsL: {val_metrics['baseline_loss']:.4f}, "
			f"BsSmL: {val_metrics['baseline_smooth_loss']:.4f}, EvSmL: {val_metrics['evidence_smooth_loss']:.4f}, "
			f"Acc: {val_metrics['accuracy']:.4f}, F1: {val_metrics['f1']:.4f}, "
			f"Sens: {val_metrics['sensitivity']:.4f}, Spec: {val_metrics['specificity']:.4f}, "
			f"BalAcc: {val_metrics['balanced_accuracy']:.4f}, "
			f"AUPRC: {val_metrics['auprc']:.4f}, AUROC: {val_metrics['auroc']:.4f}, "
			f"G-Mean: {val_metrics['gmean']:.4f}"
		)

		history['train_loss'].append(train_metrics['loss'])
		history['train_baseline_loss'].append(train_metrics['baseline_loss'])
		history['train_baseline_smooth_loss'].append(train_metrics['baseline_smooth_loss'])
		history['train_evidence_smooth_loss'].append(train_metrics['evidence_smooth_loss'])
		history['train_acc'].append(train_metrics['accuracy'])
		history['train_bal_acc'].append(train_metrics['balanced_accuracy'])
		history['train_f1'].append(train_metrics['f1'])
		history['train_sens'].append(train_metrics['sensitivity'])
		history['train_spec'].append(train_metrics['specificity'])
		history['train_gmean'].append(train_metrics['gmean'])
		history['train_auprc'].append(train_metrics['auprc'])
		history['train_auroc'].append(train_metrics['auroc'])

		history['val_loss'].append(val_metrics['loss'])
		history['val_baseline_loss'].append(val_metrics['baseline_loss'])
		history['val_baseline_smooth_loss'].append(val_metrics['baseline_smooth_loss'])
		history['val_evidence_smooth_loss'].append(val_metrics['evidence_smooth_loss'])
		history['val_acc'].append(val_metrics['accuracy'])
		history['val_bal_acc'].append(val_metrics['balanced_accuracy'])
		history['val_f1'].append(val_metrics['f1'])
		history['val_sens'].append(val_metrics['sensitivity'])
		history['val_spec'].append(val_metrics['specificity'])
		history['val_gmean'].append(val_metrics['gmean'])
		history['val_auprc'].append(val_metrics['auprc'])
		history['val_auroc'].append(val_metrics['auroc'])

		if not np.isfinite(val_metrics[selection_metric]):
			raise ValueError('Checkpoint selection metric must be finite')
		if early_stopping(val_metrics[selection_metric]):
			best_score = val_metrics[selection_metric]

			checkpoint_path = checkpoint_dir / 'best_model.pt'
			torch.save({
				'epoch': epoch,
				'selection_metric': 'mean_source_val_gmean',
				'source_val_gmeans': {h: m['gmean'] for h, m in source_metrics.items()},
				'selection_score': best_score,
				'scheduler_state_dict': scheduler.state_dict(),
				'model_state_dict': model.state_dict(),
				'optimizer_state_dict': optimizer.state_dict(),
				'val_gmean': val_metrics['gmean'],
				'val_balanced_accuracy': val_metrics['balanced_accuracy'],
				'val_auprc': val_metrics['auprc'],
				'val_auroc': val_metrics['auroc'],
				'val_f1': val_metrics['f1'],
				'val_sens': val_metrics['sensitivity'],
				'val_spec': val_metrics['specificity'],
				'config': config
			}, checkpoint_path)
			logger.info(f"  -> New best model saved! G-Mean: {best_score:.4f}")

		# Stop after the configured number of epochs without G-Mean improvement.
		if early_stopping.early_stop:
			logger.info(f"Early stopping triggered at epoch {epoch + 1}")
			break

	final_path = checkpoint_dir / 'final_model.pt'
	torch.save({
		'epoch': epoch,
		'model_state_dict': model.state_dict(),
		'optimizer_state_dict': optimizer.state_dict(),
		'scheduler_state_dict': scheduler.state_dict(),
		'history': history,
		'config': config
	}, final_path)

	logger.info("=" * 70)
	logger.info(f"Training completed! Best Val G-Mean: {best_score:.4f}")
	logger.info(f"Checkpoints saved to: {checkpoint_dir}")
	logger.info("=" * 70)
	pd.DataFrame(validation_rows).to_csv(checkpoint_dir.parent / 'validation_by_hospital.csv', index=False)
	return history


@torch.no_grad()
def evaluate_external(model, loader, frame, device, output_dir, config, checkpoint):
    """Freeze the selected model and evaluate raw FHR only, once, at p > 0.5."""
    model.eval()
    model.requires_grad_(False)
    labels, probabilities = [], []
    for inputs, target in loader:
        logits = model(inputs.to(device))
        probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
        labels.extend(target.tolist())
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if not np.array_equal(labels, frame['label'].to_numpy()):
        raise ValueError('External predictions do not match fixed test order/labels')
    if not np.isfinite(probabilities).all():
        raise ValueError('Non-finite external probabilities')
    predictions = (probabilities > 0.5).astype(np.int64)
    tracker = MetricsTracker()
    tracker.update(0.0, torch.from_numpy(predictions), torch.from_numpy(labels), torch.from_numpy(probabilities))
    values = tracker.compute()
    values.pop('loss')
    values.pop('recall')
    report = {
        'status': 'SMOKE_ONLY' if config['smoke'] else 'COMPLETED',
        'external_hospital': config['external_hospital'], 'sources': config['sources'],
        'seed': config['seed'], 'threshold': 0.5, 'comparison': '>',
        'n_test': len(labels), 'n_positive': int(labels.sum()),
        'best_epoch': checkpoint['epoch'] + 1,
        'pretrain_best_epoch': config['pretrain_best_epoch'],
        'selection_metric': 'mean_source_val_gmean',
        'selection_score': checkpoint['selection_score'],
        'source_val_gmeans': checkpoint['source_val_gmeans'],
        'checkpoint_sha256': sha256_file(Path(config['checkpoint_dir']) / 'best_model.pt'),
        'patient_basis': config['patient_basis'],
        'tp': tracker.tp, 'tn': tracker.tn, 'fp': tracker.fp, 'fn': tracker.fn,
        **values
    }
    write_json(output_dir / 'metrics.json', report)
    pd.DataFrame([[tracker.tn, tracker.fp], [tracker.fn, tracker.tp]],
                 index=['true_0', 'true_1'], columns=['pred_0', 'pred_1']).to_csv(output_dir / 'confusion_matrix.csv')
    pd.DataFrame({'hospital': config['external_hospital'], 'record_id': frame['record_id'].to_numpy(),
                  'seed': config['seed'], 'y_true': labels, 'y_prob': probabilities,
                  'y_pred': predictions}).to_csv(output_dir / 'predictions.csv', index=False)
    return report


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def run_seed(config, sources, active, manifest, output_dir, device):
    output_dir.mkdir(parents=True, exist_ok=False)
    seed = config['seed']
    config = dict(config, checkpoint_dir=str(output_dir / 'checkpoints'),
                  pretrain_output_dir=str(output_dir / 'pretraining'),
                  model_name='ExplainableCTGClassifier', features=['raw_fhr', 'baseline'],
                  batch_split_name='+'.join(sources), sources=sources,
                  training_protocol='baseline_pretraining_then_joint',
                  evaluation_protocol='fixed_0_5_mean_source_val_gmean',
                  selection_metric='mean_source_val_gmean',
                  torch_version=str(torch.__version__), device=str(device),
                  normalization='(r-135)/85', target_baseline_used=False,
                  initialization='random; no existing hospital weights loaded')
    set_seed(seed)
    model_keys = ('base_channels', 'final_channels', 'dropout', 'baseline_window', 'deviation_window',
                  'evidence_hidden', 'evidence_temperature', 'deviation_channels', 'detach_baseline')
    model = ExplainableCTGClassifier(input_channels=1, num_classes=2,
                                    **{key: config[key] for key in model_keys}).to(device)
    train_loader, val_loaders, pretrain_val, counts = make_loaders(config, sources, active, seed)
    config['source_train_class_counts'] = counts.tolist()
    config['class_weights'] = (1.0 / counts).tolist()
    config['sampler'] = 'Merged source Train inverse class frequency; replacement=True; num_samples=N_train'
    write_json(output_dir / 'protocol.json', config)
    logger = setup_logging(str(output_dir), 'train')
    logger.info('External=%s Sources=%s Seed=%s; patient basis=%s',
                config['external_hospital'], sources, seed, config['patient_basis']['status'])
    if 'cuda_device' in config:
        logger.info('CUDA device: %s', config['cuda_device'])
    config['pretrain_best_epoch'] = pretrain_baseline(model, train_loader, pretrain_val, config, device, logger)
    # Match the original stage transition and sampling seeds exactly.
    set_seed(seed + 2)
    train_loader.sampler.generator.manual_seed(seed)
    train_loader.generator.manual_seed(seed + 1)
    for loader in val_loaders.values():
        loader.generator.manual_seed(seed + 1)
    config['stage'] = 'joint_finetuning'
    history = train(model, train_loader, val_loaders, config, device, logger)
    pd.DataFrame(history).rename_axis('epoch_index').to_csv(output_dir / 'history.csv')
    np.savez(output_dir / 'history.npz', **{key: np.asarray(value) for key, value in history.items()})
    checkpoint = torch.load(Path(config['checkpoint_dir']) / 'best_model.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    # Recheck audited inputs immediately before using the selected model on Test.
    verify_manifest(manifest)
    target = config['external_hospital']
    frame = active[(target, 'test')]
    dataset = CTGDataset(frame, str(Path(config['data_root']) / config['hospitals'][target]['processed_dir']),
                         feature_channels=['raw_fhr'])
    loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=False, num_workers=config['num_workers'])
    report = evaluate_external(model, loader, frame, device, output_dir, config, checkpoint)
    write_json(output_dir / 'protocol.json', config)
    logger.info('External evaluation complete: %s', report)
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
    return report



def prepare_output_directory(output_dir, config, append=False):
    """Append new seeds without overwriting prior provenance or partial runs."""
    if not append:
        output_dir.mkdir(parents=True, exist_ok=False)
        return output_dir
    original_path = output_dir / 'run_config.json'
    if not original_path.is_file():
        raise ValueError('--append requires an existing LOHO run with run_config.json')
    original = json.loads(original_path.read_text())
    # Seed selection and worker count describe invocation, not model protocol.
    for key, value in config.items():
        if key not in {'seeds', 'num_workers'} and original.get(key) != value:
            raise ValueError(f'Cannot append: configuration changed: {key}')
    invocation = output_dir / 'invocations' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    invocation.mkdir(parents=True, exist_ok=False)
    return invocation


def parse_args():
    parser = argparse.ArgumentParser(description='Independent two-stage Leave-One-Hospital-Out experiment')
    parser.add_argument('--config', type=Path, default=PROJECT_ROOT / 'configs' / 'loho.json')
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--external', choices=['H1', 'H2', 'H3', 'all'], default='all')
    parser.add_argument('--seeds', type=int, nargs='+', choices=[42, 43, 44])
    parser.add_argument('--output-dir', type=Path, help='Output directory under LOHO; defaults to formal_H1/H2/H3 or formal_all; use --append to add seeds')
    parser.add_argument('--append', action='store_true', help='Add missing seeds to the existing output directory; never overwrite existing seed directories')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--num-workers', type=int)
    parser.add_argument('--audit-only', action='store_true', help='Full active-record audit without training')
    parser.add_argument('--metadata-only', action='store_true', help='Inspect metadata only; never trains')
    parser.add_argument('--smoke', action='store_true', help='One epoch per stage, batch=2, 2 records/class/split; NON-PAPER output')
    return parser.parse_args()


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    if args.data_root:
        config['data_root'] = str(args.data_root.resolve())
    if not config.get('data_root'):
        raise ValueError('Provide --data-root or set data_root in the configuration.')
    if args.num_workers is not None:
        config['num_workers'] = args.num_workers
    if args.seeds:
        config['seeds'] = args.seeds
    if sorted(config['hospitals']) != ['H1', 'H2', 'H3']:
        raise ValueError('Exactly H1, H2 and H3 are required')
    if config['batch_size'] != 256 or config['sequence_length'] != 4800 or config['sampling_rate_hz'] != 4:
        raise ValueError('Formal protocol requires batch_size=256, length=4800, 4 Hz')
    if config['threshold'] != 0.5 or config['comparison'] != '>':
        raise ValueError('Threshold must remain fixed at p > 0.5')
    if not config['seeds'] or len(set(config['seeds'])) != len(config['seeds']) or not set(config['seeds']) <= {42, 43, 44}:
        raise ValueError('Seeds must be a nonempty, unique subset of 42,43,44')
    for key in ('epochs', 'pretrain_epochs', 'patience', 'pretrain_patience', 'warmup_epochs',
                'learning_rate', 'pretrain_lr', 'baseline_loss_weight'):
        if config[key] <= 0:
            raise ValueError(f'{key} must be positive')
    if config['num_workers'] < 0:
        raise ValueError('num_workers must be nonnegative')
    config['smoke'] = args.smoke
    if args.smoke:
        config.update(epochs=1, pretrain_epochs=1, batch_size=2, num_workers=0)
        if args.seeds is None:
            config['seeds'] = [42]
    mode = 'smoke' if args.smoke else ('audit' if args.audit_only or args.metadata_only else 'formal')
    base = Path(__file__).resolve().parent
    default_name = f'formal_{args.external}' if mode == 'formal' else f'{mode}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    output_dir = (args.output_dir or base / 'outputs' / default_name).resolve()
    if not output_dir.is_relative_to(base):
        raise ValueError('All LOHO outputs must remain under the LOHO directory')
    invocation_dir = prepare_output_directory(output_dir, config, args.append)
    print(f'Output: {output_dir}', flush=True)
    if not args.metadata_only and not args.audit_only and torch.device(args.device).type == 'cuda':
        device = torch.device(args.device)
        properties = torch.cuda.get_device_properties(device)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        config['cuda_device'] = {
            'logical_device': str(device), 'name': properties.name,
            'uuid': str(getattr(properties, 'uuid', 'unavailable')),
            'device_order': os.environ.get('CUDA_DEVICE_ORDER'),
            'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES', '<all>')
        }
        print(f"CUDA device: {config['cuda_device']}", flush=True)
        print(f'GPU memory before audit/training: {free_bytes / 2**30:.2f} / {total_bytes / 2**30:.2f} GiB free', flush=True)
    # Snapshots include all locally implemented protocol and shared numerical code.
    snapshot_dir = invocation_dir / 'code_snapshot'
    snapshot_dir.mkdir()
    code_paths = list(base.glob('*.py')) + [PROJECT_ROOT / 'configs' / 'loho.json',
        PROJECT_ROOT / 'models/ExplainableCTGClassifier.py',
        PROJECT_ROOT / 'data_loading/dataset.py', PROJECT_ROOT / 'preprocessing/normalization.py',
        PROJECT_ROOT / 'evaluation/metrics.py']
    hashes = {}
    for path in code_paths:
        name = str(path.relative_to(PROJECT_ROOT)).replace('/', '__')
        (snapshot_dir / name).write_bytes(path.read_bytes())
        hashes[str(path.relative_to(PROJECT_ROOT))] = sha256_file(path)
    write_json(invocation_dir / 'code_hashes.json', hashes)
    frames, provenance = load_metadata(config)
    patient_basis = {'status': 'DISTINCT_PATIENTS_REQUIRED',
                     'source': 'Input data requirement',
                     'statement': 'Records must be nonduplicate and from distinct patients; fixed splits are retained. This condition is not inferred by the code.'}
    config['patient_basis'] = patient_basis
    if args.append:
        original_audit = json.loads((output_dir / 'metadata_audit.json').read_text())
        if original_audit['fixed_splits'] != provenance:
            raise ValueError('Cannot append: fixed split metadata changed')
    write_json(invocation_dir / 'metadata_audit.json', {'fixed_splits': provenance, 'patient_basis': patient_basis,
                'note': 'The data provider must establish patient independence before running this protocol.'})
    write_json(invocation_dir / 'run_config.json', config)
    if args.metadata_only:
        print(json.dumps({'fixed_splits': provenance, 'patient_basis': patient_basis}, ensure_ascii=False, indent=2))
        return
    targets = sorted(frames) if args.external == 'all' else [args.external]
    for target in targets:
        sources, active = select_fold(frames, target, args.smoke)
        fold_dir = output_dir / f'external_{target}' / ('sources_' + '_'.join(sources))
        fold_dir.mkdir(parents=True, exist_ok=args.append)
        pending_seeds = []
        for seed in config['seeds']:
            seed_dir = fold_dir / f'seed{seed}'
            if seed_dir.exists():
                result_path = seed_dir / 'metrics.json'
                if args.append and result_path.is_file():
                    result = json.loads(result_path.read_text())
                    if (result.get('status') == 'COMPLETED' and result.get('seed') == seed
                            and result.get('external_hospital') == target
                            and result.get('checkpoint_sha256') == sha256_file(seed_dir / 'checkpoints/best_model.pt')):
                        print(f'Skipping completed result: {seed_dir}', flush=True)
                        continue
                raise FileExistsError(f'Incomplete or conflicting seed directory: {seed_dir}. Archive it before restarting this seed.')
            pending_seeds.append(seed)
        if not pending_seeds and not args.audit_only:
            continue
        # Each append operation keeps its own fresh audit, leaving old evidence intact.
        audit_dir = invocation_dir / f'external_{target}' / ('sources_' + '_'.join(sources)) if args.append else fold_dir
        audit_dir.mkdir(parents=True, exist_ok=True)
        manifest = audit_fold(config, active, audit_dir)
        if args.audit_only:
            continue
        for seed in pending_seeds:
            seed_config = dict(config, seed=seed, external_hospital=target, split_provenance=provenance,
                               source_code_sha256=hashes)
            run_seed(seed_config, sources, active, manifest, fold_dir / f'seed{seed}', torch.device(args.device))
    write_json(invocation_dir / 'completion.json', {'mode': mode, 'external_hospitals': targets,
               'seeds': config['seeds'], 'status': 'AUDITED' if args.audit_only else 'COMPLETED'})
    print(f'Finished: {output_dir}', flush=True)


if __name__ == '__main__':
    main()
