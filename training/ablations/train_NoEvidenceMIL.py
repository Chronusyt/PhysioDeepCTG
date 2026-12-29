"""
Training protocol for NoEvidenceMIL.

Joint training uses a warmup/cosine schedule and G-Mean selection.
Baseline pretraining is optional and disabled by default. Checkpoint selection and early stopping use validation G-Mean at threshold 0.5.
Classification metrics use a fixed probability threshold of 0.5.
"""

import os
os.environ['CUDA_DEVICE_ORDER'] = "PCI_BUS_ID"
import sys
import argparse
import json
import math
import random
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
from torch.utils.data import DataLoader, WeightedRandomSampler, SequentialSampler

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from data_loading.schema import validate_metadata_columns
from data_loading.paths import cohort_paths, resolve_dataset_paths
from data_loading.dataset import CTGDataset
from utils.logger import setup_logging
from evaluation.metrics import EarlyStopping, MetricsTracker, smoothness_term
from models.ablations.NoEvidenceMIL import ExplainableCTGClassifier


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


				l_pred = pred_baseline.shape[-1]
				gt_baseline_ds = F.adaptive_avg_pool1d(gt_baseline, l_pred)

				cls_loss = cls_criterion(logits, labels)
				baseline_loss = baseline_criterion(pred_baseline, gt_baseline_ds)
				baseline_smooth_loss = smoothness_term(pred_baseline)
				evidence_smooth_loss = logits.new_zeros(())  # No temporal evidence in this classifier.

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


			l_pred = pred_baseline.shape[-1]
			gt_baseline_ds = F.adaptive_avg_pool1d(gt_baseline, l_pred)

			cls_loss = cls_criterion(logits, labels)
			baseline_loss = baseline_criterion(pred_baseline, gt_baseline_ds)
			baseline_smooth_loss = smoothness_term(pred_baseline)
			evidence_smooth_loss = logits.new_zeros(())  # No temporal evidence in this classifier.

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


		l_pred = pred_baseline.shape[-1]
		gt_baseline_ds = F.adaptive_avg_pool1d(gt_baseline, l_pred)

		cls_loss = cls_criterion(logits, labels)
		baseline_loss = baseline_criterion(pred_baseline, gt_baseline_ds)
		baseline_smooth_loss = smoothness_term(pred_baseline)
		evidence_smooth_loss = logits.new_zeros(())  # No temporal evidence in this classifier.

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


def seed_worker(worker_id):
	"""Seed NumPy and Python random state in each data-loading worker."""
	worker_seed = torch.initial_seed() % (2 ** 32)
	np.random.seed(worker_seed)
	random.seed(worker_seed)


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
	val_loader: DataLoader,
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
	logger.info("NoEvidenceMIL Joint Fine-tuning (Unified Batch Script)")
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

	selection_metric = 'gmean'
	best_score = -float('inf')
	logger.info(f"Checkpoint selection: validation G-Mean; classification metrics use fixed threshold 0.5; no threshold search")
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

		val_metrics = validate(
			model=model,
			dataloader=val_loader,
			cls_criterion=cls_criterion,
			baseline_criterion=baseline_criterion,
			device=device
		)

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
				'selection_metric': selection_metric,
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

		# Stop after the same non-improvement patience as the full Main Model model.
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
	return history


def variable_length_collate_fn(batch):
	"""Pad batch to max sequence length."""
	signals, labels = zip(*batch)

	batch_size = len(signals)
	channels = signals[0].shape[0]
	lengths = torch.tensor([sig.shape[1] for sig in signals], dtype=torch.long)
	max_len = int(lengths.max().item())

	dtype = signals[0].dtype
	padded = torch.zeros((batch_size, channels, max_len), dtype=dtype)

	for i, sig in enumerate(signals):
		seq_len = sig.shape[1]
		padded[i, :, :seq_len] = sig

	labels = torch.stack(labels).long()
	return padded, labels


def parse_args():
	parser = argparse.ArgumentParser(
		description='Train NoEvidenceMIL with the original training schedule and G-Mean selection.'
	)

	parser.add_argument('--metadata', help='Metadata workbook override; defaults to processed_metadata.xlsx in the processed directory.')
	parser.add_argument('--processed_dir', help='Processed recording directory override.')
	parser.add_argument('--data_root', type=str, required=True,
						help='Root directory for CTG data')
	parser.add_argument('--batch', type=int, choices=[1, 2, 3], required=True,
						help='Batch id to train on: 1 => CTG-H1, 2 => CTG-H2, 3 => CTG-H3')
	parser.add_argument('--batch_size', type=int, default=256,
						help='Batch size for training')
	parser.add_argument('--num_workers', type=int, default=8,
						help='Number of data loading workers')

	parser.add_argument('--base_channels', type=int, default=32,
						help='Base number of channels for CNN encoder')
	parser.add_argument('--final_channels', type=int, default=128,
						help='Final output channels of CNN encoder')
	parser.add_argument('--dropout', type=float, default=0.1,
						help='Dropout rate')

	parser.add_argument('--evidence_hidden', type=int, default=64,
						help='Hidden dimension for evidence projection')
	parser.add_argument('--evidence_temperature', type=float, default=1.0,
						help='Temperature for evidence normalization')

	parser.add_argument('--baseline_window', type=int, default=31,
						help='Window size for baseline estimation')
	parser.add_argument('--deviation_window', type=int, default=31,
						help='Window size for deviation estimation')

	parser.add_argument('--epochs', type=int, default=1000,
						help='Number of training epochs')
	parser.add_argument('--lr', type=float, default=1e-4,
						help='Learning rate')
	parser.add_argument('--weight_decay', type=float, default=0.01,
						help='Weight decay')
	parser.add_argument('--patience', type=int, default=50,
						help='Early stopping patience')
	parser.add_argument('--baseline_loss_weight', type=float, default=1.0,
						help='Weight for baseline prediction auxiliary loss')
	parser.add_argument('--baseline_smoothness_weight', type=float, default=0.05,
						help='Weight for baseline smoothness regularization')
	parser.add_argument('--evidence_smoothness_weight', type=float, default=0.0,
						help='Weight for evidence smoothness regularization')
	parser.add_argument('--use_amp', action='store_true',
						help='Use mixed precision training')

	parser.add_argument('--output_dir', type=str, default='output',
						help='Simple output root directory')
	parser.add_argument('--pretrain_epochs', type=int, default=1000,
						help='Maximum number of baseline pretraining epochs')
	parser.add_argument('--pretrain_patience', type=int, default=50,
						help='Baseline validation loss early stopping patience')
	parser.add_argument('--pretrain_lr', type=float, default=1e-4,
						help='Learning rate for baseline pretraining')
	parser.add_argument('--seed', type=int, default=42,
						help='Seed for initialization, sampling and data-loading workers')
	pretraining_group = parser.add_mutually_exclusive_group()
	pretraining_group.add_argument('--pretrain', dest='skip_pretraining', action='store_false',
						help='Enable baseline pretraining before joint training')
	pretraining_group.add_argument('--skip_pretraining', dest='skip_pretraining', action='store_true',
						help='Train jointly from scratch (default)')
	parser.set_defaults(skip_pretraining=True)
	return parser.parse_args()


def main():
	args = parse_args()
	random.seed(args.seed)
	np.random.seed(args.seed)
	torch.manual_seed(args.seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(args.seed)
	torch.backends.cudnn.benchmark = False
	if args.epochs < 1 or args.patience < 1 or args.lr <= 0:
		raise ValueError("Epochs, patience and learning rate must be positive")
	if min(args.baseline_loss_weight, args.baseline_smoothness_weight, args.evidence_smoothness_weight) < 0:
		raise ValueError("Loss weights must be non-negative")

	if args.evidence_smoothness_weight != 0:
		raise ValueError("NoEvidenceMIL requires evidence smoothness weight to be zero")

	if args.pretrain_epochs < 1 or args.pretrain_patience < 1 or args.pretrain_lr <= 0:
		raise ValueError("Pretraining epochs, patience and learning rate must be positive")
	if not args.skip_pretraining and args.baseline_loss_weight <= 0:
		raise ValueError("Baseline pretraining requires a positive baseline loss weight")

	batch_split_name, processed_dirname = cohort_paths(args.batch)

	timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
	model_name = "NoEvidenceMIL"
	model_output_dir = Path(args.output_dir) / 'ablation' / model_name / f"{timestamp}_{batch_split_name}_seed{args.seed}{'' if args.skip_pretraining else '_pretrain'}"
	model_output_dir.mkdir(parents=True, exist_ok=True)

	logger = setup_logging(str(model_output_dir), "train")
	logger.info(f"Using split: {batch_split_name}")
	logger.info(f"Model: {model_name}")
	logger.info("Using fixed features: ['raw_fhr', 'baseline']")

	metadata_path, processed_data_dir = resolve_dataset_paths(
		args.data_root, processed_dirname, args.metadata, args.processed_dir)
	print(f'Loading metadata from {metadata_path}...')
	metadata_df = pd.read_excel(metadata_path, dtype={'record_id': str})
	validate_metadata_columns(metadata_df, {'record_id', 'set', 'label'})
	train_df = metadata_df[metadata_df['set'] == 'train']
	val_df = metadata_df[metadata_df['set'] == 'val']

	if train_df.empty or val_df.empty:
		raise ValueError('Training and validation sets must be non-empty')



	train_labels = train_df['label'].values
	if not np.isin(train_labels, [0, 1]).all():
		raise ValueError('Training labels must be binary')
	class_counts = np.bincount(train_labels.astype(np.int64), minlength=2)
	if (class_counts == 0).any() or set(val_df['label'].unique()) != {0, 1}:
		raise ValueError('Both train and validation splits must contain both classes')
	train_labels = train_labels.astype(np.int64)
	class_weights = 1.0 / class_counts
	sample_weights = class_weights[train_labels]

	logger.info(f"Class distribution - Class 0: {class_counts[0]}, Class 1: {class_counts[1]}")

	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

	config = {
		'evaluation_protocol': 'fixed_0_5_gmean',
		'training_protocol': 'joint_from_scratch' if args.skip_pretraining else 'baseline_pretraining_then_joint',
		'skip_pretraining': args.skip_pretraining,
		'ablation': 'NoEvidenceMIL',
		'baseline_auxiliary_enabled': True,
		'evidence_mil_enabled': False,
		'seed': args.seed,
		'torch_version': str(torch.__version__),
		'selection_metric': 'gmean',
		'scheduler_protocol': 'original_warmup_cosine',
		'pretrain_epochs': args.pretrain_epochs,
		'pretrain_patience': args.pretrain_patience,
		'pretrain_lr': args.pretrain_lr,
		'pretrain_output_dir': str(model_output_dir / 'pretraining'),
		'epochs': args.epochs,
		'batch_size': args.batch_size,
		'learning_rate': args.lr,
		'weight_decay': args.weight_decay,
		'patience': args.patience,
		'baseline_loss_weight': args.baseline_loss_weight,
		'baseline_smoothness_weight': args.baseline_smoothness_weight,
		'evidence_smoothness_weight': args.evidence_smoothness_weight,
		'use_amp': args.use_amp,
		'warmup_epochs': 5,
		'checkpoint_dir': str(model_output_dir / 'checkpoints'),
		'model_name': model_name,
		'features': ['raw_fhr', 'baseline'],
		'batch_split_name': batch_split_name,
		'base_channels': args.base_channels,
		'final_channels': args.final_channels,
		'dropout': args.dropout,
		'evidence_hidden': args.evidence_hidden,
		'evidence_temperature': args.evidence_temperature,
		'baseline_window': args.baseline_window,
		'deviation_window': args.deviation_window,
		'deviation_channels': 32,
		'detach_baseline': True,
		'baseline_source': 'predicted',
		'deviation_space': 'feature_and_directional_signal',
		'feature_deviation_channels': args.final_channels,
		'feature_reference_detached': True,
		'invalid_mask_source': 'nonpositive_raw_fhr_only',
	}

	model = ExplainableCTGClassifier(
		input_channels=1,
		num_classes=2,
		base_channels=args.base_channels,
		final_channels=args.final_channels,
		dropout=args.dropout,
		baseline_window=args.baseline_window,
		deviation_window=args.deviation_window,
		evidence_hidden=args.evidence_hidden,
		evidence_temperature=args.evidence_temperature,
		deviation_channels=config['deviation_channels'],
		detach_baseline=config['detach_baseline']
	).to(device)

	total_params = sum(p.numel() for p in model.parameters())
	trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
	logger.info(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")

	train_dataset = CTGDataset(train_df, processed_data_dir, feature_channels=['raw_fhr', 'baseline'])
	val_dataset = CTGDataset(val_df, processed_data_dir, feature_channels=['raw_fhr', 'baseline'])

	sampler = WeightedRandomSampler(
		weights=sample_weights,
		num_samples=len(sample_weights),
		replacement=True,
		generator=torch.Generator().manual_seed(args.seed)
	)

	train_loader = DataLoader(
		train_dataset,
		batch_size=config['batch_size'],
		sampler=sampler,
		num_workers=args.num_workers,
		collate_fn=variable_length_collate_fn,
		worker_init_fn=seed_worker,
		generator=torch.Generator().manual_seed(args.seed + 1),
	)

	val_loader = DataLoader(
		val_dataset,
		batch_size=config['batch_size'],
		shuffle=False,
		num_workers=args.num_workers,
		collate_fn=variable_length_collate_fn,
		worker_init_fn=seed_worker,
		generator=torch.Generator().manual_seed(args.seed + 1),
	)

	# Use identical joint-stage sampling seeds for both training protocols.
	if not args.skip_pretraining:
		config['pretrain_best_epoch'] = pretrain_baseline(
			model, train_loader, val_loader, config, device, logger
		)
	else:
		config['pretrain_best_epoch'] = None
	random.seed(args.seed + 2)
	np.random.seed(args.seed + 2)
	torch.manual_seed(args.seed + 2)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(args.seed + 2)
	sampler.generator.manual_seed(args.seed)
	train_loader.generator.manual_seed(args.seed + 1)
	val_loader.generator.manual_seed(args.seed + 1)
	config['stage'] = 'joint_finetuning'
	logger.info("Joint training with a fresh optimizer, scheduler and scaler")
	history = train(model, train_loader, val_loader, config, device, logger)

	np.savez(
		model_output_dir / 'history.npz',
		**{k: np.array(v) for k, v in history.items() if isinstance(v, list)}
	)

	best_epoch = int(np.argmax(history['val_gmean']))
	summary_df = pd.DataFrame([{
		'Model': model_name,
		'Batch': args.batch,
		'Split': batch_split_name,
		'Features': 'raw_fhr+baseline',
		'Best_Epoch': best_epoch + 1,
		'Selection_Metric': 'gmean',
		'Selection_Score': history['val_gmean'][best_epoch],
		'Threshold': 0.5,
		'Seed': args.seed,
		'Val_GMean': history['val_gmean'][best_epoch],
		'Val_Balanced_Accuracy': history['val_bal_acc'][best_epoch],
		'Val_AUPRC': history['val_auprc'][best_epoch],
		'Val_AUROC': history['val_auroc'][best_epoch],
		'Val_F1': history['val_f1'][best_epoch],
		'Val_Sens': history['val_sens'][best_epoch],
		'Val_Spec': history['val_spec'][best_epoch],
		'Val_Acc': history['val_acc'][best_epoch],
		'Baseline_Smooth_Weight': args.baseline_smoothness_weight,
		'Evidence_Smooth_Weight': args.evidence_smoothness_weight
	}])
	summary_df.to_csv(model_output_dir / 'summary.csv', index=False)

	with open(model_output_dir / 'summary.txt', 'w') as f:
		f.write("NoEvidenceMIL Joint Fine-tuning Summary\n")
		f.write("=" * 60 + "\n")
		f.write(f"Model: {model_name}\n")
		f.write(f"Batch split: {batch_split_name}\n")
		f.write("Features: raw_fhr+baseline\n")
		f.write(f"Baseline Smoothness Weight: {args.baseline_smoothness_weight}\n")
		f.write(f"Evidence Smoothness Weight: {args.evidence_smoothness_weight}\n")
		f.write("=" * 60 + "\n\n")
		f.write(summary_df.to_string(index=False))

	print("\n" + "=" * 70)
	print("NoEvidenceMIL Joint Fine-tuning Summary")
	print("=" * 70)
	print(summary_df)
	print("=" * 70)
	print(f"\nTraining completed. Results saved to {model_output_dir}")


if __name__ == "__main__":
	main()
