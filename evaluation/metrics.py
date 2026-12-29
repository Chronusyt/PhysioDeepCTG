from typing import Dict

import numpy as np
import torch


def binary_ranking_metrics(labels, scores) -> Dict[str, float]:
	"""Compute AUROC and non-interpolated AUPRC for binary labels."""
	labels = np.asarray(labels, dtype=np.int64).reshape(-1)
	scores = np.asarray(scores, dtype=np.float64).reshape(-1)

	if labels.size != scores.size:
		raise ValueError("labels and scores must have the same number of elements")
	if labels.size == 0:
		return {'auroc': float('nan'), 'auprc': float('nan')}
	if not np.all(np.isin(labels, [0, 1])):
		raise ValueError("binary ranking metrics require labels in {0, 1}")
	if not np.all(np.isfinite(scores)):
		raise ValueError("scores must be finite")

	num_positive = int(labels.sum())
	num_negative = int(labels.size - num_positive)
	if num_positive == 0 or num_negative == 0:
		return {'auroc': float('nan'), 'auprc': float('nan')}

	# Group tied scores so results do not depend on sample ordering.
	order = np.argsort(-scores, kind='mergesort')
	sorted_scores = scores[order]
	sorted_labels = labels[order]
	group_end = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
	group_indices = np.flatnonzero(group_end)
	cumulative_tp = np.cumsum(sorted_labels)[group_indices]
	cumulative_count = group_indices + 1
	cumulative_fp = cumulative_count - cumulative_tp

	tpr = cumulative_tp / num_positive
	fpr = cumulative_fp / num_negative
	tpr_with_origin = np.r_[0.0, tpr]
	fpr_with_origin = np.r_[0.0, fpr]
	auroc = float(np.sum(
		np.diff(fpr_with_origin)
		* (tpr_with_origin[:-1] + tpr_with_origin[1:])
		/ 2.0
	))

	precision = cumulative_tp / cumulative_count
	recall = tpr
	auprc = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
	return {'auroc': auroc, 'auprc': auprc}


def smoothness_term(pred: torch.Tensor) -> torch.Tensor:
	"""L1 on first derivative to discourage rapid changes."""
	# For evidence that may be [B, L, C], transpose to [B, C, L]
	if pred.dim() == 3 and pred.shape[1] > pred.shape[2]:
		pred = pred.transpose(1, 2)
	diff = pred[:, :, 1:] - pred[:, :, :-1]
	return torch.mean(torch.abs(diff))


class MetricsTracker:
	"""Track and compute training/validation metrics for binary classification."""

	def __init__(self):
		self.reset()

	def reset(self):
		self.loss_sum = 0.0
		self.correct = 0
		self.total = 0
		self.tp = 0
		self.fp = 0
		self.fn = 0
		self.tn = 0
		self.all_labels = []
		self.all_probs = []

	def update(
		self,
		loss: float,
		preds: torch.Tensor,
		labels: torch.Tensor,
		probs: torch.Tensor = None
	):
		batch_size = labels.size(0)
		self.loss_sum += loss * batch_size
		self.total += batch_size
		self.correct += (preds == labels).sum().item()

		self.tp += ((preds == 1) & (labels == 1)).sum().item()
		self.fp += ((preds == 1) & (labels == 0)).sum().item()
		self.fn += ((preds == 0) & (labels == 1)).sum().item()
		self.tn += ((preds == 0) & (labels == 0)).sum().item()
		self.all_labels.extend(labels.detach().cpu().reshape(-1).tolist())
		if probs is not None:
			self.all_probs.extend(probs.detach().cpu().reshape(-1).tolist())

	def compute(self) -> Dict[str, float]:
		metrics = {
			'loss': self.loss_sum / max(self.total, 1),
			'accuracy': self.correct / max(self.total, 1),
		}

		precision = self.tp / max(self.tp + self.fp, 1)
		recall = self.tp / max(self.tp + self.fn, 1)
		f1 = 2 * precision * recall / max(precision + recall, 1e-8)

		metrics['precision'] = precision
		metrics['recall'] = recall
		metrics['sensitivity'] = recall
		metrics['f1'] = f1
		metrics['specificity'] = self.tn / max(self.tn + self.fp, 1)
		metrics['balanced_accuracy'] = (
			metrics['sensitivity'] + metrics['specificity']
		) / 2.0
		metrics['gmean'] = float(np.sqrt(
			metrics['sensitivity'] * metrics['specificity']
		))
		if len(self.all_probs) == len(self.all_labels):
			metrics.update(binary_ranking_metrics(self.all_labels, self.all_probs))
		else:
			metrics.update({'auroc': float('nan'), 'auprc': float('nan')})
		return metrics


class EarlyStopping:
	"""Early stopping based on monitored score."""

	def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = 'max'):
		self.patience = patience
		self.min_delta = min_delta
		self.mode = mode
		self.counter = 0
		self.best_score = None
		self.early_stop = False

	def __call__(self, score: float) -> bool:
		if self.best_score is None:
			self.best_score = score
			return True

		if self.mode == 'min':
			improved = score < self.best_score - self.min_delta
		else:
			improved = score > self.best_score + self.min_delta

		if improved:
			self.best_score = score
			self.counter = 0
			return True

		self.counter += 1
		if self.counter >= self.patience:
			self.early_stop = True
		return False
