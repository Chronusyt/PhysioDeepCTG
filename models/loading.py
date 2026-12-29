"""Reconstruct supported CTG models from explicit checkpoint configuration."""

import importlib
import inspect
from pathlib import Path

import numpy as np
import torch

ABLATIONS = {
    'NoFeatureDeviation', 'NoSignalDeviation', 'NoBaseline',
    'NoEvidenceMIL', 'Backbone', 'NoDualDeviation'
}


def create_model_from_checkpoint(checkpoint):
    """Use a bounded registry and load weights strictly; never infer from score."""
    config = checkpoint.get('config', {})
    name = config.get('model_name')
    if name in ABLATIONS and config.get('ablation') == name:
        module = 'models.ablations.' + name
    elif name == 'ExplainableCTGClassifier':
        module = 'models.' + name
    else:
        raise ValueError(f'Unsupported or ambiguous checkpoint model: {name!r}')
    constructor = importlib.import_module(module).ExplainableCTGClassifier
    parameters = inspect.signature(constructor).parameters
    kwargs = {key: config[key] for key in parameters if key in config}
    kwargs.update(input_channels=1, num_classes=2)
    model = constructor(**kwargs)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return model


def load_model(checkpoint_path, device):
    """Read a weights-only checkpoint and return the configured evaluation model."""
    # Allow NumPy metric scalars stored in checkpoints.
    safe_numpy = [np.dtype, np.core.multiarray.scalar,
                  type(np.dtype('float64')), type(np.dtype('int64'))]
    with torch.serialization.safe_globals(safe_numpy):
        checkpoint = torch.load(Path(checkpoint_path), map_location='cpu', weights_only=True)
    model = create_model_from_checkpoint(checkpoint).to(device).eval()
    return model, checkpoint
