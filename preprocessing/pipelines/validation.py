"""Validate saved model inputs before publishing a processed record."""
import numpy as np


def validate_npz(path, expected_label):
    """Read every archive member and validate required training arrays."""
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    for name in ('raw_fhr', 'baseline'):
        values = arrays[name]
        if values.shape != (4800,) or not np.isfinite(values).all():
            raise ValueError(f'Invalid {name}: expected 4800 finite samples')
    label = arrays['label']
    if label.shape != () or label.item() != expected_label:
        raise ValueError('Saved label does not match metadata')
