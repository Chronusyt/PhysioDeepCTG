"""Validate the standardized public metadata schema."""

ALLOWED_METADATA_COLUMNS = frozenset({
    'record_id', 'ward', 'segment_start', 'segment_end', 'label',
    'set', 'gestational_age', 'duration',
})


def validate_metadata_columns(frame, required):
    """Reject missing fields and extra columns before retaining metadata rows."""
    columns = set(frame.columns)
    missing = set(required) - columns
    extra = columns - ALLOWED_METADATA_COLUMNS
    if missing:
        raise ValueError(f'Missing metadata columns: {sorted(missing)}')
    if extra:
        raise ValueError('Metadata contains unsupported columns; use only the documented generic fields')
