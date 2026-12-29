"""Resolve processed recordings and their successful-record metadata."""
from pathlib import Path


def cohort_paths(batch: int) -> tuple[str, str]:
    """Return an anonymous cohort label and its default processed directory."""
    if batch not in (1, 2, 3):
        raise ValueError(f'Unsupported cohort: {batch}')
    cohort = f'CTG-H{batch}'
    return cohort, str(Path(cohort) / 'processed')


def resolve_dataset_paths(data_root, processed_dirname, metadata=None, processed_dir=None):
    """Use processed metadata by default; explicit paths override defaults."""
    directory = Path(processed_dir) if processed_dir else Path(data_root) / processed_dirname
    workbook = Path(metadata) if metadata else directory / 'processed_metadata.xlsx'
    if not directory.is_dir():
        raise FileNotFoundError(f'Processed directory not found: {directory}')
    if not workbook.is_file():
        raise FileNotFoundError(f'Metadata workbook not found: {workbook}')
    return workbook, directory
