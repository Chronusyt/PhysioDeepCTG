"""Select records and create stratified train, validation, and test splits."""
import argparse
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_loading.schema import validate_metadata_columns
from sklearn.model_selection import train_test_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', type=Path, required=True, help='Source metadata workbook.')
    parser.add_argument('--wards', nargs='+', required=True, help='Exact ward values to retain from the metadata.')
    parser.add_argument('--output', required=True, help='Path for the selected metadata workbook.')
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError(f'Output already exists: {args.output}')
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    batch3_df = pd.read_excel(args.metadata, dtype={'record_id': str})
    validate_metadata_columns(batch3_df, {'record_id', 'ward', 'segment_start', 'segment_end', 'label'})
    batch3_select = batch3_df[batch3_df['ward'].isin(args.wards)].copy()
    label_col = 'label'
    batch3_select = batch3_select[batch3_select[label_col].isin([0, 1, 2])]
    batch3_select[label_col] = batch3_select[label_col].replace(2, 1)

    batch3_select['duration'] = batch3_select['segment_end'] - batch3_select['segment_start']


    batch3_valid = batch3_select[batch3_select['duration'] == 20 * 60 * 4].copy()

    print('Label counts:', batch3_valid[label_col].value_counts().to_dict())

    train_ratio = 0.7
    val_ratio = 0.15
    test_ratio = 0.15

    train_df, temp_df = train_test_split(
        batch3_valid, 
        test_size=(1 - train_ratio), 
        stratify=batch3_valid[label_col], 
        random_state=42
    )

    relative_val_ratio = val_ratio / (val_ratio + test_ratio)

    val_df, test_df = train_test_split(
        temp_df, 
        test_size=(1 - relative_val_ratio), 
        stratify=temp_df[label_col], 
        random_state=42
    )

    batch3_valid['set'] = 'test' # Default to test
    batch3_valid.loc[train_df.index, 'set'] = 'train'
    batch3_valid.loc[val_df.index, 'set'] = 'val'

    batch3_valid.to_excel(args.output, index=False)


if __name__ == "__main__":
    main()
