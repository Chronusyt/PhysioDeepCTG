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
    batch2_df = pd.read_excel(args.metadata, dtype={'record_id': str})
    validate_metadata_columns(batch2_df, {'record_id', 'ward', 'segment_start', 'segment_end', 'label'})
    batch2_select = batch2_df[batch2_df['ward'].isin(args.wards)].copy()
    label_col = 'label'
    batch2_select = batch2_select[batch2_select[label_col].isin([0, 1, 2])]
    batch2_select[label_col] = batch2_select[label_col].replace(2, 1)
    batch2_select['duration'] = batch2_select['segment_end'] - batch2_select['segment_start']

    batch2_valid = batch2_select[
        (batch2_select['duration'] == 20 * 60 * 4) 
    ].copy()

    print(len(batch2_valid))

    print('Label counts:', batch2_valid[label_col].value_counts().to_dict())


    train_ratio = 0.7
    val_ratio = 0.15
    test_ratio = 0.15

    train_df, temp_df = train_test_split(
        batch2_valid, 
        test_size=(1 - train_ratio), 
        stratify=batch2_valid[label_col], 
        random_state=42
    )

    relative_val_ratio = val_ratio / (val_ratio + test_ratio)

    val_df, test_df = train_test_split(
        temp_df, 
        test_size=(1 - relative_val_ratio), 
        stratify=temp_df[label_col], 
        random_state=42
    )

    batch2_valid['set'] = 'test' # Default to test
    batch2_valid.loc[train_df.index, 'set'] = 'train'
    batch2_valid.loc[val_df.index, 'set'] = 'val'

    batch2_valid.to_excel(args.output, index=False)


if __name__ == "__main__":
    main()
