"""Preprocess selected CTG recordings using the batch-specific signal pipeline."""
import argparse
import os
import sys
import tempfile
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm

from data_loading.schema import validate_metadata_columns
from preprocessing.io.fetal_reader import read_fetal
from preprocessing.pipelines.validation import validate_npz
from preprocessing.signal.signal_quality import assess_signal_quality
from preprocessing.signal.artifact_correction import correct_artifacts, CorrectionMethod
from preprocessing.signal.fhr_baseline_optimized import analyse_baseline_optimized
from preprocessing.signal.baseline_variability import (
    compute_baseline_variability, get_baseline_variability_statistics,
    BaselineVariabilityConfig, classify_baseline_variability
)
from preprocessing.signal.variability import (
    compute_stv, compute_stv_overall, get_stv_statistics, STVConfig,
    compute_ltv, compute_ltv_overall, get_ltv_statistics, LTVConfig,
    classify_stv, ms_to_bpm
)
from preprocessing.signal.acc_detection_figo import (
    detect_accelerations_figo, AccelerationConfig, AccelerationCriterion
)
from preprocessing.signal.dec_detection_figo import (
    detect_decelerations_figo, DecelerationConfig, DecelerationCriterion
)
from preprocessing.signal.toco_denoise import denoise_toco
from preprocessing.signal.toco_baseline import estimate_baseline
from preprocessing.signal.uc_detection import (
    detect_uc, UcDetectionConfig, UcModel, contractions_to_binary
)

SAMPLE_RATE = 4.0  # Hz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw_dirs', type=Path, nargs='+', required=True,
                        help='Directories containing .fetal recordings, searched in the supplied order.')
    parser.add_argument('--metadata', required=True, help='Selected metadata workbook with fixed split assignments.')
    parser.add_argument('--output_dir', required=True, help='New directory for processed NPZ files.')
    args = parser.parse_args()
    for directory in args.raw_dirs:
        if not directory.is_dir():
            parser.error(f'Raw recording directory does not exist: {directory}')
    if Path(args.output_dir).exists():
        raise FileExistsError(f'Output directory already exists: {args.output_dir}')
    batches = ['CTG-H3']
    for batch_name in batches:
        print(f"\nProcessing {batch_name}...")
        meta_path = args.metadata
        
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Metadata file not found: {meta_path}")
            
        valid_df = pd.read_excel(meta_path, dtype={'record_id': str})
        validate_metadata_columns(valid_df, {'record_id', 'segment_start', 'segment_end', 'set', 'label'})
        duplicate_ids = valid_df['record_id'].duplicated(keep=False)
        
        output_dir = args.output_dir
        os.makedirs(output_dir, exist_ok=False)
        successful_indices = []
        

        for idx, row in tqdm(valid_df.iterrows(), total=len(valid_df), desc=f"Processing {batch_name}"):
            sample_name = row['record_id']
            temporary_path = None
            try:
                if (pd.isna(sample_name) or not sample_name.strip()
                        or sample_name in {'.', '..'} or '/' in sample_name
                        or '\\' in sample_name or duplicate_ids.loc[idx]):
                    raise ValueError('Missing, unsafe, or duplicate record ID')
                if row['set'] not in {'train', 'val', 'test'}:
                    raise ValueError('Invalid split assignment')
                points = np.asarray([row['segment_start'], row['segment_end']], dtype=float)
                if not np.isfinite(points).all() or not np.equal(points, np.floor(points)).all():
                    raise ValueError('Segment boundaries must be finite integers')
                start_point, end_point = map(int, points)
                if start_point < 0 or end_point <= start_point:
                    raise ValueError('Invalid segment interval')
                label_value = row['label']
                if label_value not in (0, 1):
                    raise ValueError('Classification label must be 0 or 1')
                label = int(label_value)
                fetal_path = next((directory / (sample_name + '.fetal')
                                   for directory in args.raw_dirs
                                   if (directory / (sample_name + '.fetal')).is_file()), None)
                if fetal_path is None:
                    raise FileNotFoundError('Recording file not found')
                fetal_data = read_fetal(fetal_path)
                if end_point > min(len(fetal_data.fhr), len(fetal_data.toco), len(fetal_data.fmp)):
                    raise ValueError('Segment extends beyond the recording')

                raw_fhr = fetal_data.fhr[start_point:end_point]
                raw_toco = fetal_data.toco[start_point:end_point]
                fmp = fetal_data.fmp[start_point:end_point]

                if len(raw_fhr) < 4800:
                    pad_len = 4800 - len(raw_fhr)
                    raw_fhr = np.pad(raw_fhr, (0, pad_len), 'constant', constant_values=0)
                if len(raw_toco) < 4800:
                    pad_len = 4800 - len(raw_toco)
                    raw_toco = np.pad(raw_toco, (0, pad_len), 'constant', constant_values=0)
                if len(fmp) < 4800:
                    pad_len = 4800 - len(fmp)
                    fmp = np.pad(fmp, (0, pad_len), 'constant', constant_values=0)

                if len(raw_fhr) > 4800:
                    center = len(raw_fhr) // 2
                    start = center - 2400
                    end = center + 2400
                    raw_fhr = raw_fhr[start:end]
                    raw_toco = raw_toco[start:end]
                    fmp = fmp[start:end]

                mask, quality_stats = assess_signal_quality(raw_fhr, sample_rate=SAMPLE_RATE)

                clean_fhr, correction_stats = correct_artifacts(raw_fhr, mask)
                
                baseline = analyse_baseline_optimized(clean_fhr, mask=mask)

                acc_config = AccelerationConfig(
                    sample_rate=int(SAMPLE_RATE),
                    criterion=AccelerationCriterion.RULE_15_15
                )
                accelerations, acc_binary = detect_accelerations_figo(
                    clean_fhr, baseline, mask, acc_config
                )

                dec_config = DecelerationConfig(
                    sample_rate=int(SAMPLE_RATE),
                    criterion=DecelerationCriterion.RULE_15_15
                )
                decelerations, dec_binary = detect_decelerations_figo(
                    clean_fhr, baseline, mask, uc_models=None, config=dec_config
                )

                bv_config = BaselineVariabilityConfig(
                    window_sec=60.0,
                    sampling_rate=4.0,
                    min_valid_ratio=0.5,
                    use_baseline_deviation=True,
                    smooth_output=True,
                    smooth_window_sec=15.0,
                    interpolate_invalid=True,
                )
                bv = compute_baseline_variability(
                    fhr=clean_fhr,
                    baseline=baseline,
                    acc_mask=acc_binary,
                    dec_mask=dec_binary,
                    quality_mask=mask,
                    config=bv_config,
                )

                stv = compute_stv(
                    fhr=clean_fhr,
                    acc_mask=acc_binary,
                    dec_mask=dec_binary,
                    quality_mask=mask,
                )

                ltv = compute_ltv(
                    fhr=clean_fhr,
                    acc_mask=acc_binary,
                    dec_mask=dec_binary,
                    quality_mask=mask,
                )

                denoise_result = denoise_toco(raw_toco)
                full_denoised_toco = denoise_result.signal.astype(np.float64)
                quality_mask = denoise_result.quality_mask
                
                baseline_result = estimate_baseline(full_denoised_toco, quality_mask=quality_mask)
                full_toco_baseline = baseline_result.baseline
                
                uc_config = UcDetectionConfig()
                uc_result = detect_uc(full_denoised_toco, full_toco_baseline, quality_mask, uc_config)
                full_ucs = uc_result.contractions
                full_uc_binary = contractions_to_binary(full_ucs, len(full_denoised_toco))

                try:
                    gestational_age = int(float(str(row['gestational_age']).split('+')[0]))
                except (KeyError, ValueError, TypeError):
                    print(f"  Warning: Invalid gestational age for {sample_name}, setting as -1")
                    gestational_age = int(-1)

                save_path = os.path.join(output_dir, f"{sample_name}.npz")
                
                with tempfile.NamedTemporaryFile(dir=output_dir, prefix=".record_", suffix=".npz", delete=False) as handle:
                    temporary_path = Path(handle.name)
                np.savez_compressed(
                    temporary_path,
                    raw_fhr=raw_fhr,
                    clean_fhr=clean_fhr,
                    fmp=fmp,
                    baseline=baseline,
                    acc=acc_binary,
                    dec=dec_binary,

                    bv=bv,
                    stv=stv,
                    ltv=ltv,

                    raw_toco=raw_toco,
                    clean_toco=full_denoised_toco,
                    baseline_toco=full_toco_baseline,
                    uc=full_uc_binary,
                    mask_toco=quality_mask,

                    gestational_age=gestational_age,
                
                    mask=mask,
                    label=label,
                )
                
                validate_npz(temporary_path, label)
                temporary_path.replace(save_path)
                successful_indices.append(idx)
            except Exception as e:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
                print(f"Error processing {sample_name}: {e}")

        updated_df = valid_df.loc[successful_indices].copy()
        expected = {f"{value}.npz" for value in updated_df['record_id']}
        actual = {path.name for path in Path(output_dir).glob('*.npz')}
        if actual != expected:
            raise RuntimeError('Processed metadata and NPZ files do not match')
        updated_meta_path = Path(output_dir) / 'processed_metadata.xlsx'
        updated_df.to_excel(updated_meta_path, index=False)
        print(f"Saved {len(updated_df)} successful records to: {updated_meta_path}")


if __name__ == "__main__":
    main()
