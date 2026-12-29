# PhysioDeepCTG

PhysioDeepCTG is a cardiotocography (CTG) classification framework that combines
baseline estimation, signal- and feature-level deviation modelling, and temporal
evidence aggregation. This repository provides preprocessing, model training,
ablation studies, classification evaluation, and cross-hospital validation.

## Installation

Tested with Python 3.10.20. Install the dependencies with a PyTorch build appropriate
for the local CPU or CUDA environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run commands from the repository root. Use `CUDA_VISIBLE_DEVICES` to select a GPU;
main-model and ablation training use the CPU when CUDA is unavailable.

## Repository structure

| Directory | Contents |
| --- | --- |
| `preprocessing/` | Recording readers, signal processing, normalization, and batch pipelines |
| `data_loading/` | PyTorch dataset implementation |
| `models/` | Main architecture, ablations, and checkpoint loading |
| `training/` | Main-model and ablation training |
| `evaluation/` | Classification metrics and paired statistical analysis |
| `experiments/` | Leave-one-hospital-out and BabyBeat experiments |
| `configs/` | Experiment configuration |
| `utils/` | Logging utilities |

## Data preparation

Provide metadata with standardized English field names and keep all data in an
external directory. Training and evaluation use these paths relative to `--data_root`.
The `--batch` values 1, 2, and 3 select CTG-H1, CTG-H2, and CTG-H3, respectively:

| Cohort | Metadata workbook | Processed recordings |
| --- | --- | --- |
| CTG-H1 | `CTG-H1/processed/processed_metadata.xlsx` | `CTG-H1/processed/` |
| CTG-H2 | `CTG-H2/processed/processed_metadata.xlsx` | `CTG-H2/processed/` |
| CTG-H3 | `CTG-H3/processed/processed_metadata.xlsx` | `CTG-H3/processed/` |

Source metadata requires `record_id` (text), `ward`, `segment_start`,
`segment_end`, and `label`. Batches 1 and 3 may also supply `gestational_age`.
Selection adds `set` (`train`, `val`, or `test`) and `duration`. Source labels
may be 0, 1, or 2; selection merges 1 and 2 into the positive class. Selected
and processed metadata use binary labels: normal (0) and suspicious/abnormal (1).
Only these columns are accepted. Use anonymous values for `ward` and `record_id`.

Each `<record-id>.npz` contains `raw_fhr`, `label`, and,
for baseline-supervised training, a same-length `baseline` target. Workbook and NPZ
labels must agree. Recordings are sampled at 4 Hz; 20 minutes corresponds to 4,800
samples. Model inputs use `(FHR - 135) / 85` normalization.

### Metadata selection

Select wards explicitly using their exact metadata values. The filters retain
20-minute segments, merge raw labels `1` and `2` into the positive class, and create
stratified 70/15/15 training/validation/test splits with seed 42.

```bash
python preprocessing/pipelines/filter_ctg_h1.py \
  --metadata /path/to/source.xlsx --wards "WARD_A" "WARD_B" \
  --output /path/to/CTG/CTG-H1/selected_metadata.xlsx
```

The `ward` column is filtered by the supplied `--wards` values. Segment
boundaries use `segment_start` and `segment_end` as start-inclusive, end-exclusive
sample indices. All three batch filters expect the same standardized input fields.
Use the corresponding `filter_ctg_h2.py` or `filter_ctg_h3.py` entry
point for other batches.
For an existing fixed split, skip metadata selection and pass its workbook directly
to preprocessing; the selection scripts create new splits.

### Signal preprocessing

```bash
python preprocessing/pipelines/preprocess_ctg_h1.py \
  --raw_dirs /path/to/recordings /path/to/additional_recordings \
  --metadata /path/to/CTG/CTG-H1/selected_metadata.xlsx \
  --output_dir /path/to/CTG/CTG-H1/processed
```

`--raw_dirs` specifies directories containing `<record-id>.fetal` files, searched in
order. Pipelines perform quality assessment, artifact correction, baseline estimation,
and auxiliary signal processing. Short segments are zero-padded and longer segments
centrally cropped to 4,800 samples. Batch 1 and 3 may use `gestational_age`;
an unavailable or invalid value is written as -1 to the NPZ archive. Use the
matching batch entry point and processed directory from the table above. The
output directory must not already exist.

Each pipeline writes `processed_metadata.xlsx` inside the output directory and leaves
the input workbook unchanged. Only records with successfully saved and validated NPZ
files are included, preserving their original rows, order, and `set` assignments.
Missing files, failed processing, invalid intervals or labels, and missing or duplicate
record IDs are excluded. Intervals must use finite integer boundaries within the
recording. Saved `raw_fhr` and `baseline` arrays must contain 4,800 finite samples.
Review the processing messages and retained sample counts before training.

Main-model training, ablation training, and classification evaluation read this processed
workbook by default. Use `--processed_dir` and `--metadata` to supply explicit paths
for other prepared datasets. These entry points select existing `set` values without
repartitioning records. The default LOHO configuration uses the same processed workbooks.

## Training and ablations

```bash
python training/train.py \
  --data_root /path/to/CTG --batch 1 --seed 42 --pretrain \
  --output_dir /path/to/runs
```

`--pretrain` enables baseline pretraining before joint training; the default is direct
joint training. Defaults include AdamW, learning rate `1e-4`, weight decay `0.01`,
batch size 256, linear warmup followed by cosine decay, and early-stopping patience 50.
Pretraining selects the lowest validation baseline loss; joint training selects the
highest validation G-Mean at threshold 0.5. Repeated experiments use seeds 42, 43, and 44.

| Ablation | Modification |
| --- | --- |
| `NoFeatureDeviation` | Remove the feature deviation branch |
| `NoSignalDeviation` | Remove the signal deviation branch |
| `NoDualDeviation` | Remove both deviation branches; retain baseline supervision |
| `NoBaseline` | Remove baseline estimation and both deviation branches |
| `NoEvidenceMIL` | Replace evidence aggregation with pooling and an MLP |
| `Backbone` | Retain the CNN encoder, pooling, and an MLP |

Use `training/ablations/train_<Model>.py` with the same data and training arguments.
Baseline pretraining is available for the four ablations retaining a baseline branch;
use direct training for `NoBaseline` and `Backbone`. Checkpoints, configurations, and
numerical training histories are saved under `--output_dir`.

## Classification evaluation

```bash
python evaluation/evaluate.py \
  --checkpoint /path/to/best_model.pt --data_root /path/to/CTG \
  --batch 1 --batch_size 256 --output_dir /path/to/evaluation
```

Classification uses `p(positive) > 0.5`. Outputs include accuracy, precision,
sensitivity, specificity, balanced accuracy, F1, G-Mean, AUROC, AUPRC (average
precision), and confusion counts. Reports are saved as JSON and text, alongside
`predictions_batchN.csv`. Preserve evaluation batch size and record order for
variable-length inputs.

## Additional experiments

### Leave-one-hospital-out validation

```bash
python experiments/loho/train.py --data-root /path/to/CTG \
  --external all --seeds 42 43 44 --device cuda:0
python experiments/loho/summarize.py --run-dir experiments/loho/outputs/formal_all
```

Parameters are defined in `configs/loho.json`. Two source hospitals provide training
and validation records; the held-out hospital provides test records. Joint checkpoint
selection uses mean source-validation G-Mean. Summaries report mean and sample SD
across three seeds. The protocol assumes independent records from distinct patients.

### REFM (BabyBeat)

The REFM dataset is distributed as BabyBeat_dataset in the
[official NeuroFetalNet repository](https://github.com/BlackThompson/NeuroFetalNet).

```bash
python experiments/babybeat/train.py \
  --train_file /path/to/REFM/train.ts --test_file /path/to/REFM/test.ts \
  --cache_dir /path/to/cache \
  --output_dir /path/to/runs --seed 42 --device cuda:0

python experiments/babybeat/evaluate.py \
  --train_file /path/to/REFM/train.ts --test_file /path/to/REFM/test.ts \
  --manifest /path/to/checkpoints.csv \
  --output_dir /path/to/external_results --device cuda:0
```

Supply the original REFM TRAIN and TEST files explicitly; their paths may have
any names. Training uses an 8,424/936 split of the original training set (seed
2024), followed by evaluation on the 1,040-record test set.

The separate external evaluation uses hospital-trained models on BabyBeat TRAIN+TEST.
Its manifest lists nine checkpoints (batches 1–3 × seeds 42–44), with columns `batch`,
`seed`, `checkpoint`, `checkpoint_sha256`, `classification_report`, and
`classification_report_sha256`. Supply absolute paths. Keep these two protocols separate.

### Paired statistical analysis

```bash
python evaluation/statistics/run_analysis.py \
  --predictions /path/to/paired_predictions.csv --output_dir /path/to/statistics
```

Input columns are `dataset`, `model`, `seed`, `record_id`, `y_true`, and `y_prob`.
Use dataset names `CTG-H1`–`CTG-H3`, the main model and selected ablations, and seeds
42–44 with matching record IDs and labels. Each class requires at least two independent
records. Optional `patient_id` values must be complete and unique per record.

Analysis uses paired DeLong tests for AUROC, 10,000 class-stratified paired bootstrap
replicates for G-Mean and AUPRC, and Holm adjustment within each dataset, analysis mode,
experiment group, and metric. Confidence intervals are unadjusted. Per-seed results
are reported separately from `mean_42_43_44`, which averages probabilities before
computing metrics and therefore represents an ensemble analysis.

All command-line entry points provide `--help` for their available arguments.
