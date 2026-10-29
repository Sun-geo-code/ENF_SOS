# XGBoost training for forest-age differences in spring phenology

This directory contains a standalone implementation of the 30-, 40- and
50-day preseason XGBoost models for evergreen needleleaf forests (IGBP = 1)
at 30–90°N during 2001–2024. All twelve original forest-age categories are
fitted jointly. The three broad age groups are used only to summarize results.

## Quick start

Use Python 3.10 and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

In `train_xgboost.py`, replace these **two directory placeholders**:

```python
input_path: str = r'path'       # Directory containing the four NetCDF files.
model_save_path: str = r'path'  # Separate directory for model outputs.
```

Then run `train_xgboost.py` directly, including from PyCharm, or use:

```bash
python train_xgboost.py
```

The default run fits the 30-, 40- and 50-day models in that order. CUDA is the
default device. On a machine without a compatible NVIDIA GPU, use:

```bash
python train_xgboost.py --device cpu
```

The same paths can be supplied without editing the script:

```bash
python train_xgboost.py --input-path "path" --output-path "path" --device cuda
```

## Training and validation protocol

| Setting | Default used for the manuscript workflow |
| --- | --- |
| Model windows | Separate 30-, 40- and 50-day models |
| Algorithm | XGBoost regression; squared-error objective; histogram trees; categorical age |
| Spatial blocks | 500 × 500 km, EPSG:6933 equal-area projection |
| Held-out blocks | Approximately 20% of occupied blocks, selected with a seeded permutation |
| External spatial buffer | Exclude candidate development cells less than 100 km from the nearest eligible held-out cell centre; haversine distance |
| Development period | 2001–2018 in development cells |
| Temporal gap | 2019 |
| Test period | 2020–2024 in held-out cells |
| Hyperparameter search | 100 Optuna TPE trials per model; mean validation RMSE minimized |
| Inner validation | Five spatial holdout folds with expanding temporal training periods |
| Inner separation | A 100-km spatial buffer and one full calendar year between training and validation |
| Maximum boosting rounds | 5,000 |
| Early stopping | 100 rounds without validation RMSE improvement |
| Final boosting rounds | Median of the best boosting-round counts across all five folds of the selected trial |
| Final fit | All development observations, using the selected parameters and final round count |
| Test evaluation | RMSE, MAE, mean bias (predicted minus observed) and R² = 1 − SSE/SST |
| Random seed | 20261013 |

The temporal component of the five validation folds is:

| Fold | Training years | Gap year | Validation years |
| --- | --- | --- | --- |
| 1 | 2001–2002 | 2003 | 2004–2006 |
| 2 | 2001–2005 | 2006 | 2007–2009 |
| 3 | 2001–2008 | 2009 | 2010–2012 |
| 4 | 2001–2011 | 2012 | 2013–2015 |
| 5 | 2001–2014 | 2015 | 2016–2018 |

Each fold also holds out its own spatial blocks. Training excludes those
blocks and cells within 100 km of their validation cells. Test observations
are not used to select hyperparameters or the final number of rounds.

The Optuna search space is unchanged from the original implementation:

| Parameter | Range | Sampling |
| --- | --- | --- |
| `learning_rate` | 0.01–0.15 | Logarithmic |
| `max_depth` | 3–10 | Integer |
| `min_child_weight` | 1–100 | Logarithmic |
| `subsample` | 0.6–1.0 | Uniform |
| `colsample_bytree` | 0.6–1.0 | Uniform |
| `reg_alpha` | 0.0001–10 | Logarithmic |
| `reg_lambda` | 0.01–100 | Logarithmic |
| `gamma` | 0–5 | Uniform |

The original median-pruning strategy is retained: pruning can start after
10 startup trials, with one warm-up step, using comparable completed folds.
The selected trial always contains results for all folds. `max_bin = 256`.
By default, the CUDA execution engine can run up to two smaller folds on CPU
while processing the remaining folds on GPU. The final fit uses the configured
device. Fold devices and software versions are recorded in metadata. Hardware
and library differences can change fitted values; CPU runs should not be
expected to reproduce CUDA models bit for bit.

With the original processed data, the reference split contains 159 occupied
blocks, of which 32 are held out, 1,324,428 development observations from
73,901 cells, and 110,785 test observations from 22,315 cells. These values
are reference checks, not hard-coded sample restrictions.

The reference-calendar construction includes held-out phenology from the
full study period. Model fitting is separated in space and time, but the
calendar preprocessing is not independent of held-out outcomes. This is a
retrospective analysis of conditional associations.

## Outputs

```text
path/
    model_comparison.csv
    spatial_pixel_manifest.csv.gz
    SOS_30d/spatiotemporal/
        model.json
        feature_schema.json
        model_metadata.json
        independent_test_predictions.csv.gz
        test_metrics.csv
        cv_metrics.csv
    SOS_40d/spatiotemporal/  # Same six files
    SOS_50d/spatiotemporal/  # Same six files
```

`test_metrics.csv` contains the overall four evaluation metrics and additional
summaries by year, original age category, broad age group and spatial block.
The within-pixel anomaly row is an auxiliary diagnostic. It does not replace
the overall test metrics. `model_metadata.json` records the configuration,
selected hyperparameters, fold definitions, data signatures, sample-row
hashes, source fingerprint and output checksums. Reloaded model predictions
are checked against the fitted model with absolute tolerance 10⁻⁶.

Completed windows are reused only when configuration/data signatures and
saved output checksums match. Different configurations require a different
output directory. Temporary sample caches and training intermediates are
cleaned automatically.

To load a model, keep `sos_model_io.py` available and run:

```python
from sos_model_io import load_sos_model

model = load_sos_model('path/SOS_30d/spatiotemporal')
# features is a pandas DataFrame using the stored variable names and units.
predicted_sos = model.predict(features)
```

## Verification commands

Check full-data eligibility and partitions without fitting models:

```bash
python train_xgboost.py --input-path "path" --audit-only
```

Run a small real-data training check with temporary outputs. This uses at
most 1,500 pixels, two trials, two folds, 40 rounds and five-round early
stopping on CPU, and is not the manuscript analysis:

```bash
python train_xgboost.py --input-path "path" --smoke
```

Run the included synthetic-data tests, including three-window training,
model save/reload, common-sample masking, spatial/temporal separation and
resuming completed outputs:

```bash
python -m pip install pytest==8.1.1
python -m pytest tests -q
```

`train_xgboost.py` imports only the three helper modules in this directory
and the packages listed in `requirements.txt`. No other project directories
or existing fitted models are needed. The original training files, data and
saved models are not modified by assembling this public code directory.
