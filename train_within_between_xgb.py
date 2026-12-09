# -*- coding: utf-8 -*-
"""Method 1: Within-between decomposed XGBoost training for evergreen needleleaf
forest (IGBP = 1) spring phenology (30-, 40-, and 50-day preseason windows).

Key design:
1. Target variable: within-pixel interannual SOS anomaly (Delta_SOS_it = SOS_it - mean_SOS_i),
   eliminating calendar-alignment target leakage in solar radiation.
2. Predictors (15 features): 6 within-pixel interannual climatic anomalies (d_*),
   6 pixel multi-year climatic means (mean_*), soil clay (T_CLAY), soil sand (T_SAND),
   and 12-class categorical forest age (forest_age_class).
3. Validation protocol: 500-km equal-area (EPSG:6933) spatial blocks (~20% held out),
   100-km haversine spatial buffer around test cells, 2019 temporal gap, and 5-fold
   expanding-window spatiotemporal cross-validation (2001-2018 dev, 2020-2024 test).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import argparse
import gc
import hashlib
import logging
import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from data_utils import (
    DYNAMIC_VARS,
    NODATA_VALUES,
    WITHIN_BETWEEN_FEATURES,
    age_comparison_group,
    build_spatial_plan,
    compute_pixel_anom_and_mean,
    file_hash,
    load_ndvi_samples,
    regression_metrics,
    write_json,
)
from sos_model_io import load_sos_model, prepare_features

VERSION = '1.0.0'
IGBP_CODE = 1
LOG = logging.getLogger('Method1_WithinBetween')


@dataclass(frozen=True)
class Method1Config:
    """Configuration for the 15-predictor within-between XGBoost pipeline."""

    input_path: str = r'path'   # Directory containing the four input NetCDF files.
    output_path: str = r'path'  # Separate output directory for Method 1 models and metrics.
    all_mask_windows: tuple[int, ...] = (30, 40, 50, 60)
    train_windows: tuple[int, ...] = (30, 40, 50)
    age_reference_year: int = 2020
    minimum_reference_valid_years: int = 5
    analysis_start_year: int = 2001
    block_size_km: float = 500.0
    buffer_km: float = 100.0
    test_block_fraction: float = 0.20
    temporal_test_start_year: int = 2020
    temporal_gap_years: int = 1
    inner_temporal_gap_years: int = 1
    n_folds: int = 5
    seed: int = 20261013
    device: str = 'cuda'
    n_jobs: int = max(1, min(8, (os.cpu_count() or 2) - 1))
    max_boost_rounds: int = 3000
    early_stopping_rounds: int = 80
    learning_rate: float = 0.03
    max_depth: int = 7
    min_child_weight: float = 10.0
    subsample: float = 0.75
    colsample_bytree: float = 0.75
    reg_alpha: float = 0.5
    reg_lambda: float = 5.0
    gamma: float = 1.0
    prediction_batch_rows: int = 100000


def build_protocol_masks(pixel, year, test_pix, dev_pix, fold_pix, val_dists, cfg: Method1Config):
    """Construct development, held-out test, and 5 expanding-window CV fold masks."""
    dev_mask = (
        (year >= cfg.analysis_start_year)
        & (year < cfg.temporal_test_start_year - cfg.temporal_gap_years)
        & dev_pix[pixel]
    )
    test_mask = (year >= cfg.temporal_test_start_year) & test_pix[pixel]
    dev_years = np.sort(np.unique(year[dev_mask]))
    groups = np.array_split(dev_years[cfg.inner_temporal_gap_years + 2:], cfg.n_folds)
    folds, desc = [], []
    for k, val_yrs in enumerate(groups):
        tr_yrs = dev_years[dev_years < int(val_yrs.min()) - cfg.inner_temporal_gap_years]
        tr = dev_mask & (fold_pix[pixel] != k) & (val_dists[k][pixel] >= cfg.buffer_km) & np.isin(year, tr_yrs)
        va = dev_mask & (fold_pix[pixel] == k) & np.isin(year, val_yrs)
        ti, vi = np.flatnonzero(tr), np.flatnonzero(va)
        folds.append((ti, vi))
        desc.append({
            'fold': k,
            'n_train': int(len(ti)),
            'n_validation': int(len(vi)),
            'train_years': tr_yrs.tolist(),
            'validation_years': val_yrs.tolist(),
        })
    return np.flatnonzero(dev_mask), np.flatnonzero(test_mask), folds, desc


def build_schema(age_labels: list[str], window: int, cfg: Method1Config) -> dict:
    """Create feature_schema.json dictionary for the 15-predictor within-between model."""
    base_units = {
        't2m': 'K', 'sm_0_28': 'm3 m-3', 'vpd': 'kPa',
        'swdown': 'W m-2', 'Ptotal': 'mm d-1', 'rainfall_frequency': '%',
    }
    units = {}
    for col, unit in base_units.items():
        units[f'd_{col}'] = f'{unit} (within-pixel interannual anomaly)'
        units[f'mean_{col}'] = f'{unit} (pixel multi-year mean)'
    units.update({'T_CLAY': '%', 'T_SAND': '%', 'forest_age_class': 'category, not age in years'})
    return {
        'feature_names': WITHIN_BETWEEN_FEATURES,
        'categories': {'forest_age_class': list(range(1, 13))},
        'age_class_labels': dict(zip(map(str, range(1, 13)), age_labels)),
        'forest_type': 'Evergreen needleleaf forest',
        'igbp_code': IGBP_CODE,
        'window_days': window,
        'protocol': 'spatiotemporal_within_between',
        'age_reference_year': cfg.age_reference_year,
        'units': units,
        'nodata_values': list(NODATA_VALUES),
        'target': 'delta_SOS',
        'target_units': 'days (within-pixel interannual anomaly)',
    }


def _validate_paths(input_path: str, output_path: str) -> None:
    if input_path == 'path' or output_path == 'path':
        raise ValueError(
            'Replace the "path" placeholders in Method1Config or pass --input-path and --output-path.'
        )


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-path', default=Method1Config.input_path, help='Directory containing input NetCDF files.')
    parser.add_argument('--output-path', default=Method1Config.output_path, help='Directory for saved models and metrics.')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default=Method1Config.device)
    parser.add_argument('--windows', type=int, nargs='+', default=list(Method1Config.train_windows),
                        help='Preseason windows (days) to train.')
    args = parser.parse_args(argv)

    _validate_paths(args.input_path, args.output_path)
    cfg = Method1Config(
        input_path=args.input_path,
        output_path=args.output_path,
        device=args.device,
        train_windows=tuple(args.windows),
    )
    root = Path(cfg.output_path)
    root.mkdir(parents=True, exist_ok=True)

    features, target, pixel, year, pixels, age_labels = load_ndvi_samples(
        cfg.input_path,
        all_mask_windows=cfg.all_mask_windows,
        age_reference_year=cfg.age_reference_year,
        minimum_reference_valid_years=cfg.minimum_reference_valid_years,
        analysis_start_year=cfg.analysis_start_year,
        include_static_in_features=True,
    )
    full_pixels, test_pix, dev_pix, fold_pix, val_dists = build_spatial_plan(
        pixels, root,
        block_size_km=cfg.block_size_km,
        buffer_km=cfg.buffer_km,
        test_block_fraction=cfg.test_block_fraction,
        n_folds=cfg.n_folds,
        seed=cfg.seed,
        compute_fold_distances=True,
    )
    dev, test, folds, fold_desc = build_protocol_masks(pixel, year, test_pix, dev_pix, fold_pix, val_dists, cfg)

    dev_pid = pixel[dev]
    test_pid = pixel[test]
    dev_pos = pd.Series(np.arange(len(dev)), index=dev)
    pix_info = full_pixels.set_index('pixel_index')

    xgb_params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'tree_method': 'hist',
        'enable_categorical': True,
        'device': cfg.device,
        'n_jobs': cfg.n_jobs,
        'random_state': cfg.seed,
        'max_bin': 256,
        'learning_rate': cfg.learning_rate,
        'max_depth': cfg.max_depth,
        'min_child_weight': cfg.min_child_weight,
        'subsample': cfg.subsample,
        'colsample_bytree': cfg.colsample_bytree,
        'reg_alpha': cfg.reg_alpha,
        'reg_lambda': cfg.reg_lambda,
        'gamma': cfg.gamma,
    }

    comparisons = []
    for window in cfg.train_windows:
        t_w = time.time()
        wi = cfg.all_mask_windows.index(window)
        out_dir = root / f'SOS_{window}d'
        out_dir.mkdir(parents=True, exist_ok=True)
        schema = build_schema(age_labels, window, cfg)
        write_json(out_dir / 'feature_schema.json', schema)

        X_dev_raw = features[dev, wi, :]
        y_dev_raw = target[dev]
        X_test_raw = features[test, wi, :]
        y_test_raw = target[test]

        y_dev_anom, d_dev_anom, d_dev_mean = compute_pixel_anom_and_mean(
            X_dev_raw[:, :len(DYNAMIC_VARS)], y_dev_raw, dev_pid
        )
        y_test_anom, d_test_anom, d_test_mean = compute_pixel_anom_and_mean(
            X_test_raw[:, :len(DYNAMIC_VARS)], y_test_raw, test_pid
        )

        df_dev = prepare_features(
            pd.DataFrame(np.hstack([d_dev_anom, d_dev_mean, X_dev_raw[:, len(DYNAMIC_VARS):]]),
                         columns=WITHIN_BETWEEN_FEATURES),
            schema,
        )
        df_test = prepare_features(
            pd.DataFrame(np.hstack([d_test_anom, d_test_mean, X_test_raw[:, len(DYNAMIC_VARS):]]),
                         columns=WITHIN_BETWEEN_FEATURES),
            schema,
        )

        cv_rows, best_rounds_list = [], []
        for k, (ti_g, vi_g) in enumerate(folds):
            ti, vi = dev_pos.loc[ti_g].to_numpy(), dev_pos.loc[vi_g].to_numpy()
            m_cv = xgb.XGBRegressor(
                **xgb_params,
                n_estimators=cfg.max_boost_rounds,
                early_stopping_rounds=cfg.early_stopping_rounds,
            )
            m_cv.fit(df_dev.iloc[ti], y_dev_anom[ti], eval_set=[(df_dev.iloc[vi], y_dev_anom[vi])], verbose=False)
            bi = int(m_cv.best_iteration) + 1
            mv = regression_metrics(y_dev_anom[vi], m_cv.predict(df_dev.iloc[vi]))
            best_rounds_list.append(bi)
            cv_rows.append({'fold': k, 'best_rounds': bi, **mv})
            LOG.info('[Method1 %sd] Fold %d: rounds=%d, val_RMSE=%.3f d, val_R2=%.4f',
                     window, k, bi, mv['rmse'], mv['r2'])
            del m_cv

        final_rounds = max(50, int(np.median(best_rounds_list)))
        pd.DataFrame(cv_rows).to_csv(out_dir / 'cv_metrics.csv', index=False)

        model = xgb.XGBRegressor(**xgb_params, n_estimators=final_rounds)
        model.fit(df_dev, y_dev_anom, verbose=False)
        model.set_params(device='cpu')
        model.save_model(out_dir / 'model.json')

        reloaded = load_sos_model(out_dir)
        chk = df_dev.iloc[:min(2048, len(df_dev))]
        diff_reload = float(np.max(np.abs(model.predict(chk) - reloaded.predict(chk))))
        assert diff_reload < 1e-5, f'Model reload mismatch: {diff_reload}'

        pred_test = np.empty(len(df_test), dtype='float32')
        for s in range(0, len(df_test), cfg.prediction_batch_rows):
            e = min(s + cfg.prediction_batch_rows, len(df_test))
            pred_test[s:e] = reloaded.predict(df_test.iloc[s:e])

        info = pix_info.loc[test_pid].reset_index()
        out_pred = info[['pixel_index', 'grid_index', 'lat', 'lon', 'block_id', 'forest_age_class', 'IGBP']].copy()
        out_pred['year'] = year[test]
        out_pred['delta_SOS_observed'] = y_test_anom
        out_pred['delta_SOS_predicted'] = pred_test
        out_pred['error_days'] = pred_test - y_test_anom
        out_pred['age_group'] = age_comparison_group(out_pred['forest_age_class'])
        out_pred.to_csv(out_dir / 'independent_test_predictions.csv.gz', index=False, compression='gzip')

        overall = regression_metrics(y_test_anom, pred_test)
        keep3 = out_pred.groupby('pixel_index')['year'].transform('count') >= 3
        m3 = regression_metrics(
            out_pred.loc[keep3, 'delta_SOS_observed'].to_numpy(),
            out_pred.loc[keep3, 'delta_SOS_predicted'].to_numpy(),
        )
        rows = [
            {'group_variable': 'overall_anomaly', 'group': 'all', **overall},
            {'group_variable': 'within_pixel_ge3yr', 'group': 'pixels_with_at_least_3_test_years', **m3},
        ]
        for field in ('age_group', 'year', 'forest_age_class'):
            for val, sub in out_pred.groupby(field, observed=True):
                rows.append({
                    'group_variable': field,
                    'group': str(val),
                    **regression_metrics(sub['delta_SOS_observed'].to_numpy(),
                                         sub['delta_SOS_predicted'].to_numpy()),
                })
        pd.DataFrame(rows).to_csv(out_dir / 'test_metrics.csv', index=False)

        comp = {
            'method': 'Method1_Within_Between',
            'window_days': window,
            'cv_mean_rmse_days': float(np.mean([r['rmse'] for r in cv_rows])),
            'cv_mean_r2': float(np.mean([r['r2'] for r in cv_rows])),
            'final_boost_rounds': final_rounds,
            'test_r2_all': overall['r2'],
            'test_rmse_days_all': overall['rmse'],
            'test_r2_ge3yr': m3['r2'],
            'test_rmse_days_ge3yr': m3['rmse'],
            'test_mae_days_ge3yr': m3['mae'],
            'n_development': int(len(dev)),
            'n_test': int(len(test)),
            'model_directory': str(out_dir),
        }
        comparisons.append(comp)
        write_json(out_dir / 'model_metadata.json', {
            'version': VERSION,
            'method': 'Method1_Within_Between',
            'window_days': window,
            'config': asdict(cfg),
            'comparison': comp,
            'cv_folds': cv_rows,
            'split_definition': {
                'folds': fold_desc,
                'development_rows_sha256': hashlib.sha256(dev.tobytes()).hexdigest(),
                'test_rows_sha256': hashlib.sha256(test.tobytes()).hexdigest(),
            },
            'reload_max_abs_difference': diff_reload,
            'python': platform.python_version(),
            'xgboost': xgb.__version__,
            'utc_created': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': round(time.time() - t_w, 2),
            'output_sha256': {p.name: file_hash(p) for p in out_dir.iterdir() if p.is_file()},
        })
        LOG.info('[Method1 %sd] Saved -> %s | test R2(>=3yr)=%.4f, RMSE=%.3f d (%.1fs)',
                 window, out_dir, m3['r2'], m3['rmse'], time.time() - t_w)
        del model, reloaded, df_dev, df_test
        gc.collect()

    pd.DataFrame(comparisons).to_csv(root / 'model_comparison.csv', index=False, encoding='utf-8-sig')
    LOG.info('[Method1] Completed all windows -> %s', root / 'model_comparison.csv')


if __name__ == '__main__':
    main()
