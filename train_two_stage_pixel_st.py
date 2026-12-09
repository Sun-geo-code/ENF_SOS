# -*- coding: utf-8 -*-
"""Method 2: Two-stage grid-cell temperature sensitivity (S_T) estimation and spatial
XGBoost attribution for MODIS NDVI (2001-2024) and CSIF (2001-2022) datasets.

Stage 1 (within-pixel interannual regression for grid cells with >= 15 valid years):
  1. S_T_uni   : Univariate OLS slope (SOS ~ T)
  2. S_T_noVPD : Ridge-regularized partial regression (alpha = 0.01) controlling
                 soil moisture, solar radiation, rainfall amount, and rainfall frequency
  3. S_T_multi : Ridge-regularized partial regression (alpha = 0.01) controlling all
                 five non-temperature preseason predictors (including VPD)
  Extreme values outside the 0.5th-99.5th percentiles are trimmed across all three estimates.

Stage 2 (spatial attribution XGBoost predicting grid-cell S_T):
  Nine background predictors: multi-year means of the 6 preseason meteorological variables,
  soil clay (T_CLAY), soil sand (T_SAND), and 12-class categorical forest age (forest_age_class).
  Trained with 500-km equal-area spatial blocks, 100-km spatial buffers, and 5-fold spatial CV.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import argparse
import gc
import logging
import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from data_utils import (
    BACKGROUND_FEATURES,
    DYNAMIC_VARS,
    NODATA_VALUES,
    age_comparison_group,
    build_spatial_plan,
    file_hash,
    load_csif_samples,
    load_ndvi_samples,
    regression_metrics,
    write_json,
)
from sos_model_io import load_sos_model, prepare_features

VERSION = '1.0.0'
IGBP_CODE = 1
LOG = logging.getLogger('Method2_TwoStage')


@dataclass(frozen=True)
class Method2Config:
    """Configuration for the two-stage pixel-level S_T and spatial XGBoost pipeline."""

    input_path: str = r'path'   # Directory containing input NetCDF files.
    output_path: str = r'path'  # Separate output directory for Stage-1 tables and Stage-2 models.
    dataset: str = 'ndvi'       # 'ndvi' (MODIS 2001-2024) or 'csif' (CSIF 2001-2022).
    all_mask_windows: tuple[int, ...] = (30, 40, 50, 60)
    train_windows: tuple[int, ...] = (30, 40, 50)
    age_reference_year: int = 2020
    minimum_reference_valid_years: int = 5
    analysis_start_year: int = 2001
    min_years_per_pixel: int = 15
    ridge_alpha: float = 0.01
    trim_quantile_low: float = 0.005
    trim_quantile_high: float = 0.995
    block_size_km: float = 500.0
    buffer_km: float = 100.0
    test_block_fraction: float = 0.20
    n_folds: int = 5
    seed: int = 20261013
    device: str = 'cuda'
    n_jobs: int = max(1, min(8, (os.cpu_count() or 2) - 1))
    max_boost_rounds: int = 2000
    early_stopping_rounds: int = 60
    learning_rate: float = 0.03
    max_depth: int = 5
    min_child_weight: float = 20.0
    subsample: float = 0.75
    colsample_bytree: float = 0.80
    reg_alpha: float = 0.5
    reg_lambda: float = 5.0


def estimate_pixel_st_all(
    X_dyn: np.ndarray,
    y: np.ndarray,
    pids: np.ndarray,
    min_years: int = 15,
    ridge_alpha: float = 0.01,
) -> pd.DataFrame:
    """Stage 1: Estimate pixel-level S_T_uni, S_T_noVPD, and S_T_multi from annual time series."""
    order = np.argsort(pids, kind='mergesort')
    pids_s = pids[order]
    X_s = X_dyn[order].astype('float64')
    y_s = y[order].astype('float64')

    uniq_p, starts, counts = np.unique(pids_s, return_index=True, return_counts=True)
    keep = counts >= min_years
    uniq_p, starts, counts = uniq_p[keep], starts[keep], counts[keep]

    n_p = len(uniq_p)
    st_uni = np.empty(n_p, dtype='float64')
    st_novpd = np.empty(n_p, dtype='float64')
    st_multi = np.empty(n_p, dtype='float64')
    means_dyn = np.empty((n_p, len(DYNAMIC_VARS)), dtype='float64')
    eye6, eye5 = np.eye(6, dtype='float64'), np.eye(5, dtype='float64')
    idx_novpd = [0, 1, 3, 4, 5]  # t2m, sm_0_28, swdown, Ptotal, rainfall_frequency

    for i in range(n_p):
        a, b = starts[i], starts[i] + counts[i]
        Xi, yi = X_s[a:b], y_s[a:b]
        xm, ym = Xi.mean(axis=0), yi.mean()
        means_dyn[i] = xm
        Xc, yc = Xi - xm, yi - ym

        t = Xc[:, 0]
        tt = float(np.dot(t, t))
        st_uni[i] = float(np.dot(t, yc) / tt) if tt > 1e-8 else np.nan

        sd = Xc.std(axis=0)
        sd_safe = np.where(sd > 1e-8, sd, 1.0)
        Xs = Xc / sd_safe

        Xs5 = Xs[:, idx_novpd]
        b5 = np.linalg.solve(Xs5.T @ Xs5 + ridge_alpha * eye5, Xs5.T @ yc)
        st_novpd[i] = float(b5[0] / sd_safe[0]) if sd[0] > 1e-8 else np.nan

        b6 = np.linalg.solve(Xs.T @ Xs + ridge_alpha * eye6, Xs.T @ yc)
        st_multi[i] = float(b6[0] / sd_safe[0]) if sd[0] > 1e-8 else np.nan

    df_out = pd.DataFrame(means_dyn, columns=[f'mean_{c}' for c in DYNAMIC_VARS])
    df_out['mean_t2m'] = df_out['mean_t2m'] - 273.15
    df_out.insert(0, 'pixel_index', uniq_p)
    df_out['n_years'] = counts
    df_out['S_T_uni'] = st_uni
    df_out['S_T_noVPD'] = st_novpd
    df_out['S_T_multi'] = st_multi
    return df_out.dropna(subset=['S_T_uni', 'S_T_noVPD', 'S_T_multi']).reset_index(drop=True)


def build_schema(age_labels: list[str], window: int, cfg: Method2Config) -> dict:
    """Create feature_schema.json dictionary for Stage-2 spatial XGBoost models."""
    return {
        'feature_names': BACKGROUND_FEATURES,
        'categories': {'forest_age_class': list(range(1, 13))},
        'age_class_labels': dict(zip(map(str, range(1, 13)), age_labels)),
        'forest_type': 'Evergreen needleleaf forest',
        'igbp_code': IGBP_CODE,
        'dataset': cfg.dataset,
        'window_days': window,
        'protocol': 'two_stage_pixel_ST_spatial_attribution',
        'age_reference_year': cfg.age_reference_year,
        'units': {
            'mean_t2m': 'degC',
            'mean_vpd': 'kPa',
            'mean_sm_0_28': 'm3 m-3',
            'mean_swdown': 'W m-2',
            'mean_Ptotal': 'mm d-1',
            'mean_rainfall_frequency': '%',
            'T_CLAY': '%',
            'T_SAND': '%',
            'forest_age_class': 'category, not age in years',
        },
        'nodata_values': list(NODATA_VALUES),
        'target': 'S_T_uni (model.json); also model_ST_noVPD.json and model_ST_multi.json',
        'target_units': 'days degC-1',
    }


def train_spatial_xgb(df_dev: pd.DataFrame, df_test: pd.DataFrame, target_col: str, schema: dict, cfg: Method2Config):
    """Stage 2: Fit spatial XGBoost model with 5-fold spatial CV and evaluate on held-out blocks."""
    X_dev = prepare_features(df_dev[BACKGROUND_FEATURES], schema)
    X_test = prepare_features(df_test[BACKGROUND_FEATURES], schema)
    y_dev = df_dev[target_col].to_numpy(dtype='float32')
    y_test = df_test[target_col].to_numpy(dtype='float32')
    folds_arr = df_dev['fold'].to_numpy()

    params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'tree_method': 'hist',
        'enable_categorical': True,
        'device': cfg.device,
        'n_jobs': cfg.n_jobs,
        'random_state': cfg.seed,
        'learning_rate': cfg.learning_rate,
        'max_depth': cfg.max_depth,
        'min_child_weight': cfg.min_child_weight,
        'subsample': cfg.subsample,
        'colsample_bytree': cfg.colsample_bytree,
        'reg_alpha': cfg.reg_alpha,
        'reg_lambda': cfg.reg_lambda,
    }
    best_rounds, cv_rmses = [], []
    for k in sorted(np.unique(folds_arr)):
        if k < 0:
            continue
        tr_m, va_m = folds_arr != k, folds_arr == k
        m_cv = xgb.XGBRegressor(
            **params,
            n_estimators=cfg.max_boost_rounds,
            early_stopping_rounds=cfg.early_stopping_rounds,
        )
        m_cv.fit(X_dev.iloc[tr_m], y_dev[tr_m], eval_set=[(X_dev.iloc[va_m], y_dev[va_m])], verbose=False)
        best_rounds.append(int(m_cv.best_iteration) + 1)
        cv_rmses.append(float(np.sqrt(np.mean((m_cv.predict(X_dev.iloc[va_m]) - y_dev[va_m]) ** 2))))
        del m_cv

    final_rounds = max(30, int(np.median(best_rounds)))
    model = xgb.XGBRegressor(**params, n_estimators=final_rounds)
    model.fit(X_dev, y_dev, verbose=False)
    model.set_params(device='cpu')
    metrics = regression_metrics(y_test, model.predict(X_test))
    return model, final_rounds, float(np.mean(cv_rmses)), metrics


def _validate_paths(input_path: str, output_path: str) -> None:
    if input_path == 'path' or output_path == 'path':
        raise ValueError(
            'Replace the "path" placeholders in Method2Config or pass --input-path and --output-path.'
        )


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-path', default=Method2Config.input_path, help='Directory containing input NetCDF files.')
    parser.add_argument('--output-path', default=Method2Config.output_path, help='Directory for Stage-1/Stage-2 outputs.')
    parser.add_argument('--dataset', choices=['ndvi', 'csif'], default=Method2Config.dataset,
                        help='Phenology product: ndvi (MODIS 2001-2024) or csif (2001-2022).')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default=Method2Config.device)
    parser.add_argument('--windows', type=int, nargs='+', default=list(Method2Config.train_windows),
                        help='Preseason windows (days) to process.')
    args = parser.parse_args(argv)

    _validate_paths(args.input_path, args.output_path)
    cfg = Method2Config(
        input_path=args.input_path,
        output_path=args.output_path,
        dataset=args.dataset,
        device=args.device,
        train_windows=tuple(args.windows),
    )
    root = Path(cfg.output_path)
    root.mkdir(parents=True, exist_ok=True)

    if cfg.dataset == 'ndvi':
        dyn_all, y_all, pid_all, _, pixels, age_labels = load_ndvi_samples(
            cfg.input_path,
            all_mask_windows=cfg.all_mask_windows,
            age_reference_year=cfg.age_reference_year,
            minimum_reference_valid_years=cfg.minimum_reference_valid_years,
            analysis_start_year=cfg.analysis_start_year,
            include_static_in_features=False,
        )
    else:
        dyn_all, y_all, pid_all, _, pixels, age_labels = load_csif_samples(
            cfg.input_path,
            all_mask_windows=cfg.all_mask_windows,
            age_reference_year=cfg.age_reference_year,
            minimum_reference_valid_years=cfg.minimum_reference_valid_years,
        )

    full_pixels = build_spatial_plan(
        pixels, root,
        block_size_km=cfg.block_size_km,
        buffer_km=cfg.buffer_km,
        test_block_fraction=cfg.test_block_fraction,
        n_folds=cfg.n_folds,
        seed=cfg.seed,
        compute_fold_distances=False,
    ).set_index('pixel_index')

    comparisons = []
    for window in cfg.train_windows:
        t_w = time.time()
        wi = cfg.all_mask_windows.index(window)
        out_dir = root / f'SOS_{window}d'
        out_dir.mkdir(parents=True, exist_ok=True)
        schema = build_schema(age_labels, window, cfg)
        write_json(out_dir / 'feature_schema.json', schema)

        df_pix = estimate_pixel_st_all(
            dyn_all[:, wi, :], y_all, pid_all,
            min_years=cfg.min_years_per_pixel,
            ridge_alpha=cfg.ridge_alpha,
        )
        meta_cols = ['lat', 'lon', 'T_CLAY', 'T_SAND', 'forest_age_class', 'block_id', 'role', 'fold']
        for col in meta_cols:
            df_pix[col] = full_pixels.loc[df_pix['pixel_index'], col].to_numpy()
        df_pix['age_group'] = age_comparison_group(df_pix['forest_age_class'])

        keep = np.ones(len(df_pix), dtype=bool)
        for col in ('S_T_uni', 'S_T_noVPD', 'S_T_multi'):
            lo, hi = df_pix[col].quantile([cfg.trim_quantile_low, cfg.trim_quantile_high])
            keep &= df_pix[col].between(lo, hi)
        df_clean = df_pix.loc[keep].reset_index(drop=True)
        df_clean.to_csv(out_dir / 'pixel_ST_estimates.csv.gz', index=False, compression='gzip')

        df_dev = df_clean[df_clean['role'] == 'development'].reset_index(drop=True)
        df_test = df_clean[df_clean['role'] == 'test'].reset_index(drop=True)

        metric_rows, model_summaries = [], {}
        for target_col, fname in [
            ('S_T_uni', 'model.json'),
            ('S_T_noVPD', 'model_ST_noVPD.json'),
            ('S_T_multi', 'model_ST_multi.json'),
        ]:
            m, rounds, cv_rmse, test_m = train_spatial_xgb(df_dev, df_test, target_col, schema, cfg)
            m.save_model(out_dir / fname)
            metric_rows.append({'target': target_col, 'model_file': fname, 'final_rounds': rounds,
                                'cv_rmse': cv_rmse, **test_m})
            model_summaries[target_col] = {'model_file': fname, 'final_rounds': rounds, 'cv_rmse': cv_rmse, **test_m}
            LOG.info('[Method2 %s %sd | %s] rounds=%d, test R2=%.4f, RMSE=%.3f d/degC',
                     cfg.dataset.upper(), window, target_col, rounds, test_m['r2'], test_m['rmse'])
            del m

        for fname in ('model.json', 'model_ST_noVPD.json', 'model_ST_multi.json'):
            reloaded = load_sos_model(out_dir, model_filename=fname)
            _ = reloaded.predict(df_test[BACKGROUND_FEATURES].iloc[:min(512, len(df_test))])
            del reloaded

        pd.DataFrame(metric_rows).to_csv(out_dir / 'test_metrics.csv', index=False)
        comp = {
            'method': f'Method2_TwoStage_PixelST_{cfg.dataset.upper()}',
            'window_days': window,
            'n_valid_pixels': int(len(df_clean)),
            'n_dev_pixels': int(len(df_dev)),
            'n_test_pixels': int(len(df_test)),
            'test_r2_ST_uni': model_summaries['S_T_uni']['r2'],
            'test_r2_ST_noVPD': model_summaries['S_T_noVPD']['r2'],
            'test_r2_ST_multi': model_summaries['S_T_multi']['r2'],
            'model_directory': str(out_dir),
        }
        comparisons.append(comp)
        write_json(out_dir / 'model_metadata.json', {
            'version': VERSION,
            'method': f'Method2_TwoStage_PixelST_{cfg.dataset.upper()}',
            'window_days': window,
            'config': asdict(cfg),
            'comparison': comp,
            'models': model_summaries,
            'python': platform.python_version(),
            'xgboost': xgb.__version__,
            'utc_created': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': round(time.time() - t_w, 2),
            'output_sha256': {p.name: file_hash(p) for p in out_dir.iterdir() if p.is_file()},
        })
        LOG.info('[Method2 %s %sd] Saved -> %s (%.1fs)', cfg.dataset.upper(), window, out_dir, time.time() - t_w)
        gc.collect()

    pd.DataFrame(comparisons).to_csv(root / 'model_comparison.csv', index=False, encoding='utf-8-sig')
    LOG.info('[Method2 %s] Completed -> %s', cfg.dataset.upper(), root / 'model_comparison.csv')


if __name__ == '__main__':
    main()
