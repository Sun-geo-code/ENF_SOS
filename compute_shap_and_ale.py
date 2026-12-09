# -*- coding: utf-8 -*-
"""Step 3: Exact TreeSHAP attribution (Fig. 2a), progressive background calibration
(Raw, Regional, Full), weighted first-order ALE curves (Fig. 2b-d), and
500-km spatial-block bootstrap S_T distributions (Fig. 2e, g, h)."""
from __future__ import annotations

from dataclasses import dataclass
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from data_utils import (
    DYNAMIC_VARS,
    WITHIN_BETWEEN_FEATURES,
    age_comparison_group,
    compute_ow_calibrated_weights,
    compute_pixel_anom_and_mean,
    load_ndvi_samples,
    weighted_ale,
)
from sos_model_io import load_sos_model, prepare_features

LOG = logging.getLogger('SHAP_and_ALE')

WINDOWS = (30, 40, 50)
N_REPEATS = 100
N_BINS = 50
SEED = 42500
MAX_SHAP_ROWS_M1 = 30000
MAX_SHAP_ROWS_M2 = 40000
MAX_ROWS_PER_GROUP_M1 = 120000

CLIMATE_COVS = [
    'mean_t2m', 'mean_vpd', 'mean_sm_0_28',
    'mean_Ptotal', 'mean_rainfall_frequency', 'T_CLAY', 'T_SAND',
]
REGIONAL_COVS = ['is_na'] + CLIMATE_COVS
FULL_COVS = ['lat', 'lon'] + CLIMATE_COVS

FACTOR_GROUP_MAP = {
    'd_t2m': 'Temperature', 'mean_t2m': 'Temperature',
    'd_vpd': 'VPD', 'mean_vpd': 'VPD',
    'd_sm_0_28': 'Soil moisture', 'mean_sm_0_28': 'Soil moisture',
    'd_swdown': 'Solar radiation', 'mean_swdown': 'Solar radiation',
    'd_rainfall_frequency': 'Rainfall frequency', 'mean_rainfall_frequency': 'Rainfall frequency',
    'd_Ptotal': 'Rainfall', 'mean_Ptotal': 'Rainfall',
    'forest_age_class': 'Forest age',
    'T_CLAY': 'Soil clay',
    'T_SAND': 'Soil sand',
}


@dataclass(frozen=True)
class AnalysisConfig:
    """Path placeholders and runtime options for SHAP and ALE computation."""

    input_path: str = r'path'         # Input NetCDF directory (for Method 1 SHAP).
    m1_model_path: str = r'path'      # Saved Method 1 model directory.
    m2_model_path: str = r'path'      # Saved Method 2 model directory (NDVI or CSIF).
    output_path: str = r'path'        # Output directory for SHAP and ALE tables.
    task: str = 'all'                 # 'all', 'shap', or 'ale'.
    all_mask_windows: tuple[int, ...] = (30, 40, 50, 60)
    windows: tuple[int, ...] = WINDOWS
    calibration_lambda: float = 10.0


def compute_exact_shap(predictor, X_df: pd.DataFrame, max_rows: int = 30000, seed: int = 42) -> dict[str, float]:
    """Compute exact TreeSHAP relative importance (%) summing strictly to 100%."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_df), size=min(max_rows, len(X_df)), replace=False)
    X_sub = prepare_features(X_df.iloc[idx], predictor.schema)
    dmat = xgb.DMatrix(X_sub, enable_categorical=True)
    contribs = predictor.model.get_booster().predict(dmat, pred_contribs=True)
    mean_abs = np.mean(np.abs(contribs[:, :-1]), axis=0)
    rel = mean_abs / np.sum(mean_abs) * 100.0
    return dict(zip(predictor.schema['feature_names'], [float(v) for v in rel]))


def precompute_local_diffs(predictor, X_df: pd.DataFrame, feature: str, edges: np.ndarray, batch_size: int = 100000):
    """Precompute within-bin finite differences f(z_k, X_{-T}) - f(z_{k-1}, X_{-T})."""
    vals = X_df[feature].to_numpy(dtype='float64')
    sub_idx = np.flatnonzero((vals >= edges[0]) & (vals <= edges[-1]))
    v = vals[sub_idx]
    bin_idx = np.clip(np.searchsorted(edges, v, side='right') - 1, 0, len(edges) - 2)
    upper = edges[bin_idx + 1].astype('float32')
    lower = edges[bin_idx].astype('float32')

    diffs = np.empty(len(sub_idx), dtype='float64')
    for s in range(0, len(sub_idx), batch_size):
        e = min(s + batch_size, len(sub_idx))
        rows = sub_idx[s:e]
        ch_hi = X_df.iloc[rows].copy()
        ch_lo = X_df.iloc[rows].copy()
        ch_hi[feature] = upper[s:e]
        ch_lo[feature] = lower[s:e]
        diffs[s:e] = predictor.predict(ch_hi) - predictor.predict(ch_lo)
    return sub_idx, bin_idx, diffs


def run_method1_shap(cfg: AnalysisConfig, out_root: Path) -> None:
    """Compute exact 15-feature TreeSHAP importance from Method 1 models across windows."""
    m1_root = Path(cfg.m1_model_path)
    manifest = pd.read_csv(m1_root / 'spatial_pixel_manifest.csv.gz')
    dev_pix = (manifest['role'] == 'development').to_numpy()

    features, target, pixel, year, _, _ = load_ndvi_samples(
        cfg.input_path, all_mask_windows=cfg.all_mask_windows, include_static_in_features=True
    )
    dev_mask = (year >= 2001) & (year < 2019) & dev_pix[pixel]
    dev_idx = np.flatnonzero(dev_mask)
    dev_pid = pixel[dev_idx]

    dev_pix_df = manifest[manifest['role'] == 'development'].copy()
    dev_pix_df['age_group'] = age_comparison_group(dev_pix_df['forest_age_class'])
    rng_sub = np.random.default_rng(42600)
    keep_pids = []
    for grp in ('age_0_120', 'age_120_plus'):
        gp = dev_pix_df[dev_pix_df['age_group'] == grp]['pixel_index'].to_numpy()
        n_pick = min(len(gp), max(1, MAX_ROWS_PER_GROUP_M1 // 17))
        keep_pids.append(rng_sub.choice(gp, size=n_pick, replace=False))
    keep_pids = np.concatenate(keep_pids)
    use_idx = dev_idx[np.isin(dev_pid, keep_pids)]
    use_pid = pixel[use_idx]

    all_rows = []
    shap_out = out_root / 'Method1_SHAP'
    shap_out.mkdir(parents=True, exist_ok=True)
    for window in cfg.windows:
        wi = cfg.all_mask_windows.index(window)
        predictor = load_sos_model(m1_root / f'SOS_{window}d')
        X_raw = features[use_idx, wi, :]
        _, d_anom, d_mean = compute_pixel_anom_and_mean(X_raw[:, :len(DYNAMIC_VARS)], target[use_idx], use_pid)
        X_df = prepare_features(
            pd.DataFrame(np.hstack([d_anom, d_mean, X_raw[:, len(DYNAMIC_VARS):]]), columns=WITHIN_BETWEEN_FEATURES),
            predictor.schema,
        )
        sd = compute_exact_shap(predictor, X_df, max_rows=MAX_SHAP_ROWS_M1, seed=42600 + window)
        rows = [{'window_days': window, 'feature': feat, 'shap_pct': pct} for feat, pct in sd.items()]
        w_dir = shap_out / f'SOS_{window}d'
        w_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(w_dir / 'shap_importance.csv', index=False, encoding='utf-8-sig')
        all_rows.extend(rows)

    # Generate stacked summary table matching Fig. 2a (9 factor rows decomposing 15 predictors)
    df_all = pd.DataFrame(all_rows)
    df_all['label'] = df_all['feature'].map(FACTOR_GROUP_MAP)
    df_all['role'] = np.where(
        df_all['feature'].str.startswith('d_'), 'anom',
        np.where(df_all['feature'].str.startswith('mean_'), 'mean', 'static'),
    )
    grp_win = df_all.groupby(['window_days', 'label'])['shap_pct'].sum().unstack(0)
    grp_role = (
        df_all.groupby(['window_days', 'label', 'role'])['shap_pct']
        .sum()
        .groupby(['label', 'role'])
        .mean()
        .unstack(fill_value=0.0)
    )
    df_summary = pd.DataFrame({
        'label': grp_win.index,
        'mean_pct': grp_win[list(cfg.windows)].mean(axis=1).to_numpy(),
        'sd_pct': grp_win[list(cfg.windows)].std(axis=1, ddof=1).to_numpy(),
        'anom_pct': [grp_role.loc[g, 'anom'] if 'anom' in grp_role.columns else 0.0 for g in grp_win.index],
        'mean_clim_pct': [grp_role.loc[g, 'mean'] if 'mean' in grp_role.columns else 0.0 for g in grp_win.index],
        'static_pct': [grp_role.loc[g, 'static'] if 'static' in grp_role.columns else 0.0 for g in grp_win.index],
    }).sort_values('mean_pct', ascending=False).reset_index(drop=True)
    df_summary.to_csv(shap_out / 'shap_stacked_summary_fig2a.csv', index=False, encoding='utf-8-sig')
    LOG.info('Saved Method 1 TreeSHAP results -> %s', shap_out)


def run_method2_calibration_and_ale(cfg: AnalysisConfig, out_root: Path) -> None:
    """Compute Stage-2 TreeSHAP, progressive OW calibration (Raw/Regional/Full),
    weighted first-order ALE curves, and 100 spatial-block bootstrap distributions."""
    m2_root = Path(cfg.m2_model_path)
    ale_out = out_root / 'Method2_Calibration_ALE'
    ale_out.mkdir(parents=True, exist_ok=True)

    cross_win_comp = []
    for window in cfg.windows:
        m_dir = m2_root / f'SOS_{window}d'
        w_dir = ale_out / f'SOS_{window}d'
        w_dir.mkdir(parents=True, exist_ok=True)

        df_pix = pd.read_csv(m_dir / 'pixel_ST_estimates.csv.gz')
        df_pix['is_na'] = (df_pix['lon'] < -30.0).astype('float64')
        pred_uni = load_sos_model(m_dir, 'model.json')
        pred_novpd = load_sos_model(m_dir, 'model_ST_noVPD.json')
        pred_multi = load_sos_model(m_dir, 'model_ST_multi.json')

        # Stage-2 9-feature TreeSHAP
        shap_rows = []
        for tag, pred_obj in [('S_T_uni', pred_uni), ('S_T_noVPD', pred_novpd), ('S_T_multi', pred_multi)]:
            sd = compute_exact_shap(pred_obj, df_pix[pred_obj.schema['feature_names']],
                                    max_rows=MAX_SHAP_ROWS_M2, seed=SEED + window)
            for feat, pct in sd.items():
                shap_rows.append({'window_days': window, 'target': tag, 'feature': feat, 'shap_pct': pct})
        pd.DataFrame(shap_rows).to_csv(w_dir / 'stage2_shap_importance.csv', index=False, encoding='utf-8-sig')

        is_old = (df_pix['age_group'] == 'age_120_plus').to_numpy()
        is_young = ~is_old
        w_raw = np.where(is_young, 1.0 / is_young.sum(), 1.0 / is_old.sum())
        w_reg, diag_reg = compute_ow_calibrated_weights(df_pix, REGIONAL_COVS, lam=cfg.calibration_lambda)
        w_full, diag_full = compute_ow_calibrated_weights(df_pix, FULL_COVS, lam=cfg.calibration_lambda)

        weights_map = {'raw': w_raw, 'regional': w_reg, 'full': w_full}
        diags_map = {
            'raw': {'max_smd': np.nan, 'ess_young': float(is_young.sum()), 'ess_old': float(is_old.sum())},
            'regional': diag_reg,
            'full': diag_full,
        }

        uniq_b = np.sort(df_pix['block_id'].unique())
        b_map = {b: i for i, b in enumerate(uniq_b)}
        b_idx = df_pix['block_id'].map(b_map).to_numpy(dtype='int32')
        n_b = len(uniq_b)
        rng = np.random.default_rng(SEED + window)
        block_mult = np.zeros((N_REPEATS, n_b), dtype='float64')
        for r in range(N_REPEATS):
            block_mult[r] = np.bincount(rng.integers(0, n_b, size=n_b), minlength=n_b)

        # Shared core preseason temperature range (1%-99% overlap across age groups)
        t_vals = df_pix['mean_t2m'].to_numpy(dtype='float64')
        sh_lo = max(float(np.quantile(t_vals[is_young], 0.01)), float(np.quantile(t_vals[is_old], 0.01)))
        sh_hi = min(float(np.quantile(t_vals[is_young], 0.99)), float(np.quantile(t_vals[is_old], 0.99)))
        edges = np.unique(np.quantile(t_vals[(t_vals >= sh_lo) & (t_vals <= sh_hi)], np.linspace(0.0, 1.0, N_BINS + 1)))
        centers = 0.5 * (edges[:-1] + edges[1:])

        X_feat = prepare_features(df_pix[pred_uni.schema['feature_names']], pred_uni.schema)
        sub_idx, bin_idx, diffs = precompute_local_diffs(pred_uni, X_feat, 'mean_t2m', edges)
        sub_is_old = is_old[sub_idx]
        sub_b_idx = b_idx[sub_idx]

        ale_rows, st_rows = [], []
        y_st = df_pix['S_T_uni'].to_numpy(dtype='float64')
        for lvl_key, bw_all in weights_map.items():
            rep_means_grp = {}
            for grp_key, full_mask, sub_mask in [('age_0_120', is_young, ~sub_is_old), ('age_120_plus', is_old, sub_is_old)]:
                wy_b = np.bincount(b_idx[full_mask], weights=bw_all[full_mask] * y_st[full_mask], minlength=n_b)
                w_b = np.bincount(b_idx[full_mask], weights=bw_all[full_mask], minlength=n_b)
                rep_means = (block_mult @ wy_b) / np.maximum(block_mult @ w_b, 1e-12)
                rep_means_grp[grp_key] = rep_means

                g_bin, g_dif, g_w, g_b = bin_idx[sub_mask], diffs[sub_mask], bw_all[sub_idx][sub_mask], sub_b_idx[sub_mask]
                rep_c = np.full((N_REPEATS, len(centers)), np.nan)
                for r in range(N_REPEATS):
                    rw = g_w * block_mult[r, g_b]
                    if np.sum(rw) <= 0:
                        continue
                    cr, vr = weighted_ale(g_bin, g_dif, rw, edges, baseline_mean=float(rep_means[r]))
                    rep_c[r, vr] = cr[vr]

                med = np.nanmedian(rep_c, axis=0)
                lo = np.nanpercentile(rep_c, 2.5, axis=0)
                hi = np.nanpercentile(rep_c, 97.5, axis=0)
                for cx, m_v, l_v, h_v in zip(centers, med, lo, hi):
                    ale_rows.append({
                        'window_days': window, 'level': lvl_key, 'age_group': grp_key,
                        'mean_t2m': float(cx), 'ale_median': float(m_v),
                        'ale_ci_lo': float(l_v), 'ale_ci_hi': float(h_v),
                    })

            r0 = rep_means_grp['age_0_120']
            r1 = rep_means_grp['age_120_plus']
            rd = r0 - r1
            row_st = {
                'window_days': window, 'level': lvl_key,
                'max_smd': diags_map[lvl_key]['max_smd'],
                'ess_young': diags_map[lvl_key]['ess_young'],
                'ess_old': diags_map[lvl_key]['ess_old'],
                'young_mean': float(np.sum(bw_all[is_young] * y_st[is_young]) / np.sum(bw_all[is_young])),
                'young_median': float(np.median(r0)),
                'young_ci_lo': float(np.percentile(r0, 2.5)),
                'young_ci_hi': float(np.percentile(r0, 97.5)),
                'old_mean': float(np.sum(bw_all[is_old] * y_st[is_old]) / np.sum(bw_all[is_old])),
                'old_median': float(np.median(r1)),
                'old_ci_lo': float(np.percentile(r1, 2.5)),
                'old_ci_hi': float(np.percentile(r1, 97.5)),
                'diff_young_minus_old': float(np.median(rd)),
                'diff_ci_lo': float(np.percentile(rd, 2.5)),
                'diff_ci_hi': float(np.percentile(rd, 97.5)),
            }
            st_rows.append(row_st)
            cross_win_comp.append(row_st)

        pd.DataFrame(ale_rows).to_csv(w_dir / 'ale_mean_t2m_progressive.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(st_rows).to_csv(w_dir / 'pixel_ST_progressive_summary.csv', index=False, encoding='utf-8-sig')
        LOG.info('[ALE %sd] Saved progressive Raw/Regional/Full curves -> %s', window, w_dir)

    pd.DataFrame(cross_win_comp).to_csv(ale_out / 'summary_ST_progressive_across_windows.csv',
                                        index=False, encoding='utf-8-sig')


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-path', default=AnalysisConfig.input_path, help='Input NetCDF directory (for Method 1 SHAP).')
    parser.add_argument('--m1-model-path', default=AnalysisConfig.m1_model_path, help='Method 1 saved model directory.')
    parser.add_argument('--m2-model-path', default=AnalysisConfig.m2_model_path, help='Method 2 saved model directory.')
    parser.add_argument('--output-path', default=AnalysisConfig.output_path, help='Output directory for SHAP and ALE tables.')
    parser.add_argument('--task', choices=['all', 'shap', 'ale'], default=AnalysisConfig.task)
    parser.add_argument('--windows', type=int, nargs='+', default=list(WINDOWS))
    parser.add_argument('--calibration-lambda', type=float, default=AnalysisConfig.calibration_lambda)
    args = parser.parse_args(argv)

    if args.output_path == 'path':
        raise ValueError('Replace the "path" placeholder or pass --output-path.')
    if args.task in ('all', 'shap') and (args.input_path == 'path' or args.m1_model_path == 'path'):
        raise ValueError('SHAP computation requires --input-path and --m1-model-path.')
    if args.task in ('all', 'ale') and args.m2_model_path == 'path':
        raise ValueError('ALE and progressive calibration require --m2-model-path.')

    cfg = AnalysisConfig(
        input_path=args.input_path,
        m1_model_path=args.m1_model_path,
        m2_model_path=args.m2_model_path,
        output_path=args.output_path,
        task=args.task,
        windows=tuple(args.windows),
        calibration_lambda=args.calibration_lambda,
    )
    out_root = Path(cfg.output_path)
    out_root.mkdir(parents=True, exist_ok=True)

    if cfg.task in ('all', 'shap'):
        run_method1_shap(cfg, out_root)
    if cfg.task in ('all', 'ale'):
        run_method2_calibration_and_ale(cfg, out_root)


if __name__ == '__main__':
    main()
