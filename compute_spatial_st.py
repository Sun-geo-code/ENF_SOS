# -*- coding: utf-8 -*-
"""Step 4: Spatial grid-cell S_T estimation via 20-repeat annual bootstrap (Fig. 2f).

Computes pixel-level apparent (ST_uni), VPD-excluded partial (ST_noVPD), and
full partial (ST_multi) temperature sensitivities for all IGBP=1 grid cells with
>= 15 valid annual observations (2001-2024 for MODIS NDVI; 2001-2022 for CSIF),
optionally augmented with Method 1 within-between local finite-difference sensitivity
(ST_WB_local), and writes CF-compliant 0.1-deg NetCDF grids plus group summaries.
"""
from __future__ import annotations

from datetime import datetime, timezone
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from data_utils import (
    DYNAMIC_VARS,
    NDVI_FILES,
    WITHIN_BETWEEN_FEATURES,
    compute_pixel_anom_and_mean,
    load_csif_samples,
    load_ndvi_samples,
)
from sos_model_io import load_sos_model, prepare_features

LOG = logging.getLogger('Spatial_Pixel_ST')

WINDOWS = (30, 40, 50)
N_YEAR_BOOT = 20
MIN_YEARS = 15
RIDGE_ALPHA = 0.01
SEED = 20261128


def pixel_bootstrap_st(
    X_dyn: np.ndarray,
    y: np.ndarray,
    pids: np.ndarray,
    n_boot: int = N_YEAR_BOOT,
    min_years: int = MIN_YEARS,
    ridge_alpha: float = RIDGE_ALPHA,
    seed: int = SEED,
) -> pd.DataFrame:
    """Estimate pixel-level ST_uni (mean & SD), ST_noVPD, and ST_multi across 20 year-bootstraps."""
    order = np.argsort(pids, kind='mergesort')
    pids_s = pids[order]
    X_s = X_dyn[order].astype('float64')
    y_s = y[order].astype('float64')

    uniq_p, starts, counts = np.unique(pids_s, return_index=True, return_counts=True)
    keep = counts >= min_years
    uniq_p, starts, counts = uniq_p[keep], starts[keep], counts[keep]

    n_p = len(uniq_p)
    st_uni_mean = np.full(n_p, np.nan, dtype='float64')
    st_uni_sd = np.full(n_p, np.nan, dtype='float64')
    st_novpd_mean = np.full(n_p, np.nan, dtype='float64')
    st_multi_mean = np.full(n_p, np.nan, dtype='float64')
    mean_t2m_c = np.full(n_p, np.nan, dtype='float64')

    rng = np.random.default_rng(seed)
    eye5 = np.eye(5, dtype='float64')
    eye6 = np.eye(6, dtype='float64')
    idx_novpd = [0, 1, 3, 4, 5]

    boot_cache = {int(L): rng.integers(0, int(L), size=(n_boot, int(L))) for L in np.unique(counts)}

    for i in range(n_p):
        a, b = starts[i], starts[i] + counts[i]
        L = int(counts[i])
        Xi, yi = X_s[a:b], y_s[a:b]
        mean_t2m_c[i] = float(Xi[:, 0].mean() - 273.15)
        b_idx = boot_cache[L]

        u_vals = np.full(n_boot, np.nan)
        n5_vals = np.full(n_boot, np.nan)
        m6_vals = np.full(n_boot, np.nan)

        for r in range(n_boot):
            idx_r = b_idx[r]
            Xr, yr = Xi[idx_r], yi[idx_r]
            Xc, yc = Xr - Xr.mean(axis=0), yr - yr.mean()
            t = Xc[:, 0]
            tt = float(np.dot(t, t))
            if tt <= 1e-8:
                continue
            u_vals[r] = float(np.dot(t, yc) / tt)

            sd = Xc.std(axis=0)
            if sd[0] <= 1e-8:
                continue
            sd_safe = np.where(sd > 1e-8, sd, 1.0)
            Xs = Xc / sd_safe
            Xs5 = Xs[:, idx_novpd]
            b5 = np.linalg.solve(Xs5.T @ Xs5 + ridge_alpha * eye5, Xs5.T @ yc)
            n5_vals[r] = float(b5[0] / sd_safe[0])
            b6 = np.linalg.solve(Xs.T @ Xs + ridge_alpha * eye6, Xs.T @ yc)
            m6_vals[r] = float(b6[0] / sd_safe[0])

        if np.isfinite(u_vals).sum() >= max(5, n_boot // 2):
            st_uni_mean[i] = float(np.nanmean(u_vals))
            st_uni_sd[i] = float(np.nanstd(u_vals, ddof=1))
        if np.isfinite(n5_vals).sum() >= max(5, n_boot // 2):
            st_novpd_mean[i] = float(np.nanmean(n5_vals))
        if np.isfinite(m6_vals).sum() >= max(5, n_boot // 2):
            st_multi_mean[i] = float(np.nanmean(m6_vals))

    df = pd.DataFrame({
        'pixel_index': uniq_p,
        'n_years': counts.astype('int16'),
        'mean_t2m': mean_t2m_c,
        'ST_uni': st_uni_mean,
        'ST_uni_sd': st_uni_sd,
        'ST_noVPD': st_novpd_mean,
        'ST_multi': st_multi_mean,
    })
    for col in ('ST_uni', 'ST_noVPD', 'ST_multi'):
        lo, hi = df[col].quantile([0.005, 0.995])
        df.loc[~df[col].between(lo, hi), col] = np.nan
    return df


def compute_wb_local_pixel_st(
    m1_model_root: Path,
    features_w: np.ndarray,
    target: np.ndarray,
    pids: np.ndarray,
    window: int,
    batch_size: int = 150000,
) -> pd.Series:
    """Evaluate Method 1 local finite-difference sensitivity (+/-0.5 degC around d_t2m=0)."""
    predictor = load_sos_model(m1_model_root / f'SOS_{window}d')
    _, d_anom, d_mean = compute_pixel_anom_and_mean(features_w[:, :len(DYNAMIC_VARS)], target, pids)
    df_feat = prepare_features(
        pd.DataFrame(np.hstack([d_anom, d_mean, features_w[:, len(DYNAMIC_VARS):]]), columns=WITHIN_BETWEEN_FEATURES),
        predictor.schema,
    )
    st_row = np.empty(len(df_feat), dtype='float32')
    for s in range(0, len(df_feat), batch_size):
        e = min(s + batch_size, len(df_feat))
        ch_hi = df_feat.iloc[s:e].copy()
        ch_lo = df_feat.iloc[s:e].copy()
        ch_hi['d_t2m'] = 0.5
        ch_lo['d_t2m'] = -0.5
        st_row[s:e] = predictor.predict(ch_hi) - predictor.predict(ch_lo)
    return pd.Series(st_row).groupby(pids).mean()


def scatter_to_grid(df_pix: pd.DataFrame, pixels_ref: pd.DataFrame, shape: tuple[int, int], cols: list[str]):
    """Scatter pixel-level DataFrame columns back onto (lat, lon) 2-D grids."""
    gidx = pixels_ref.set_index('pixel_index').loc[df_pix['pixel_index'], 'grid_index'].to_numpy()
    rr, cc = np.unravel_index(gidx, shape)
    grids = {}
    for col in cols:
        arr = np.full(shape, np.nan, dtype='float32')
        arr[rr, cc] = df_pix[col].to_numpy(dtype='float32')
        grids[col] = arr
    return grids


def save_window_nc(path: Path, lat: np.ndarray, lon: np.ndarray, grids: dict[str, np.ndarray],
                   source_label: str, window: int) -> Path:
    """Save gridded S_T variables to a compressed CF-compliant NetCDF file."""
    var_attrs = {
        'ST_uni': ('Univariate apparent SOS temperature sensitivity (20-repeat year-bootstrap mean)', 'days degC-1'),
        'ST_uni_sd': ('Standard deviation of ST_uni across 20 year-bootstrap repeats', 'days degC-1'),
        'ST_noVPD': ('Partial SOS temperature sensitivity controlling SM, swdown, Ptotal, freq', 'days degC-1'),
        'ST_multi': ('Partial SOS temperature sensitivity controlling all 5 non-temperature variables', 'days degC-1'),
        'ST_WB_local': ('Within-Between XGBoost local finite-difference (+/-0.5 degC) sensitivity', 'days degC-1'),
        'mean_t2m': ('Multi-year mean preseason air temperature', 'degC'),
        'forest_age_class': ('Dominant 2020 GAMI forest age class (1-12)', 'class'),
        'age_group': ('Binary forest age group: 1 = 0-120 yr, 2 = 120+ yr', 'group_id'),
        'n_years': ('Number of valid annual observations used for pixel regression', 'years'),
    }
    data_vars, encoding = {}, {}
    for k, arr in grids.items():
        desc, unit = var_attrs.get(k, (k, ''))
        data_vars[k] = (('lat', 'lon'), arr, {'long_name': desc, 'units': unit})
        encoding[k] = {'zlib': True, 'complevel': 4, 'dtype': 'float32'}

    ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            'lat': ('lat', lat, {'standard_name': 'latitude', 'units': 'degrees_north'}),
            'lon': ('lon', lon, {'standard_name': 'longitude', 'units': 'degrees_east'}),
        },
        attrs={
            'title': f'IGBP=1 ENF spatial pixel-level SOS temperature sensitivity ({source_label}, {window}d preseason)',
            'phenology_source': source_label,
            'window_days': int(window),
            'min_years_per_pixel': MIN_YEARS,
            'year_bootstrap_repeats': N_YEAR_BOOT,
            'crs': 'EPSG:4326',
            'age_group_definition': '1 = 0-120 yr (GAMI classes 1-6); 2 = 120+ yr (GAMI classes 7-12)',
            'created_utc': datetime.now(timezone.utc).isoformat(),
        },
    )
    ds.to_netcdf(path, encoding=encoding)
    ds.close()
    return path


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-path', default=r'path', help='Directory containing input NetCDF files.')
    parser.add_argument('--output-path', default=r'path', help='Output directory for spatial NetCDF grids.')
    parser.add_argument('--m1-model-path', default='none',
                        help='Optional Method 1 model directory to compute ST_WB_local (for ndvi).')
    parser.add_argument('--dataset', choices=['ndvi', 'csif'], default='ndvi')
    parser.add_argument('--windows', type=int, nargs='+', default=list(WINDOWS))
    args = parser.parse_args(argv)

    if args.input_path == 'path' or args.output_path == 'path':
        raise ValueError('Replace the "path" placeholders or pass --input-path and --output-path.')

    in_dir = Path(args.input_path)
    out_dir = Path(args.output_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    with xr.open_dataset(in_dir / NDVI_FILES['phenology']) as ref:
        lat = ref.lat.values.copy()
        lon = ref.lon.values.copy()
    grid_shape = (len(lat), len(lon))
    all_mask_windows = (30, 40, 50, 60)

    if args.dataset == 'ndvi':
        features, target, pixel, _, pixels, _ = load_ndvi_samples(
            in_dir, all_mask_windows=all_mask_windows, include_static_in_features=True
        )
        src_label = 'MODIS_NDVI_2001_2024'
    else:
        features, target, pixel, _, pixels, _ = load_csif_samples(in_dir, all_mask_windows=all_mask_windows)
        src_label = 'CSIF_2001_2022'

    pix_age = pixels.set_index('pixel_index')['forest_age_class']
    summary_rows = []
    for w in args.windows:
        wi = all_mask_windows.index(w)
        df_st = pixel_bootstrap_st(features[:, wi, :len(DYNAMIC_VARS)], target, pixel, seed=SEED + w)
        cols = ['ST_uni', 'ST_uni_sd', 'ST_noVPD', 'ST_multi', 'mean_t2m', 'forest_age_class', 'age_group', 'n_years']
        metrics = ['ST_uni', 'ST_noVPD', 'ST_multi']

        if args.dataset == 'ndvi' and args.m1_model_path not in ('none', 'path', ''):
            wb_st = compute_wb_local_pixel_st(Path(args.m1_model_path), features[:, wi, :], target, pixel, window=w)
            df_st['ST_WB_local'] = df_st['pixel_index'].map(wb_st)
            cols.insert(4, 'ST_WB_local')
            metrics.append('ST_WB_local')

        df_st['forest_age_class'] = df_st['pixel_index'].map(pix_age).astype('float32')
        df_st['age_group'] = np.where(df_st['forest_age_class'] <= 6, 1.0, 2.0).astype('float32')
        grids = scatter_to_grid(df_st, pixels, grid_shape, cols)
        nc_path = out_dir / f'IGBP1_{args.dataset.upper()}_Spatial_ST_{w}d.nc'
        save_window_nc(nc_path, lat, lon, grids, src_label, w)

        for metric in metrics:
            sy = df_st.loc[df_st['age_group'] == 1.0, metric].dropna()
            so = df_st.loc[df_st['age_group'] == 2.0, metric].dropna()
            summary_rows.append({
                'source': src_label, 'window_days': w, 'metric': metric,
                'n_young': int(len(sy)), 'n_old': int(len(so)),
                'young_mean': float(sy.mean()), 'old_mean': float(so.mean()),
                'young_median': float(sy.median()), 'old_median': float(so.median()),
            })
        LOG.info('Saved %s %sd spatial S_T -> %s', args.dataset.upper(), w, nc_path)

    pd.DataFrame(summary_rows).to_csv(out_dir / f'spatial_ST_group_summary_{args.dataset}.csv',
                                     index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
