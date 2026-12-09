# -*- coding: utf-8 -*-
"""Step 5: Environmental modulation of SOS temperature sensitivity (Fig. 3).

Uses the saved 15-predictor Method 1 (within-between) XGBoost models to quantify
how five non-temperature preseason environmental factors (solar radiation, VPD,
soil moisture, mean daily rainfall, and rainfall frequency) modulate S_T across
forest age groups (0-120 yr vs 120+ yr):
  1. Local temperature sensitivity A_it via central finite difference (+/-0.5 degC
     around d_t2m = 0) for pixels with >= 15 valid years.
  2. Two-way fixed-effects (pixel + year) quadratic regressions with 500 spatial-block
     bootstrap replicates to estimate local modulation gradients and net S_T changes
     over shared 5th-95th anomaly ranges.
  3. Historical environmental modulation trends of S_T (10^-3 days degC^-1 yr^-1)
     projected from observed 2001-2024 environmental trajectories (0.1-deg NetCDF).
  4. Two-factor interactions (VPD x Soil moisture and Frequency x Mean rainfall)
     with simultaneous max-t 95% confidence intervals and support-masked grids.
  5. Direct observational panel-regression cross-check (Delta_SOS ~ dT x dE).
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
    age_comparison_group,
    compute_pixel_anom_and_mean,
    load_ndvi_samples,
)
from sos_model_io import load_sos_model, prepare_features

LOG = logging.getLogger('Environmental_Modulation')

WINDOWS = (30, 40, 50)
MIN_YEARS = 15
N_BOOT = 500
SEED = 20261128

ENV_FACTORS = ['swdown', 'vpd', 'sm_0_28', 'Ptotal', 'rainfall_frequency']
ENV_STEP = {
    'swdown': 10.0,               # per 10 W m^-2
    'vpd': 0.01,                  # per 0.01 kPa
    'sm_0_28': 0.01,              # per 0.01 m^3 m^-3
    'Ptotal': 1.0,                # per 1 mm d^-1
    'rainfall_frequency': 10.0,   # per 10 percentage points
}
ENV_LABEL = {
    'swdown': 'Radiation',
    'vpd': 'VPD',
    'sm_0_28': 'Soil moisture',
    'Ptotal': 'Rainfall',
    'rainfall_frequency': 'Frequency',
}


def compute_twoway_fe_boot(
    X_reg: np.ndarray,
    y: np.ndarray,
    year_vals: np.ndarray,
    pids: np.ndarray,
    b_idx: np.ndarray,
    n_b: int,
    row_weights: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
):
    """Weighted two-way fixed-effects (pixel + year) OLS with 500-km block bootstrap."""
    uniq_yrs = np.sort(np.unique(year_vals))
    yr_dummies = np.zeros((len(y), len(uniq_yrs) - 1), dtype='float64')
    for j, yr in enumerate(uniq_yrs[1:]):
        yr_dummies[:, j] = (year_vals == yr).astype('float64')

    Z_full = np.hstack([X_reg.astype('float64'), yr_dummies])
    p_x = X_reg.shape[1]
    p_tot = Z_full.shape[1]

    df_tmp = pd.DataFrame(Z_full)
    df_tmp['__y__'] = y.astype('float64')
    df_tmp['__pid__'] = pids
    g_means = df_tmp.groupby('__pid__').transform('mean')
    Z_dm = (df_tmp.iloc[:, :p_tot] - g_means.iloc[:, :p_tot]).to_numpy(dtype='float64')
    y_dm = (df_tmp['__y__'] - g_means['__y__']).to_numpy(dtype='float64')

    G_b = np.zeros((n_b, p_tot, p_tot), dtype='float64')
    c_b = np.zeros((n_b, p_tot), dtype='float64')
    w = row_weights.astype('float64')
    for b in range(n_b):
        m = b_idx == b
        if not np.any(m):
            continue
        Zb = Z_dm[m]
        Zw = Zb * w[m][:, None]
        G_b[b] = Zw.T @ Zb
        c_b[b] = Zw.T @ y_dm[m]

    eye_reg = np.eye(p_tot, dtype='float64') * 1e-10
    beta_pt = np.linalg.solve(G_b.sum(axis=0) + eye_reg, c_b.sum(axis=0))[:p_x]

    rng = np.random.default_rng(seed)
    betas_boot = np.empty((n_boot, p_x), dtype='float64')
    for r in range(n_boot):
        pick = rng.integers(0, n_b, size=n_b)
        mult = np.bincount(pick, minlength=n_b).astype('float64')
        Gr = np.tensordot(mult, G_b, axes=([0], [0])) + eye_reg
        cr = np.tensordot(mult, c_b, axes=([0], [0]))
        betas_boot[r] = np.linalg.solve(Gr, cr)[:p_x]

    return beta_pt, betas_boot


def build_quadratic_design(df_grp: pd.DataFrame, scales: dict[str, float], with_interactions: bool = False):
    """Build standardized linear + quadratic terms for 5 environmental factors + d_t2m."""
    cols, names = [], []
    for f in ENV_FACTORS:
        z = df_grp[f'd_{f}'].to_numpy(dtype='float64') / scales[f]
        cols.append(z); names.append(f'{f}_lin')
        cols.append(z ** 2); names.append(f'{f}_quad')

    zt = df_grp['d_t2m'].to_numpy(dtype='float64') / scales['t2m']
    cols.append(zt); names.append('t2m_lin')
    cols.append(zt ** 2); names.append('t2m_quad')

    if with_interactions:
        z_vpd = df_grp['d_vpd'].to_numpy(dtype='float64') / scales['vpd']
        z_sm = df_grp['d_sm_0_28'].to_numpy(dtype='float64') / scales['sm_0_28']
        z_frq = df_grp['d_rainfall_frequency'].to_numpy(dtype='float64') / scales['rainfall_frequency']
        z_pr = df_grp['d_Ptotal'].to_numpy(dtype='float64') / scales['Ptotal']
        cols.append(z_vpd * z_sm); names.append('inter_vpd_sm')
        cols.append(z_frq * z_pr); names.append('inter_freq_rain')
    return np.column_stack(cols), names


def vectorized_pixel_ols_slope(pids: np.ndarray, years: np.ndarray, values: np.ndarray, min_yrs: int = 8) -> pd.Series:
    """Compute vectorized per-pixel OLS annual trend slopes."""
    df = pd.DataFrame({'pid': pids, 'yr': years.astype('float64'), 'val': values.astype('float64')})
    g = df.groupby('pid')
    cnt = g['yr'].count()
    ym = g['yr'].mean()
    vm = g['val'].mean()
    df['dy'] = df['yr'] - df['pid'].map(ym)
    df['dv'] = df['val'] - df['pid'].map(vm)
    df['dy2'] = df['dy'] ** 2
    df['dydv'] = df['dy'] * df['dv']
    s_dy2 = df.groupby('pid')['dy2'].sum()
    s_dydv = df.groupby('pid')['dydv'].sum()
    valid = (cnt >= min_yrs) & (s_dy2 > 1e-8)
    slope = pd.Series(np.nan, index=cnt.index, dtype='float64')
    slope.loc[valid] = s_dydv.loc[valid] / s_dy2.loc[valid]
    return slope


def save_trends_nc(path: Path, lat: np.ndarray, lon: np.ndarray, grids: dict[str, np.ndarray], window: int) -> None:
    """Save projected historical S_T trends (10^-3 days degC^-1 yr^-1) to NetCDF."""
    data_vars, encoding = {}, {}
    for k, arr in grids.items():
        data_vars[k] = (('lat', 'lon'), arr, {
            'long_name': f'Modeled historical SOS temperature-sensitivity trend driven by {k}',
            'units': '1e-3 days degC-1 yr-1',
        })
        encoding[k] = {'zlib': True, 'complevel': 4, 'dtype': 'float32'}
    ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            'lat': ('lat', lat, {'standard_name': 'latitude', 'units': 'degrees_north'}),
            'lon': ('lon', lon, {'standard_name': 'longitude', 'units': 'degrees_east'}),
        },
        attrs={
            'title': f'Historical environmental modulation trends of ENF SOS S_T ({window}d)',
            'window_days': int(window),
            'min_years_per_pixel': MIN_YEARS,
            'sign_convention': 'Negative = stronger S_T advance; Positive = weaker S_T advance',
            'crs': 'EPSG:4326',
            'created_utc': datetime.now(timezone.utc).isoformat(),
        },
    )
    ds.to_netcdf(path, encoding=encoding)
    ds.close()


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-path', default=r'path', help='Directory containing input NetCDF files.')
    parser.add_argument('--m1-model-path', default=r'path', help='Method 1 saved model directory.')
    parser.add_argument('--output-path', default=r'path', help='Output directory for environmental modulation results.')
    parser.add_argument('--windows', type=int, nargs='+', default=list(WINDOWS))
    parser.add_argument('--n-boot', type=int, default=N_BOOT)
    args = parser.parse_args(argv)

    if args.input_path == 'path' or args.m1_model_path == 'path' or args.output_path == 'path':
        raise ValueError('Replace the "path" placeholders or pass --input-path, --m1-model-path, and --output-path.')

    in_dir = Path(args.input_path)
    m1_root = Path(args.m1_model_path)
    out_root = Path(args.output_path)
    out_root.mkdir(parents=True, exist_ok=True)
    all_mask_windows = (30, 40, 50, 60)

    features, target, pixel, year, pixels, _ = load_ndvi_samples(
        in_dir, all_mask_windows=all_mask_windows, include_static_in_features=True
    )
    manifest = pd.read_csv(m1_root / 'spatial_pixel_manifest.csv.gz').set_index('pixel_index')
    with xr.open_dataset(in_dir / NDVI_FILES['phenology']) as ref:
        lat_grid = ref.lat.values.copy()
        lon_grid = ref.lon.values.copy()
    grid_shape = (len(lat_grid), len(lon_grid))

    valid_pids = pixels.loc[pixels['valid_year_count'] >= MIN_YEARS, 'pixel_index'].to_numpy()
    keep_rows = np.isin(pixel, valid_pids)
    features, target, pixel, year = features[keep_rows], target[keep_rows], pixel[keep_rows], year[keep_rows]

    pix_age_grp = age_comparison_group(manifest.loc[pixel, 'forest_age_class'].to_numpy())
    pix_block = manifest.loc[pixel, 'block_id'].to_numpy()
    pix_n_yrs = pd.Series(pixel).map(pd.Series(pixel).value_counts()).to_numpy(dtype='float64')
    row_weights_all = 1.0 / pix_n_yrs

    cross_win_net, cross_win_inter, cross_win_panel = [], [], []
    for window in args.windows:
        wi = all_mask_windows.index(window)
        o_dir = out_root / f'SOS_{window}d'
        o_dir.mkdir(parents=True, exist_ok=True)

        predictor = load_sos_model(m1_root / f'SOS_{window}d')
        X_w = features[:, wi, :]
        y_anom, d_anom, d_mean = compute_pixel_anom_and_mean(X_w[:, :len(DYNAMIC_VARS)], target, pixel)
        df_feat = prepare_features(
            pd.DataFrame(np.hstack([d_anom, d_mean, X_w[:, len(DYNAMIC_VARS):]]), columns=WITHIN_BETWEEN_FEATURES),
            predictor.schema,
        )

        # Module 1: Central finite-difference local temperature sensitivity A_it at d_t2m = 0
        A_it = np.empty(len(df_feat), dtype='float32')
        bs = 180000
        for s in range(0, len(df_feat), bs):
            e = min(s + bs, len(df_feat))
            ch_hi, ch_lo = df_feat.iloc[s:e].copy(), df_feat.iloc[s:e].copy()
            ch_hi['d_t2m'] = 0.5
            ch_lo['d_t2m'] = -0.5
            A_it[s:e] = predictor.predict(ch_hi) - predictor.predict(ch_lo)

        df_all = pd.DataFrame({
            'pixel_index': pixel, 'year': year, 'block_id': pix_block, 'age_group': pix_age_grp,
            'weight': row_weights_all, 'A_it': A_it.astype('float64'), 'd_SOS': y_anom.astype('float64'),
            'd_t2m': d_anom[:, 0].astype('float64'), 'd_sm_0_28': d_anom[:, 1].astype('float64'),
            'd_vpd': d_anom[:, 2].astype('float64'), 'd_swdown': d_anom[:, 3].astype('float64'),
            'd_Ptotal': d_anom[:, 4].astype('float64'), 'd_rainfall_frequency': d_anom[:, 5].astype('float64'),
        })

        shared_bounds = {}
        for f in ENV_FACTORS:
            vy = df_all.loc[df_all['age_group'] == 'age_0_120', f'd_{f}']
            vo = df_all.loc[df_all['age_group'] == 'age_120_plus', f'd_{f}']
            shared_bounds[f] = (max(float(vy.quantile(0.05)), float(vo.quantile(0.05))),
                                min(float(vy.quantile(0.95)), float(vo.quantile(0.95))))

        # Module 2 & Module 4: Two-way FE quadratic models
        grad_rows, net_rows = [], []
        fits_no_inter, fits_with_inter, scales_by_grp, inter_boot_store = {}, {}, {}, {}

        for grp in ('age_0_120', 'age_120_plus'):
            sub = df_all.loc[df_all['age_group'] == grp].reset_index(drop=True)
            uniq_b = np.sort(sub['block_id'].unique())
            b_map = {b: i for i, b in enumerate(uniq_b)}
            b_idx = sub['block_id'].map(b_map).to_numpy(dtype='int32')
            n_b = len(uniq_b)
            scales = {f: float(sub[f'd_{f}'].std()) for f in ['t2m'] + ENV_FACTORS}
            scales_by_grp[grp] = scales

            X_q, q_names = build_quadratic_design(sub, scales, with_interactions=False)
            b_pt, b_boot = compute_twoway_fe_boot(
                X_q, sub['A_it'].to_numpy(), sub['year'].to_numpy(),
                sub['pixel_index'].to_numpy(), b_idx, n_b, sub['weight'].to_numpy(),
                n_boot=args.n_boot, seed=SEED + window + (0 if grp == 'age_0_120' else 1000),
            )
            fits_no_inter[grp] = (b_pt, b_boot, q_names)

            X_i, i_names = build_quadratic_design(sub, scales, with_interactions=True)
            bi_pt, bi_boot = compute_twoway_fe_boot(
                X_i, sub['A_it'].to_numpy(), sub['year'].to_numpy(),
                sub['pixel_index'].to_numpy(), b_idx, n_b, sub['weight'].to_numpy(),
                n_boot=args.n_boot, seed=SEED + 500 + window + (0 if grp == 'age_0_120' else 1000),
            )
            fits_with_inter[grp] = (bi_pt, bi_boot, i_names)
            inter_boot_store[(grp, 'vpd_x_sm')] = (bi_pt[-2], bi_boot[:, -2])
            inter_boot_store[(grp, 'freq_x_rain')] = (bi_pt[-1], bi_boot[:, -1])

            for fi, f in enumerate(ENV_FACTORS):
                b1_pt, b2_pt = b_pt[2 * fi], b_pt[2 * fi + 1]
                b1_bt, b2_bt = b_boot[:, 2 * fi], b_boot[:, 2 * fi + 1]
                sc, step = scales[f], ENV_STEP[f]
                lo, hi = shared_bounds[f]
                for d_val in np.linspace(lo, hi, 41):
                    k_pt = (b1_pt / sc + 2.0 * b2_pt * d_val / (sc ** 2)) * step
                    k_bt = (b1_bt / sc + 2.0 * b2_bt * d_val / (sc ** 2)) * step
                    grad_rows.append({
                        'window_days': window, 'age_group': grp, 'factor': f, 'label': ENV_LABEL[f],
                        'step_unit': step, 'deviation': float(d_val), 'local_grad': float(k_pt),
                        'ci_lo': float(np.percentile(k_bt, 2.5)), 'ci_hi': float(np.percentile(k_bt, 97.5)),
                    })

                net_pt = (b1_pt * (hi - lo) / sc) + (b2_pt * (hi ** 2 - lo ** 2) / (sc ** 2))
                net_bt = (b1_bt * (hi - lo) / sc) + (b2_bt * (hi ** 2 - lo ** 2) / (sc ** 2))
                r_net = {
                    'window_days': window, 'age_group': grp, 'factor': f, 'label': ENV_LABEL[f],
                    'shared_lo': lo, 'shared_hi': hi, 'net_change': float(net_pt),
                    'ci_lo': float(np.percentile(net_bt, 2.5)), 'ci_hi': float(np.percentile(net_bt, 97.5)),
                }
                net_rows.append(r_net)
                cross_win_net.append(r_net)

        pd.DataFrame(grad_rows).to_csv(o_dir / '01_local_gradients_summary.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(net_rows).to_csv(o_dir / '02_net_sensitivity_changes.csv', index=False, encoding='utf-8-sig')

        # Simultaneous 95% CI across the 4 interaction terms (max-t bootstrap calibration)
        inter_keys = [
            ('age_0_120', 'vpd_x_sm'), ('age_120_plus', 'vpd_x_sm'),
            ('age_0_120', 'freq_x_rain'), ('age_120_plus', 'freq_x_rain'),
        ]
        z_mat = np.empty((args.n_boot, 4), dtype='float64')
        ses_4 = np.empty(4, dtype='float64')
        for j, k_int in enumerate(inter_keys):
            pt_j, bt_j = inter_boot_store[k_int]
            se_j = float(np.std(bt_j, ddof=1))
            ses_4[j] = se_j
            z_mat[:, j] = np.abs(bt_j - pt_j) / max(se_j, 1e-12)
        q_sim = float(np.percentile(np.max(z_mat, axis=1), 95.0))

        inter_rows = []
        for j, (grp, iname) in enumerate(inter_keys):
            pt_j, bt_j = inter_boot_store[(grp, iname)]
            se_j = ses_4[j]
            row_i = {
                'window_days': window, 'age_group': grp, 'interaction': iname,
                'coef_standardized': float(pt_j), 'se_boot': se_j,
                'p_two_sided': float(2.0 * min(np.mean(bt_j <= 0), np.mean(bt_j >= 0))),
                'pointwise_ci95_lo': float(np.percentile(bt_j, 2.5)),
                'pointwise_ci95_hi': float(np.percentile(bt_j, 97.5)),
                'simultaneous_ci95_lo': float(pt_j - q_sim * se_j),
                'simultaneous_ci95_hi': float(pt_j + q_sim * se_j),
                'significant_simultaneous_95': bool((pt_j - q_sim * se_j > 0) or (pt_j + q_sim * se_j < 0)),
            }
            inter_rows.append(row_i)
            cross_win_inter.append(row_i)
        pd.DataFrame(inter_rows).to_csv(o_dir / '04_interaction_coefficients_and_CI.csv', index=False, encoding='utf-8-sig')

        # 2-D conditional modulation grids masked by >= 30 pixels & >= 3 blocks
        for pair_name, f1, f2, out_csv in [
            ('vpd_x_sm', 'vpd', 'sm_0_28', '04_conditional_VPD_SM_grid.csv'),
            ('freq_x_rain', 'rainfall_frequency', 'Ptotal', '04_conditional_Freq_Rain_grid.csv'),
        ]:
            e1 = np.linspace(*shared_bounds[f1], 21)
            e2 = np.linspace(*shared_bounds[f2], 21)
            c1, c2 = 0.5 * (e1[:-1] + e1[1:]), 0.5 * (e2[:-1] + e2[1:])
            fi1 = ENV_FACTORS.index(f1)
            idx_inter = -2 if pair_name == 'vpd_x_sm' else -1
            step1 = ENV_STEP[f1]

            grid_rows = []
            for grp in ('age_0_120', 'age_120_plus'):
                sub = df_all.loc[df_all['age_group'] == grp]
                bi_pt = fits_with_inter[grp][0]
                s1, s2 = scales_by_grp[grp][f1], scales_by_grp[grp][f2]
                b1, b2, b_int = bi_pt[2 * fi1], bi_pt[2 * fi1 + 1], bi_pt[idx_inter]

                i1 = np.searchsorted(e1, sub[f'd_{f1}'].to_numpy(), side='right') - 1
                i2 = np.searchsorted(e2, sub[f'd_{f2}'].to_numpy(), side='right') - 1
                ok = (i1 >= 0) & (i1 < 20) & (i2 >= 0) & (i2 < 20)
                df_sup = pd.DataFrame({
                    'i1': i1[ok], 'i2': i2[ok],
                    'pid': sub['pixel_index'].to_numpy()[ok],
                    'blk': sub['block_id'].to_numpy()[ok],
                })
                sup_p = df_sup.groupby(['i1', 'i2'])['pid'].nunique()
                sup_b = df_sup.groupby(['i1', 'i2'])['blk'].nunique()
                for r1 in range(20):
                    for r2 in range(20):
                        npix, nblk = int(sup_p.get((r1, r2), 0)), int(sup_b.get((r1, r2), 0))
                        supported = (npix >= 30) and (nblk >= 3)
                        grad_val = (b1 / s1 + 2.0 * b2 * c1[r1] / (s1 ** 2) + b_int * c2[r2] / (s1 * s2)) * step1
                        grid_rows.append({
                            'window_days': window, 'age_group': grp,
                            f'{f1}_center': float(c1[r1]), f'{f2}_center': float(c2[r2]),
                            'n_pixels': npix, 'n_blocks': nblk, 'supported': supported,
                            'cond_grad': float(grad_val) if supported else np.nan,
                        })
            pd.DataFrame(grid_rows).to_csv(o_dir / out_csv, index=False, encoding='utf-8-sig')

        # Module 3: Historical environmental modulation trends of S_T
        contrib_mat = np.zeros((len(df_all), len(ENV_FACTORS)), dtype='float64')
        for grp in ('age_0_120', 'age_120_plus'):
            m_g = (df_all['age_group'] == grp).to_numpy()
            b_pt = fits_no_inter[grp][0]
            for fi, f in enumerate(ENV_FACTORS):
                z = df_all.loc[m_g, f'd_{f}'].to_numpy(dtype='float64') / scales_by_grp[grp][f]
                contrib_mat[m_g, fi] = b_pt[2 * fi] * z + b_pt[2 * fi + 1] * (z ** 2)

        trend_grids, pct_rows = {}, []
        pix_gidx = pixels.set_index('pixel_index')['grid_index']
        for name_t, vals_t in [(f, contrib_mat[:, i]) for i, f in enumerate(ENV_FACTORS)] + [('combined_all5', contrib_mat.sum(axis=1))]:
            slp_s = vectorized_pixel_ols_slope(pixel, year, vals_t, min_yrs=8) * 1000.0
            valid_s = slp_s.dropna()
            pct_rows.append({
                'window_days': window, 'factor': name_t, 'n_valid_pixels': int(len(valid_s)),
                'pct_positive_weaker': float((valid_s > 0).mean() * 100.0),
                'pct_negative_stronger': float((valid_s < 0).mean() * 100.0),
                'mean_trend_1e3': float(valid_s.mean()), 'median_trend_1e3': float(valid_s.median()),
            })
            arr = np.full(grid_shape, np.nan, dtype='float32')
            gidx = pix_gidx.loc[valid_s.index].to_numpy()
            rr, cc = np.unravel_index(gidx, grid_shape)
            arr[rr, cc] = valid_s.to_numpy(dtype='float32')
            trend_grids[name_t] = arr
        save_trends_nc(o_dir / f'03_historical_ST_trends_{window}d.nc', lat_grid, lon_grid, trend_grids, window)
        pd.DataFrame(pct_rows).to_csv(o_dir / '03_historical_trends_percentages.csv', index=False, encoding='utf-8-sig')

        # Module 5: Direct observational panel interaction validation (Delta_SOS ~ dT x dE)
        panel_rows = []
        for grp in ('age_0_120', 'age_120_plus'):
            sub = df_all.loc[df_all['age_group'] == grp].reset_index(drop=True)
            uniq_b = np.sort(sub['block_id'].unique())
            b_map = {b: i for i, b in enumerate(uniq_b)}
            b_idx = sub['block_id'].map(b_map).to_numpy(dtype='int32')
            dt = sub['d_t2m'].to_numpy(dtype='float64')
            cols_p, names_p = [dt], ['d_t2m']
            for f in ENV_FACTORS:
                z = sub[f'd_{f}'].to_numpy(dtype='float64') / scales_by_grp[grp][f]
                cols_p.append(z); names_p.append(f'main_{f}')
                cols_p.append(dt * z); names_p.append(f'dT_x_{f}')
            zv = sub['d_vpd'].to_numpy(dtype='float64') / scales_by_grp[grp]['vpd']
            zs = sub['d_sm_0_28'].to_numpy(dtype='float64') / scales_by_grp[grp]['sm_0_28']
            cols_p.append(zv * zs); names_p.append('vpd_x_sm')
            cols_p.append(dt * zv * zs); names_p.append('dT_x_vpd_x_sm')

            bp_pt, bp_bt = compute_twoway_fe_boot(
                np.column_stack(cols_p), sub['d_SOS'].to_numpy(), sub['year'].to_numpy(),
                sub['pixel_index'].to_numpy(), b_idx, len(uniq_b), sub['weight'].to_numpy(),
                n_boot=args.n_boot, seed=SEED + 2000 + window + (0 if grp == 'age_0_120' else 1000),
            )
            for j, nm in enumerate(names_p):
                if nm == 'd_t2m' or nm.startswith('dT_x_'):
                    rp = {
                        'window_days': window, 'age_group': grp, 'term': nm, 'coef': float(bp_pt[j]),
                        'ci95_lo': float(np.percentile(bp_bt[:, j], 2.5)),
                        'ci95_hi': float(np.percentile(bp_bt[:, j], 97.5)),
                        'p_two_sided': float(2.0 * min(np.mean(bp_bt[:, j] <= 0), np.mean(bp_bt[:, j] >= 0))),
                    }
                    panel_rows.append(rp)
                    cross_win_panel.append(rp)
        pd.DataFrame(panel_rows).to_csv(o_dir / '05_direct_panel_interaction_validation.csv',
                                        index=False, encoding='utf-8-sig')
        LOG.info('[Environmental Modulation %sd] Saved -> %s', window, o_dir)

    pd.DataFrame(cross_win_net).to_csv(out_root / 'summary_net_changes_30_40_50d.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(cross_win_inter).to_csv(out_root / 'summary_interactions_simultaneousCI_30_40_50d.csv',
                                         index=False, encoding='utf-8-sig')
    pd.DataFrame(cross_win_panel).to_csv(out_root / 'summary_direct_panel_validation_30_40_50d.csv',
                                         index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
