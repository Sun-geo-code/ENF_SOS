# -*- coding: utf-8 -*-
"""Shared data loading, spatial blocking, within-between decomposition,
overlap-weighted moment calibration, and weighted first-order ALE utilities."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import BallTree
from sklearn.preprocessing import StandardScaler
import xarray as xr

LOG = logging.getLogger('forest_age_phenology')

IGBP_CODE = 1
NODATA_VALUES = (-9999.0,)
EARTH_RADIUS_KM = 6371.0088

NDVI_FILES = {
    'phenology': 'Northern_MidHighLat_Forest_IGBP_Age_SOS_EOS_30N_90N_0.1deg.nc',
    'meteorology': 'SOS_Preseason_Meteorology_30_40_50_60d.nc',
    'rainfall': 'SOS_Preseason_Rainfall_30_40_50_60d.nc',
    'soil': 'Northern_MidHighLat_Forest_Soil_0.1deg_Global.nc',
}
CSIF_FILES = {
    'csif': 'CSIF_SOS_Forest_2001_2022_30N_90N_0.1deg.nc',
    **NDVI_FILES,
}

DYNAMIC_VARS = ('t2m', 'sm_0_28', 'vpd', 'swdown', 'Ptotal', 'rainfall_frequency')
ANOM_COLS = [f'd_{c}' for c in DYNAMIC_VARS]
MEAN_COLS = [f'mean_{c}' for c in DYNAMIC_VARS]
WITHIN_BETWEEN_FEATURES = ANOM_COLS + MEAN_COLS + ['T_CLAY', 'T_SAND', 'forest_age_class']
BACKGROUND_FEATURES = [
    'mean_t2m', 'mean_vpd', 'mean_sm_0_28', 'mean_swdown',
    'mean_Ptotal', 'mean_rainfall_frequency',
    'T_CLAY', 'T_SAND', 'forest_age_class',
]


def valid_values(values) -> np.ndarray:
    """Return boolean mask of finite values excluding declared nodata sentinels."""
    arr = np.asarray(values)
    return np.isfinite(arr) & ~np.isin(arr, NODATA_VALUES)


def missing_to_nan(values) -> np.ndarray:
    """Convert invalid or sentinel entries to float32 NaN."""
    arr = np.array(values, dtype='float32', copy=True)
    arr[~valid_values(arr)] = np.nan
    return arr


def write_json(path: Path, data: dict) -> None:
    """Atomically write a JSON file with numpy/Path conversion."""
    def conv(v):
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, Path):
            return str(v)
        raise TypeError(type(v).__name__)

    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=conv, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def file_hash(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coordinate_indices(source, target, name: str) -> np.ndarray:
    """Match source grid coordinates onto target coordinates within 1e-6 degrees."""
    index = pd.Index(np.asarray(source)).get_indexer(np.asarray(target), method='nearest', tolerance=1e-6)
    if np.any(index < 0) or len(np.unique(index)) != len(index):
        raise ValueError(f'{name} grid coordinates do not match reference grid')
    return index


def project_blocks(lat: np.ndarray, lon: np.ndarray, size_km: float = 500.0) -> np.ndarray:
    """Assign grid cells to equal-area spatial blocks in EPSG:6933."""
    transformer = Transformer.from_crs('EPSG:4326', 'EPSG:6933', always_xy=True)
    x, y = transformer.transform(lon, lat)
    bx = np.floor(np.asarray(x) / (size_km * 1000.0)).astype('int32')
    by = np.floor(np.asarray(y) / (size_km * 1000.0)).astype('int32')
    return np.array([f'{a}:{b}' for a, b in zip(bx, by)])


def nearest_km(query_pixels: pd.DataFrame, heldout_pixels: pd.DataFrame) -> np.ndarray:
    """Compute great-circle haversine distance (km) to nearest held-out cell center."""
    tree = BallTree(np.deg2rad(heldout_pixels[['lat', 'lon']].to_numpy()), metric='haversine')
    return tree.query(np.deg2rad(query_pixels[['lat', 'lon']].to_numpy()), k=1)[0][:, 0] * EARTH_RADIUS_KM


def age_comparison_group(values) -> np.ndarray:
    """Map 12 GAMI forest-age classes into broad comparison groups (0-120 yr vs 120+ yr)."""
    v = np.asarray(values)
    return np.select(
        [np.isin(v, range(1, 7)), np.isin(v, range(7, 13))],
        ['age_0_120', 'age_120_plus'],
        default='invalid_age',
    )


def regression_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    """Compute sample count, RMSE, MAE, bias (pred - obs), and R2 = 1 - SSE/SST."""
    return {
        'n': int(len(y)),
        'rmse': float(np.sqrt(mean_squared_error(y, pred))),
        'mae': float(mean_absolute_error(y, pred)),
        'bias': float(np.mean(pred - y)),
        'r2': float(r2_score(y, pred)) if len(y) > 1 and np.var(y) > 0 else None,
    }


def compute_pixel_anom_and_mean(arr_dyn: np.ndarray, y: np.ndarray, pids: np.ndarray):
    """Decompose SOS and 6 preseason dynamic variables into within-pixel anomalies and pixel means."""
    df_p = pd.DataFrame(arr_dyn, columns=DYNAMIC_VARS)
    df_p['SOS'] = y
    df_p['pid'] = pids
    means = df_p.groupby('pid')[['SOS'] + list(DYNAMIC_VARS)].transform('mean')
    y_anom = (df_p['SOS'] - means['SOS']).to_numpy(dtype='float32')
    dyn_anom = (df_p[list(DYNAMIC_VARS)] - means[list(DYNAMIC_VARS)]).to_numpy(dtype='float32')
    dyn_mean = means[list(DYNAMIC_VARS)].to_numpy(dtype='float32')
    return y_anom, dyn_anom, dyn_mean


def build_spatial_plan(
    pixels: pd.DataFrame,
    root: Path,
    block_size_km: float = 500.0,
    buffer_km: float = 100.0,
    test_block_fraction: float = 0.20,
    n_folds: int = 5,
    seed: int = 20261013,
    compute_fold_distances: bool = False,
):
    """Partition eligible forest grid cells into 500-km spatial blocks, held-out test blocks,
    a 100-km spatial buffer, and 5 development cross-validation folds."""
    active = pixels[pixels['valid_year_count'] > 0].copy()
    active['block_id'] = project_blocks(active['lat'].to_numpy(), active['lon'].to_numpy(), block_size_km)
    rng = np.random.default_rng(seed)
    blocks = rng.permutation(np.sort(active['block_id'].unique()))
    n_test = max(1, int(round(len(blocks) * test_block_fraction)))
    test_blocks = set(blocks[:n_test])
    is_test = active['block_id'].isin(test_blocks).to_numpy()
    distances = nearest_km(active, active.loc[is_test])
    is_dev = ~is_test & (distances >= buffer_km)
    dev_blocks = np.sort(active.loc[is_dev, 'block_id'].unique())
    fold_blocks = np.array_split(rng.permutation(dev_blocks), n_folds)
    mapping = {b: k for k, grp in enumerate(fold_blocks) for b in grp}
    active['fold'] = active['block_id'].map(mapping).fillna(-1).astype(int)
    active['role'] = np.where(is_test, 'test', np.where(is_dev, 'development', 'buffer'))
    active['distance_to_test_km'] = distances

    cols = ['pixel_index', 'block_id', 'role', 'fold', 'distance_to_test_km']
    val_dists = []
    if compute_fold_distances:
        ids = active['pixel_index'].to_numpy()
        for k in range(n_folds):
            val = active[(active['role'] == 'development') & (active['fold'] == k)]
            d = np.full(len(pixels), np.inf)
            d[ids] = nearest_km(active, val)
            active[f'distance_to_fold_{k}_km'] = d[ids]
            val_dists.append(d)
        cols = cols + [f'distance_to_fold_{k}_km' for k in range(n_folds)]

    full_pixels = pixels.merge(active[cols], on='pixel_index', how='left')
    full_pixels.to_csv(root / 'spatial_pixel_manifest.csv.gz', index=False, compression='gzip')
    write_json(root / 'spatial_definition.json', {
        'crs': 'EPSG:6933',
        'block_size_km': block_size_km,
        'buffer_km': buffer_km,
        'test_blocks': sorted(test_blocks),
        'fold_blocks': [g.tolist() for g in fold_blocks],
        'role_pixels': active['role'].value_counts().to_dict(),
        'seed': seed,
    })

    if not compute_fold_distances:
        return full_pixels

    test = np.zeros(len(pixels), dtype=bool)
    dev = np.zeros(len(pixels), dtype=bool)
    fold = np.full(len(pixels), -1, dtype='int16')
    ids = active['pixel_index'].to_numpy()
    test[ids], dev[ids], fold[ids] = is_test, is_dev, active['fold'].to_numpy()
    return full_pixels, test, dev, fold, val_dists


def load_ndvi_samples(
    input_path: str | Path,
    all_mask_windows: tuple[int, ...] = (30, 40, 50, 60),
    age_reference_year: int = 2020,
    minimum_reference_valid_years: int = 5,
    analysis_start_year: int = 2001,
    include_static_in_features: bool = True,
):
    """Extract strictly masked MODIS NDVI IGBP=1 evergreen needleleaf forest samples (2001-2024)."""
    LOG.info('Loading common masked MODIS NDVI samples from %s...', input_path)
    with ExitStack() as stack:
        ds = {k: stack.enter_context(xr.open_dataset(Path(input_path) / name)) for k, name in NDVI_FILES.items()}
        phen, met, rain, soil = ds['phenology'], ds['meteorology'], ds['rainfall'], ds['soil']
        lat, lon = phen.lat.values, phen.lon.values
        years = phen.time.dt.year.values.astype('int16')

        eligible_year = (
            met.analysis_eligible_year.values.astype(bool)
            & rain.analysis_eligible_year.values.astype(bool)
            & (years >= analysis_start_year)
        )
        ref_valid = (
            valid_values(met.reference_SOS_doy.transpose('lat', 'lon').values)
            & (met.reference_SOS_valid_years.transpose('lat', 'lon').values >= minimum_reference_valid_years)
            & (rain.reference_SOS_valid_years.transpose('lat', 'lon').values >= minimum_reference_valid_years)
        )

        age_idx = int(np.flatnonzero(phen.age_time.dt.year.values == age_reference_year)[0])
        age_labels = phen.age_class_label.values.astype(str).tolist()
        igbp = phen.IGBP.transpose('lat', 'lon').values
        age = phen.forest_age_class.isel(age_time=age_idx).transpose('lat', 'lon').values
        soil = soil.isel(
            lat=coordinate_indices(soil.lat.values, lat, 'soil lat'),
            lon=coordinate_indices(soil.lon.values, lon, 'soil lon'),
        )
        t_clay = soil['T_CLAY'].transpose('lat', 'lon').values
        t_sand = soil['T_SAND'].transpose('lat', 'lon').values
        soil_igbp = soil.IGBP.transpose('lat', 'lon').values

        valid = (
            valid_values(igbp) & (igbp == IGBP_CODE)
            & valid_values(soil_igbp) & (soil_igbp == IGBP_CODE)
            & valid_values(age) & np.isin(age, range(1, 13))
            & valid_values(t_clay) & (t_clay >= 0) & (t_clay <= 100)
            & valid_values(t_sand) & (t_sand >= 0) & (t_sand <= 100)
            & ref_valid
        )
        grid_index = np.flatnonzero(valid.ravel())
        rr, cc = np.unravel_index(grid_index, igbp.shape)
        pixels = pd.DataFrame({
            'pixel_index': np.arange(len(grid_index), dtype='int32'),
            'grid_index': grid_index,
            'lat': lat[rr],
            'lon': lon[cc],
            'forest_age_class': age.ravel()[grid_index].astype('int16'),
            'T_CLAY': t_clay.ravel()[grid_index].astype('float32'),
            'T_SAND': t_sand.ravel()[grid_index].astype('float32'),
            'IGBP': igbp.ravel()[grid_index].astype('int16'),
        })
        static = np.column_stack([
            t_clay.ravel()[grid_index],
            t_sand.ravel()[grid_index],
            age.ravel()[grid_index],
        ]).astype('float32')

        n_win = len(all_mask_windows)
        win_arr = np.asarray(all_mask_windows)
        feat_chunks, y_chunks, pid_chunks, yr_chunks = [], [], [], []
        valid_yr_cnt = np.zeros(len(grid_index), dtype='int16')

        for ti, yr in enumerate(years):
            if not eligible_year[ti]:
                continue
            y = missing_to_nan(phen.SOS.isel(time=ti).transpose('lat', 'lon').values.ravel()[grid_index])
            dyn = np.empty((len(grid_index), n_win, len(DYNAMIC_VARS)), dtype='float32')
            complete = np.ones((len(grid_index), n_win), dtype=bool)
            for fi, name in enumerate(DYNAMIC_VARS):
                src = met if fi < 4 else rain
                vals = src[name].isel(time=ti).sel(window=list(all_mask_windows)).transpose('window', 'lat', 'lon').values
                dyn[:, :, fi] = vals.reshape(n_win, -1)[:, grid_index].T
                if name != 'rainfall_frequency':
                    cnts = (
                        src[name + '_valid_days']
                        .isel(time=ti)
                        .sel(window=list(all_mask_windows))
                        .transpose('window', 'lat', 'lon')
                        .values
                    )
                    dc = cnts.reshape(n_win, -1)[:, grid_index].T
                    complete &= valid_values(dc) & (dc == win_arr)
            dur = rain.window_days.isel(time=ti).sel(window=list(all_mask_windows)).transpose('window', 'lat', 'lon').values
            complete &= (dur.reshape(n_win, -1)[:, grid_index].T == win_arr)
            finite = valid_values(dyn).all(axis=(1, 2))
            plausible = (
                (dyn[:, :, 1] >= 0) & (dyn[:, :, 1] <= 1)
                & (dyn[:, :, 2] >= 0) & (dyn[:, :, 3] >= 0)
                & (dyn[:, :, 4] >= 0) & (dyn[:, :, 5] >= 0) & (dyn[:, :, 5] <= 100)
            ).all(axis=1)
            keep = valid_values(y) & (y >= 0) & (y <= 365) & finite & plausible & complete.all(axis=1)
            ids = np.flatnonzero(keep)
            if len(ids) == 0:
                continue
            if include_static_in_features:
                block = np.empty((len(ids), n_win, len(DYNAMIC_VARS) + 3), dtype='float32')
                block[:, :, :len(DYNAMIC_VARS)] = dyn[ids]
                block[:, :, len(DYNAMIC_VARS):] = static[ids, None, :]
                feat_chunks.append(block)
            else:
                feat_chunks.append(dyn[ids])
            y_chunks.append(y[ids])
            pid_chunks.append(ids.astype('int32'))
            yr_chunks.append(np.full(len(ids), yr, dtype='int16'))
            valid_yr_cnt[ids] += 1

        pixels['valid_year_count'] = valid_yr_cnt
        features = np.concatenate(feat_chunks, axis=0)
        target = np.concatenate(y_chunks, axis=0)
        pixel = np.concatenate(pid_chunks, axis=0)
        year = np.concatenate(yr_chunks, axis=0)
        LOG.info('Loaded %d eligible pixels (%d pixel-year records).', int((valid_yr_cnt > 0).sum()), len(target))
        return features, target, pixel, year, pixels, age_labels


def load_csif_samples(
    input_path: str | Path,
    all_mask_windows: tuple[int, ...] = (30, 40, 50, 60),
    age_reference_year: int = 2020,
    minimum_reference_valid_years: int = 5,
):
    """Extract strictly masked CSIF SOS_mean IGBP=1 samples aligned with preseason meteorology (2001-2022)."""
    LOG.info('Loading common masked CSIF samples from %s...', input_path)
    with ExitStack() as stack:
        ds = {k: stack.enter_context(xr.open_dataset(Path(input_path) / name)) for k, name in CSIF_FILES.items()}
        csif, phen, met, rain, soil = ds['csif'], ds['phenology'], ds['meteorology'], ds['rainfall'], ds['soil']
        lat, lon = phen.lat.values, phen.lon.values

        csif = csif.isel(
            lat=coordinate_indices(csif.lat.values, lat, 'csif lat'),
            lon=coordinate_indices(csif.lon.values, lon, 'csif lon'),
        )
        soil = soil.isel(
            lat=coordinate_indices(soil.lat.values, lat, 'soil lat'),
            lon=coordinate_indices(soil.lon.values, lon, 'soil lon'),
        )

        csif_years = csif.time.dt.year.values.astype('int16')
        met_years = met.time.dt.year.values.astype('int16')
        common_years = np.intersect1d(csif_years, met_years)

        ref_valid = (
            valid_values(met.reference_SOS_doy.transpose('lat', 'lon').values)
            & (met.reference_SOS_valid_years.transpose('lat', 'lon').values >= minimum_reference_valid_years)
            & (rain.reference_SOS_valid_years.transpose('lat', 'lon').values >= minimum_reference_valid_years)
        )

        age_idx = int(np.flatnonzero(phen.age_time.dt.year.values == age_reference_year)[0])
        age_labels = phen.age_class_label.values.astype(str).tolist()
        igbp = phen.IGBP.transpose('lat', 'lon').values
        age = phen.forest_age_class.isel(age_time=age_idx).transpose('lat', 'lon').values
        t_clay = soil['T_CLAY'].transpose('lat', 'lon').values
        t_sand = soil['T_SAND'].transpose('lat', 'lon').values
        soil_igbp = soil.IGBP.transpose('lat', 'lon').values

        valid = (
            valid_values(igbp) & (igbp == IGBP_CODE)
            & valid_values(soil_igbp) & (soil_igbp == IGBP_CODE)
            & valid_values(age) & np.isin(age, range(1, 13))
            & valid_values(t_clay) & (t_clay >= 0) & (t_clay <= 100)
            & valid_values(t_sand) & (t_sand >= 0) & (t_sand <= 100)
            & ref_valid
        )
        grid_index = np.flatnonzero(valid.ravel())
        rr, cc = np.unravel_index(grid_index, igbp.shape)
        pixels = pd.DataFrame({
            'pixel_index': np.arange(len(grid_index), dtype='int32'),
            'grid_index': grid_index,
            'lat': lat[rr],
            'lon': lon[cc],
            'forest_age_class': age.ravel()[grid_index].astype('int16'),
            'T_CLAY': t_clay.ravel()[grid_index].astype('float32'),
            'T_SAND': t_sand.ravel()[grid_index].astype('float32'),
            'IGBP': igbp.ravel()[grid_index].astype('int16'),
        })

        n_win = len(all_mask_windows)
        win_arr = np.asarray(all_mask_windows)
        dyn_chunks, y_chunks, pid_chunks, yr_chunks = [], [], [], []
        valid_yr_cnt = np.zeros(len(grid_index), dtype='int16')

        for yr in common_years:
            ci = int(np.flatnonzero(csif_years == yr)[0])
            mi = int(np.flatnonzero(met_years == yr)[0])
            y = missing_to_nan(csif['SOS_mean'].isel(time=ci).transpose('lat', 'lon').values.ravel()[grid_index])
            dyn = np.empty((len(grid_index), n_win, len(DYNAMIC_VARS)), dtype='float32')
            complete = np.ones((len(grid_index), n_win), dtype=bool)
            for fi, name in enumerate(DYNAMIC_VARS):
                src = met if fi < 4 else rain
                vals = src[name].isel(time=mi).sel(window=list(all_mask_windows)).transpose('window', 'lat', 'lon').values
                dyn[:, :, fi] = vals.reshape(n_win, -1)[:, grid_index].T
                if name != 'rainfall_frequency':
                    cnts = (
                        src[name + '_valid_days']
                        .isel(time=mi)
                        .sel(window=list(all_mask_windows))
                        .transpose('window', 'lat', 'lon')
                        .values
                    )
                    dc = cnts.reshape(n_win, -1)[:, grid_index].T
                    complete &= valid_values(dc) & (dc == win_arr)
            dur = rain.window_days.isel(time=mi).sel(window=list(all_mask_windows)).transpose('window', 'lat', 'lon').values
            complete &= (dur.reshape(n_win, -1)[:, grid_index].T == win_arr)
            finite = valid_values(dyn).all(axis=(1, 2))
            plausible = (
                (dyn[:, :, 1] >= 0) & (dyn[:, :, 1] <= 1)
                & (dyn[:, :, 2] >= 0) & (dyn[:, :, 3] >= 0)
                & (dyn[:, :, 4] >= 0) & (dyn[:, :, 5] >= 0) & (dyn[:, :, 5] <= 100)
            ).all(axis=1)
            keep = valid_values(y) & (y >= 0) & (y <= 365) & finite & plausible & complete.all(axis=1)
            ids = np.flatnonzero(keep)
            if len(ids) == 0:
                continue
            dyn_chunks.append(dyn[ids])
            y_chunks.append(y[ids])
            pid_chunks.append(ids.astype('int32'))
            yr_chunks.append(np.full(len(ids), yr, dtype='int16'))
            valid_yr_cnt[ids] += 1

        pixels['valid_year_count'] = valid_yr_cnt
        return (
            np.concatenate(dyn_chunks, axis=0),
            np.concatenate(y_chunks, axis=0),
            np.concatenate(pid_chunks, axis=0),
            np.concatenate(yr_chunks, axis=0),
            pixels,
            age_labels,
        )


def compute_ow_calibrated_weights(df: pd.DataFrame, cov_cols: list[str], lam: float = 10.0):
    """Compute overlap weights followed by L2-penalized KL-divergence moment calibration.

    Balances first and second moments of covariates (and first moments of binary indicators
    such as continental indicator `is_na`) between `age_0_120` and `age_120_plus`.
    Returns normalized group weights summing to 1 within each group and diagnostics (max_smd, ESS).
    """
    g = (df['age_group'] == 'age_120_plus').to_numpy(dtype=int)
    X_raw = df[cov_cols].to_numpy(dtype='float64')
    cont_mask = np.array([len(np.unique(X_raw[:, j])) > 2 for j in range(X_raw.shape[1])])

    X_std = StandardScaler().fit_transform(X_raw)
    X_ps = np.hstack([X_std, X_std[:, cont_mask] ** 2]) if np.any(cont_mask) else X_std
    clf = LogisticRegression(C=1.0, max_iter=1000)
    clf.fit(X_ps, g)
    e1 = np.clip(clf.predict_proba(X_ps)[:, 1], 1e-4, 1.0 - 1e-4)
    w_init = np.where(g == 0, e1, 1.0 - e1)

    idx0, idx1 = np.flatnonzero(g == 0), np.flatnonzero(g == 1)
    p0_init = w_init[idx0] / w_init[idx0].sum()
    p1_init = w_init[idx1] / w_init[idx1].sum()

    mix_mean = 0.5 * (p0_init @ X_raw[idx0] + p1_init @ X_raw[idx1])
    mix_var = 0.5 * (
        p0_init @ ((X_raw[idx0] - mix_mean) ** 2) + p1_init @ ((X_raw[idx1] - mix_mean) ** 2)
    )
    mix_sd = np.sqrt(np.maximum(mix_var, 1e-12))
    Z = (X_raw - mix_mean) / mix_sd
    Phi = np.hstack([Z, Z[:, cont_mask] ** 2]) if np.any(cont_mask) else Z
    tau = 0.5 * (p0_init @ Phi[idx0] + p1_init @ Phi[idx1])

    def solve_group(Phi_g: np.ndarray, p_init: np.ndarray) -> np.ndarray:
        if lam <= 0.0:
            return p_init
        log_p = np.log(np.maximum(p_init, 1e-300))

        def obj_grad(theta):
            u = log_p + Phi_g @ theta
            m = np.max(u)
            eu = np.exp(u - m)
            s = np.sum(eu)
            p = eu / s
            val = m + np.log(s) - np.dot(tau, theta) + 0.5 / lam * np.dot(theta, theta)
            grad = (p @ Phi_g) - tau + theta / lam
            return val, grad

        res = minimize(
            obj_grad,
            np.zeros(Phi_g.shape[1]),
            jac=True,
            method='L-BFGS-B',
            options={'maxiter': 400, 'ftol': 1e-10},
        )
        u = log_p + Phi_g @ res.x
        u -= np.max(u)
        eu = np.exp(u)
        return eu / np.sum(eu)

    p0 = solve_group(Phi[idx0], p0_init)
    p1 = solve_group(Phi[idx1], p1_init)
    w = np.zeros(len(df), dtype='float64')
    w[idx0], w[idx1] = p0, p1

    max_smd = float(np.max(np.abs((p0 @ X_raw[idx0]) - (p1 @ X_raw[idx1])) / mix_sd))
    diag = {
        'max_smd': max_smd,
        'ess_young': float(1.0 / np.sum(p0 ** 2)),
        'ess_old': float(1.0 / np.sum(p1 ** 2)),
    }
    return w, diag


def weighted_ale(
    bin_idx: np.ndarray,
    diffs: np.ndarray,
    weights: np.ndarray,
    edges: np.ndarray,
    baseline_mean: float = 0.0,
):
    """Assemble weighted first-order ALE curve from precomputed local differences.

    Implements Eq. (2): accumulates weighted mean bin differences, centers the
    uncentered ALE curve by its weight-averaged bin-midpoint mean C_g, and
    anchors the curve by adding the group's weighted mean S_T (baseline_mean).
    """
    k = len(edges) - 1
    w_sum = np.bincount(bin_idx, weights=weights, minlength=k)
    wd_sum = np.bincount(bin_idx, weights=weights * diffs, minlength=k)
    valid = w_sum > 0
    mean_d = np.zeros(k, dtype='float64')
    mean_d[valid] = wd_sum[valid] / w_sum[valid]
    acc = np.concatenate([[0.0], np.cumsum(mean_d)])
    ale_mid = 0.5 * (acc[:-1] + acc[1:])
    center = float(np.sum(ale_mid[valid] * w_sum[valid]) / np.sum(w_sum[valid]))
    return ale_mid - center + baseline_mean, valid
