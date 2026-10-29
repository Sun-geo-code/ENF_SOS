"""Train the 30-, 40- and 50-day ENF SOS XGBoost models.

Replace the two 'path' placeholders in RunConfig, or pass --input-path and
--output-path. Running this file directly trains all three windows using
100 Optuna trials and five spatial-temporal validation folds per window.
The original common-sample screening also requires valid 60-day inputs;
no 60-day model is fitted. See README.md for the data contract and protocol.
--audit-only checks samples and partitions without fitting models.
--smoke uses a small real-data subset and temporary outputs only.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory

import numpy as np
import optuna
import pandas as pd
from pyproj import Transformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import BallTree
import xarray as xr
import xgboost as xgb

from sos_model_io import load_sos_model, prepare_features
import sos_fast_training as fast_training
from fixed_preseason_training import reference_schema, validate_fixed_preseason, validate_window_endpoint

VERSION = '3.0.0-public-30-40-50'
TRAINING_MODULE_ID = 'enf_sos_spatiotemporal'
IGBP_CODE = 1
NODATA_VALUES = (-9999.0,)
MASK_RULE = ('IGBP=1 only; finite static factors and valid age category; '
             'reject NaN, Inf and -9999 in SOS and every input; '
             'all 30/40/50/60d windows physically valid with full daily coverage; '
             'fixed full-period 2001-2024 reference calendar with >=5 valid reference years; analysis_eligible_year=1 and year>=2001; held-out outcomes participate in calendar construction; '
             'static failure removes pixel, annual failure removes pixel-year across all windows.')
FILES = {
    'phenology': 'Northern_MidHighLat_Forest_IGBP_Age_SOS_EOS_30N_90N_0.1deg.nc',
    'meteorology': 'SOS_Preseason_Meteorology_30_40_50_60d.nc',
    'rainfall': 'SOS_Preseason_Rainfall_30_40_50_60d.nc',
    'soil': 'Northern_MidHighLat_Forest_Soil_0.1deg_Global.nc',
}
DYNAMIC = ('t2m', 'sm_0_28', 'vpd', 'swdown', 'Ptotal', 'rainfall_frequency')
EARTH_RADIUS_KM = 6371.0088
LOG = logging.getLogger('SOS_XGBoost')


def capture_source_sha256():
    """启动时记录源码指纹；源文件改名或不可读不影响模型训练和保存。"""
    source = globals().get('__file__')
    if not source:
        return None
    try:
        return hashlib.sha256(Path(source).read_bytes()).hexdigest()
    except OSError as error:
        LOG.warning('源码指纹未记录，训练仍可继续：%s', error)
        return None


SOURCE_CODE_SHA256 = capture_source_sha256()


@dataclass(frozen=True)
class RunConfig:
    # Replace with the directory containing the four processed NetCDF files.
    input_path: str = r'path'
    # Replace with a separate directory for the fitted models and metrics.
    model_save_path: str = r'path'
    windows: tuple = (30, 40, 50)  # Models to fit.
    eligibility_windows: tuple = (30, 40, 50, 60)  # Original shared-sample mask.
    protocols: tuple = ('spatiotemporal',)
    age_reference_year: int = 2020
    reference_start_year: int = 2001
    reference_end_year: int = 2024
    reference_scope: str = 'full_study_period'
    minimum_reference_valid_years: int = 5
    analysis_start_year: int = 2001
    include_organic_carbon: bool = False
    n_trials: int = 100
    n_folds: int = 5
    max_boost_rounds: int = 5000
    early_stopping_rounds: int = 100
    seed: int = 20261013
    device: str = 'cuda'  # Use --device cpu when CUDA is unavailable.
    n_jobs: int = max(1, min(8, (os.cpu_count() or 2) - 1))
    block_size_km: float = 500.0
    buffer_km: float = 100.0
    test_block_fraction: float = .20
    temporal_test_start_year: int = 2020
    temporal_gap_years: int = 1
    inner_temporal_gap_years: int = 1
    prediction_batch_rows: int = 100000
    max_pixels: int | None = None
    smoke: bool = False


CONFIG = RunConfig()


def valid_values(values):
    values = np.asarray(values)
    return np.isfinite(values) & ~np.isin(values, NODATA_VALUES)


def missing_to_nan(values):
    values = np.array(values, dtype='float32', copy=True)
    values[~valid_values(values)] = np.nan
    return values


def schema_for(config, age_labels):
    names = list(DYNAMIC) + ['T_CLAY', 'T_SAND']
    if config.include_organic_carbon:
        names.append('T_OC')
    names.append('forest_age_class')
    return {
        'feature_names': names, 'categories': {'forest_age_class': list(range(1, 13))},
        'age_class_labels': dict(zip(map(str, range(1, 13)), map(str, age_labels))),
        'forest_type': 'Evergreen needleleaf forest', 'igbp_code': IGBP_CODE,
        'age_reference_year': config.age_reference_year,
        'units': {'t2m': 'K', 'sm_0_28': 'm3 m-3', 'vpd': 'kPa', 'swdown': 'W m-2',
                  'Ptotal': 'mm (mean daily amount)', 'rainfall_frequency': '%',
                  'T_CLAY': '%', 'T_SAND': '%', 'T_OC': '%',
                  'forest_age_class': 'category, not age in years'},
        'nodata_values': list(NODATA_VALUES), 'mask_rule': MASK_RULE,
        'training_windows_days': list(config.windows),
        'eligibility_windows_days': list(config.eligibility_windows),
        'target': 'SOS', 'target_units': 'day of year',
        'feature_window': '[fixed pixel-wise SOS reference date - N days, fixed reference date), endpoint excluded',
        'preseason_reference': reference_schema(config),
        'interpretation': ('Retrospective association for IGBP=1 using a fixed 2001-2024 full-period phenology calendar '
                           'and static 2020 age map; held-out phenology contributes to the calendar, so preprocessing is not independent; '
                           'not an operational forecast or causal effect.'),
    }


def source_signature(config):
    result = {'version': VERSION, 'igbp_code': IGBP_CODE, 'windows': config.eligibility_windows,
              'age_reference_year': config.age_reference_year,
              'include_organic_carbon': config.include_organic_carbon,
              'max_pixels': config.max_pixels, 'seed': config.seed,
              'mask_rule': MASK_RULE, 'preseason_reference': reference_schema(config), 'sources': {}}
    for key, name in FILES.items():
        path = Path(config.input_path) / name
        stat = path.stat()
        result['sources'][key] = {'path': str(path.resolve()), 'size': stat.st_size,
                                  'mtime_ns': stat.st_mtime_ns}
    return result


def write_json(path, data):
    def convert(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(type(value).__name__)
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=convert,
                                    allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def signature_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def coordinate_indices(source, target, name):
    source, target = np.asarray(source), np.asarray(target)
    if len(np.unique(source)) != len(source):
        raise ValueError(f'{name} 源坐标重复')
    index = pd.Index(source).get_indexer(target, method='nearest', tolerance=1e-6)
    if np.any(index < 0) or len(np.unique(index)) != len(index):
        raise ValueError(f'{name} 网格不匹配，禁止静默插值或重复匹配')
    return index


def project_blocks(lat, lon, size_km):
    transformer = Transformer.from_crs('EPSG:4326', 'EPSG:6933', always_xy=True)
    x, y = transformer.transform(lon, lat)
    bx = np.floor(np.asarray(x) / (size_km * 1000)).astype('int32')
    by = np.floor(np.asarray(y) / (size_km * 1000)).astype('int32')
    return np.array([f'{a}:{b}' for a, b in zip(bx, by)])


@dataclass
class Samples:
    features: np.ndarray  # 内存映射，样本 × 窗口 × 特征。
    target: np.ndarray
    pixel: np.ndarray
    year: np.ndarray
    pixels: pd.DataFrame
    schema: dict
    metadata: dict

    def close(self):
        """显式释放内存映射，特别用于 Windows 临时目录检查。"""
        for array in (self.features, self.target, self.pixel, self.year):
            mapping = getattr(array, '_mmap', None)
            if mapping is not None:
                mapping.close()


def read_cache(directory):
    meta = json.loads((directory / 'cache_metadata.json').read_text(encoding='utf-8'))
    count = meta['n_samples']
    return Samples(np.load(directory / 'features.npy', mmap_mode='r')[:count],
                   np.load(directory / 'target.npy', mmap_mode='r')[:count],
                   np.load(directory / 'pixel.npy', mmap_mode='r')[:count],
                   np.load(directory / 'year.npy', mmap_mode='r')[:count],
                   pd.read_csv(directory / 'pixels.csv'), meta['schema'], meta)


def build_samples(config, root):
    signature = source_signature(config)
    digest = signature_hash(signature)
    cache = root / 'sample_cache' / digest[:16]
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / 'cache_metadata.json'
    if manifest.exists():
        old = json.loads(manifest.read_text(encoding='utf-8'))
        if old['source_signature_hash'] != digest:
            raise RuntimeError('缓存签名不一致')
        LOG.info('复用共同样本缓存: %s', cache)
        return read_cache(cache)
    with ExitStack() as stack:
        ds = {key: stack.enter_context(xr.open_dataset(Path(config.input_path) / name)) for key, name in FILES.items()}
        phen, met, rain, soil = (ds[k] for k in FILES)
        lat, lon = phen.lat.values, phen.lon.values
        years = phen.time.dt.year.values.astype('int16')
        if len(np.unique(years)) != len(years) or not np.all(np.diff(years) > 0):
            raise ValueError('SOS 必须每年一层且按年份递增')
        for name, data in [('meteorology', met), ('rainfall', rain)]:
            if not np.array_equal(data.time.values, phen.time.values):
                raise ValueError(f'{name} 的时间坐标与 SOS 不一致')
            for axis, coordinates in [('lat', lat), ('lon', lon)]:
                if not np.array_equal(coordinate_indices(data[axis].values, coordinates, name + axis), np.arange(len(coordinates))):
                    raise ValueError(f'{name} 网格顺序不一致')
            if not set(config.eligibility_windows).issubset(set(data.window.values.tolist())):
                raise ValueError(f'{name} 缺少指定窗口')
        eligible_year, reference, reference_valid = validate_fixed_preseason(phen, met, rain, 'SOS', config)
        age_index = np.flatnonzero(phen.age_time.dt.year.values == config.age_reference_year)
        if len(age_index) != 1:
            raise ValueError('必须存在唯一的 2020 年年龄图')
        labels = phen.age_class_label.values.astype(str).tolist()
        if len(labels) != 12:
            raise ValueError('预期 12 个 GAMI 年龄组')
        schema = schema_for(config, labels)
        igbp = phen.IGBP.transpose('lat', 'lon').values
        age = phen.forest_age_class.isel(age_time=int(age_index[0])).transpose('lat', 'lon').values
        soil = soil.isel(lat=coordinate_indices(soil.lat.values, lat, 'soil lat'),
                         lon=coordinate_indices(soil.lon.values, lon, 'soil lon'))
        soil_names = ['T_CLAY', 'T_SAND'] + (['T_OC'] if config.include_organic_carbon else [])
        soil_arrays = {name: soil[name].transpose('lat', 'lon').values for name in soil_names}
        soil_igbp = soil.IGBP.transpose('lat', 'lon').values
        valid = (valid_values(igbp) & (igbp == IGBP_CODE)
                 & valid_values(soil_igbp) & (soil_igbp == IGBP_CODE)
                 & valid_values(age) & np.isin(age, range(1, 13)))
        if not np.array_equal(soil.IGBP.transpose('lat', 'lon').values[valid], igbp[valid]):
            raise ValueError('土壤文件与物候文件的 IGBP 分类不一致')
        for values in soil_arrays.values():
            valid &= valid_values(values) & (values >= 0) & (values <= 100)
        valid &= reference_valid
        valid &= (valid_values(lat) & (np.abs(lat) <= 90))[:, None]
        valid &= (valid_values(lon) & (np.abs(lon) <= 180))[None, :]
        static_audit = {'igbp1_pixels_before_mask': int((igbp == IGBP_CODE).sum()),
                        'igbp1_static_valid_pixels': int(valid.sum())}
        grid_index = np.flatnonzero(valid.ravel())
        if config.max_pixels is not None and len(grid_index) > config.max_pixels:
            # smoke 先覆盖空间块再补抽像元；不用于正式性能估计。
            rng = np.random.default_rng(config.seed)
            rr, cc = np.unravel_index(grid_index, igbp.shape)
            blocks = project_blocks(lat[rr], lon[cc], config.block_size_km)
            order = rng.permutation(len(grid_index))
            _, first = np.unique(blocks[order], return_index=True)
            chosen = order[first]
            if len(chosen) >= config.max_pixels:
                chosen = rng.choice(chosen, config.max_pixels, replace=False)
            else:
                pool = np.setdiff1d(np.arange(len(grid_index)), chosen)
                chosen = np.r_[chosen, rng.choice(pool, config.max_pixels - len(chosen), replace=False)]
            grid_index = np.sort(grid_index[chosen])
        if not len(grid_index):
            raise ValueError('无有效森林/年龄/土壤像元')
        rr, cc = np.unravel_index(grid_index, igbp.shape)
        pixels = pd.DataFrame({'pixel_index': np.arange(len(grid_index)), 'grid_index': grid_index,
                               'lat': lat[rr], 'lon': lon[cc],
                               'forest_age_class': age.ravel()[grid_index].astype('int16'),
                               'IGBP': igbp.ravel()[grid_index].astype('int16')})
        static = np.column_stack([soil_arrays[n].ravel()[grid_index] for n in soil_names]
                                 + [age.ravel()[grid_index]]).astype('float32')
        max_rows = len(grid_index) * int(eligible_year.sum())
        shapes = {'features': (max_rows, len(config.eligibility_windows), len(schema['feature_names'])),
                  'target': (max_rows,), 'pixel': (max_rows,), 'year': (max_rows,)}
        types = {'features': 'float32', 'target': 'float32', 'pixel': 'int32', 'year': 'int16'}
        arrays = {n: np.lib.format.open_memmap(cache / (n + '.npy'), mode='w+', dtype=types[n], shape=shapes[n]) for n in shapes}
        for array in arrays.values():
            stack.callback(array._mmap.close)  # 无有效记录等异常时也释放Windows文件映射。
        cursor, audit = 0, []
        valid_year_count = np.zeros(len(grid_index), dtype='int16')
        for ti, year in enumerate(years):
            if not eligible_year[ti]:
                audit.append({'year': int(year), 'static_valid_pixels': len(grid_index),
                              'common_valid_samples': 0, 'excluded_reference_period': True})
                LOG.info('参考期/非分析年 %s：不进入训练或评价。', year)
                continue
            validate_window_endpoint(met, rain, 'SOS', ti, year, reference)
            y = missing_to_nan(phen.SOS.isel(time=ti).transpose('lat', 'lon').values.ravel()[grid_index])
            for data in (met, rain):
                other = missing_to_nan(data.SOS.isel(time=ti).transpose('lat', 'lon').values.ravel()[grid_index])
                if not np.allclose(y, other, atol=1e-5, rtol=0, equal_nan=True):
                    raise ValueError(f'{year}: 季前文件所用 SOS 与输出不一致')
            dynamic = np.empty((len(grid_index), len(config.eligibility_windows), len(DYNAMIC)), dtype='float32')
            complete = np.ones((len(grid_index), len(config.eligibility_windows)), dtype=bool)
            for fi, name in enumerate(DYNAMIC):
                source = met if name in DYNAMIC[:4] else rain
                values = source[name].isel(time=ti).sel(window=list(config.eligibility_windows)).transpose('window', 'lat', 'lon').values
                dynamic[:, :, fi] = values.reshape(len(config.eligibility_windows), -1)[:, grid_index].T
                if name != 'rainfall_frequency':
                    counts = source[name + '_valid_days'].isel(time=ti).sel(window=list(config.eligibility_windows)).transpose('window', 'lat', 'lon').values
                    day_counts = counts.reshape(len(config.eligibility_windows), -1)[:, grid_index].T
                    complete &= valid_values(day_counts) & (day_counts == np.asarray(config.eligibility_windows))
            duration = rain.window_days.isel(time=ti).sel(window=list(config.eligibility_windows)).transpose('window', 'lat', 'lon').values
            complete &= duration.reshape(len(config.eligibility_windows), -1)[:, grid_index].T == np.asarray(config.eligibility_windows)
            finite = valid_values(dynamic).all(axis=(1, 2))
            plausible = ((dynamic[:, :, 1] >= 0) & (dynamic[:, :, 1] <= 1)
                         & (dynamic[:, :, 2] >= 0) & (dynamic[:, :, 3] >= 0)
                         & (dynamic[:, :, 4] >= 0) & (dynamic[:, :, 5] >= 0)
                         & (dynamic[:, :, 5] <= 100)).all(axis=1)
            keep = valid_values(y) & (y >= 0) & (y <= 365) & finite & plausible & complete.all(axis=1)
            ids = np.flatnonzero(keep)
            stop = cursor + len(ids)
            arrays['features'][cursor:stop, :, :len(DYNAMIC)] = dynamic[ids]
            arrays['features'][cursor:stop, :, len(DYNAMIC):] = static[ids, None, :]
            arrays['target'][cursor:stop], arrays['pixel'][cursor:stop], arrays['year'][cursor:stop] = y[ids], ids, year
            valid_year_count[ids] += 1
            audit.append({'year': int(year), 'static_valid_pixels': len(grid_index), 'common_valid_samples': len(ids),
                          'incomplete_any_window': int((~complete.all(axis=1)).sum()),
                          'missing_dynamic_any_window': int((~finite).sum()),
                          'missing_or_invalid_sos': int((~(valid_values(y) & (y >= 0) & (y <= 365))).sum()),
                          'implausible_dynamic_any_window': int((~plausible).sum())})
            LOG.info('共同样本 %s: %s / %s', year, len(ids), len(grid_index))
            cursor = stop
        if not cursor:
            raise ValueError('四个窗口无共同有效样本')
        for array in arrays.values():
            array.flush()
        pixels['valid_year_count'] = valid_year_count
        pixels.to_csv(cache / 'pixels.csv', index=False)
        pd.DataFrame(audit).to_csv(cache / 'sample_qc.csv', index=False)
        metadata = {'n_samples': cursor, 'allocated_rows': max_rows, 'schema': schema,
                    'years': years[eligible_year].tolist(), 'input_years': years.tolist(),
                    'excluded_reference_years': years[~eligible_year].tolist(),
                    'preseason_reference': reference_schema(config), 'lat': lat.tolist(), 'lon': lon.tolist(), 'windows': config.eligibility_windows,
                    'source_signature': signature, 'source_signature_hash': digest, 'cache_path': str(cache),
                    'static_mask_audit': static_audit, 'annual_mask_audit': audit,
                    'common_sample_rule': MASK_RULE}
        write_json(manifest, metadata)
        del arrays
    return read_cache(cache)


def nearest_km(query_pixels, heldout_pixels):
    if not len(heldout_pixels):
        raise ValueError('留出像元为空')
    tree = BallTree(np.deg2rad(heldout_pixels[['lat', 'lon']].to_numpy()), metric='haversine')
    return tree.query(np.deg2rad(query_pixels[['lat', 'lon']].to_numpy()), k=1)[0][:, 0] * EARTH_RADIUS_KM


@dataclass
class SpatialPlan:
    pixels: pd.DataFrame
    test: np.ndarray
    development: np.ndarray
    fold: np.ndarray
    validation_distances: list
    test_distance: np.ndarray


def spatial_plan(samples, config, directory):
    pixels = samples.pixels.copy()
    active = pixels[pixels.valid_year_count > 0].copy()
    active['block_id'] = project_blocks(active.lat.to_numpy(), active.lon.to_numpy(), config.block_size_km)
    rng = np.random.default_rng(config.seed)
    blocks = rng.permutation(np.sort(active.block_id.unique()))
    n_test = max(1, int(round(len(blocks) * config.test_block_fraction)))
    if len(blocks) - n_test < config.n_folds:
        raise ValueError('空间块不足以建立测试区及验证折')
    test_blocks = set(blocks[:n_test])
    is_test = active.block_id.isin(test_blocks).to_numpy()
    distances = nearest_km(active, active.loc[is_test])
    is_dev = ~is_test & (distances >= config.buffer_km)
    dev_blocks = np.sort(active.loc[is_dev, 'block_id'].unique())
    if len(dev_blocks) < config.n_folds:
        raise ValueError('测试缓冲后开发区空间块不足')
    fold_blocks = np.array_split(rng.permutation(dev_blocks), config.n_folds)
    mapping = {block: k for k, group in enumerate(fold_blocks) for block in group}
    active['fold'] = active.block_id.map(mapping).fillna(-1).astype(int)
    active['role'] = np.where(is_test, 'test', np.where(is_dev, 'development', 'buffer'))
    active['distance_to_test_km'] = distances
    test = np.zeros(len(pixels), dtype=bool)
    dev = test.copy()
    fold = np.full(len(pixels), -1, dtype='int16')
    test_distance = np.full(len(pixels), np.inf)
    ids = active.pixel_index.to_numpy()
    test[ids], dev[ids], fold[ids], test_distance[ids] = is_test, is_dev, active.fold, distances
    validation_distances = []
    for k in range(config.n_folds):
        validation = active[(active.role == 'development') & (active.fold == k)]
        distance = np.full(len(pixels), np.inf)
        distance[ids] = nearest_km(active, validation)
        active[f'distance_to_fold_{k}_km'] = distance[ids]
        validation_distances.append(distance)
    columns = ['pixel_index', 'block_id', 'role', 'fold', 'distance_to_test_km'] + [f'distance_to_fold_{k}_km' for k in range(config.n_folds)]
    pixels = pixels.merge(active[columns], on='pixel_index', how='left')
    pixels.to_csv(directory / 'spatial_pixel_manifest.csv.gz', index=False, compression='gzip')
    write_json(directory / 'spatial_definition.json', {
        'crs': 'EPSG:6933', 'block_size_km': config.block_size_km, 'buffer_km': config.buffer_km,
        'distance': 'Haversine to nearest held-out active forest pixel; spherical Earth radius 6371.0088 km',
        'block_scale_status': 'Configurable starting values; not estimated autocorrelation ranges',
        'test_blocks': sorted(test_blocks), 'fold_blocks': [g.tolist() for g in fold_blocks],
        'role_pixels': active.role.value_counts().to_dict(), 'seed': config.seed})
    return SpatialPlan(pixels, test, dev, fold, validation_distances, test_distance)


def temporal_folds(years, n_folds, gap):
    ordered = np.sort(np.unique(years))
    initial = gap + 2  # 最早一折至少有两年训练数据，另留完整时间间隔。
    if len(ordered) < initial + n_folds:
        raise ValueError('年份不足以同时保留至少两年训练、时间间隔和指定验证折')
    groups = np.array_split(ordered[initial:], n_folds)
    result = []
    for validation in groups:
        train = np.unique(np.asarray(years)[np.asarray(years) < int(validation.min()) - gap])
        if not len(train):
            raise ValueError('时间间隔后训练年份为空')
        result.append((train, validation))
    return result


def feature_frame(samples, wi, rows):
    return prepare_features(pd.DataFrame(np.asarray(samples.features[rows, wi, :]),
                                         columns=samples.schema['feature_names']), samples.schema)


def model_parameters(config):
    return {'objective': 'reg:squarederror', 'eval_metric': 'rmse', 'tree_method': 'hist',
            'enable_categorical': True, 'device': config.device, 'n_jobs': config.n_jobs,
            'random_state': config.seed, 'max_bin': 256}


def regression_metrics(y, prediction):
    return {'n': len(y), 'rmse_days': float(np.sqrt(mean_squared_error(y, prediction))),
            'mae_days': float(mean_absolute_error(y, prediction)), 'bias_days': float(np.mean(prediction - y)),
            'r2': float(r2_score(y, prediction)) if len(y) > 1 and np.var(y) > 0 else None}


def predict_batches(model, samples, wi, rows, config):
    result = np.empty(len(rows), dtype='float32')
    for start in range(0, len(rows), config.prediction_batch_rows):
        stop = min(start + config.prediction_batch_rows, len(rows))
        result[start:stop] = model.predict(feature_frame(samples, wi, rows[start:stop]))
    return result


def protocol_masks(samples, plan, config, protocol='spatiotemporal'):
    if protocol != 'spatiotemporal':
        raise ValueError('常绿针叶林仅运行时空联合协议')
    pid, year = samples.pixel, samples.year
    development = (year >= config.analysis_start_year) & (year < config.temporal_test_start_year - config.temporal_gap_years) & plan.development[pid]
    test = (year >= max(config.analysis_start_year, config.temporal_test_start_year)) & plan.test[pid]
    folds, descriptions = [], []
    for k, (train_years, valid_years) in enumerate(
            temporal_folds(np.unique(year[development]), config.n_folds, config.inner_temporal_gap_years)):
        train = development & (plan.fold[pid] != k) & (plan.validation_distances[k][pid] >= config.buffer_km)
        train &= np.isin(year, train_years)
        validation = development & (plan.fold[pid] == k) & np.isin(year, valid_years)
        ti, vi = np.flatnonzero(train), np.flatnonzero(validation)
        if not len(ti) or not len(vi):
            raise ValueError(f'fold {k}: 训练或验证为空')
        if np.any(test[ti]) or np.any(test[vi]) or np.intersect1d(pid[ti], pid[vi]).size:
            raise AssertionError('训练/验证/测试空间隔离失败')
        if np.any(plan.validation_distances[k][pid[ti]] < config.buffer_km):
            raise AssertionError('训练/验证空间缓冲失败')
        if year[ti].max() >= year[vi].min() - config.inner_temporal_gap_years:
            raise AssertionError('训练/验证时间隔离失败')
        folds.append((ti, vi))
        descriptions.append({'fold': k, 'n_train': len(ti), 'n_validation': len(vi),
                             'train_years': np.unique(year[ti]).tolist(),
                             'validation_years': np.unique(year[vi]).tolist()})
    if not development.any() or not test.any() or np.intersect1d(pid[development], pid[test]).size:
        raise ValueError('联合开发/测试为空或像元重叠')
    if year[development].max() >= year[test].min() - config.temporal_gap_years:
        raise AssertionError('外层时间隔离失败')
    return np.flatnonzero(development), np.flatnonzero(test), folds, descriptions


def tune_model(samples, wi, folds, config):
    # 调参记录只在内存存在，不写SQLite、逐trial CSV或日志文件。
    study = optuna.create_study(direction='minimize',
                               sampler=optuna.samplers.TPESampler(seed=config.seed),
                               pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1))
    engine = fast_training.CachedCrossValidation(samples, wi, folds, config, feature_frame)

    def objective(trial):
        params = {
            'learning_rate': trial.suggest_float('learning_rate', .01, .15, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'min_child_weight': trial.suggest_float('min_child_weight', 1, 100, log=True),
            'subsample': trial.suggest_float('subsample', .6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', .6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 10, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', .01, 100, log=True),
            'gamma': trial.suggest_float('gamma', 0, 5),
        }
        results = engine.evaluate(params, trial.number, trial=trial)
        trial.set_user_attr('fold_results', results)
        LOG.info('%sd trial %d/%d: CV RMSE %.3f', config.windows[wi],
                 trial.number + 1, config.n_trials, np.mean([r['rmse'] for r in results]))
        return float(np.mean([r['rmse'] for r in results]))

    try:
        study.optimize(objective, n_trials=config.n_trials, gc_after_trial=False)
        best = study.best_trial
        scores = best.user_attrs['fold_results']
        return {'parameters': best.params,
                'final_boost_rounds': max(1, int(np.median([r['best_rounds'] for r in scores]))),
                'mean_validation_rmse_days': best.value, 'fold_results': scores,
                'attempted_trials': len(study.trials),
                'completed_trials': sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials),
                'pruned_trials': sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)}
    finally:
        engine.close()


def age_comparison_group(values):
    values = np.asarray(values)
    return np.select([np.isin(values, [1, 2]), np.isin(values, [3, 4, 5, 6]),
                      np.isin(values, [7, 8, 9, 10, 11, 12])],
                     ['age_0_40', 'age_40_120', 'age_120_plus'], default='invalid_age')


def evaluate_model(model, samples, plan, wi, test, config, directory):
    predicted = predict_batches(model, samples, wi, test, config)
    info = plan.pixels.set_index('pixel_index').loc[samples.pixel[test]].reset_index()
    output = info[['pixel_index', 'grid_index', 'lat', 'lon', 'block_id',
                   'forest_age_class', 'IGBP']].copy()
    output['year'] = samples.year[test]
    output['SOS_observed'], output['SOS_predicted'] = samples.target[test], predicted
    output['error_days'] = predicted - output.SOS_observed
    output['age_group'] = age_comparison_group(output.forest_age_class)
    output.to_csv(directory / 'independent_test_predictions.csv.gz', index=False, compression='gzip')
    overall = regression_metrics(output.SOS_observed.to_numpy(), predicted)
    rows = [{'group_variable': 'overall', 'group': 'all', **overall}]
    for field in ('year', 'forest_age_class', 'age_group', 'block_id'):
        for value, subset in output.groupby(field, observed=True):
            rows.append({'group_variable': field, 'group': str(value),
                         **regression_metrics(subset.SOS_observed.to_numpy(),
                                              subset.SOS_predicted.to_numpy())})
    means = output.groupby('pixel_index')[['SOS_observed', 'SOS_predicted']].transform('mean')
    keep = output.groupby('pixel_index').year.transform('count') >= 3
    anomaly = output.loc[keep, ['SOS_observed', 'SOS_predicted']] - means.loc[keep]
    if len(anomaly):
        rows.append({'group_variable': 'within_pixel_interannual_anomalies',
                     'group': 'pixels_with_at_least_3_test_years',
                     **regression_metrics(anomaly.SOS_observed.to_numpy(),
                                          anomaly.SOS_predicted.to_numpy())})
    pd.DataFrame(rows).to_csv(directory / 'test_metrics.csv', index=False)
    return overall


def model_directory(config, window):
    return Path(config.model_save_path) / f'SOS_{window}d' / 'spatiotemporal'


def run_signature(config, source, window):
    return signature_hash({'version': VERSION, 'config': asdict(config),
                           'source': source, 'window': window, 'igbp_code': IGBP_CODE})


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def completed_model_result(directory, digest):
    marker = directory / 'model_metadata.json'
    if not marker.exists():
        return None
    meta = json.loads(marker.read_text(encoding='utf-8'))
    if meta['run_signature'] != digest:
        raise ValueError(f'{directory}: 已有不同配置的常绿针叶林模型，请另设根目录')
    for filename, expected in meta['output_sha256'].items():
        if not (directory / filename).is_file() or file_hash(directory / filename) != expected:
            raise ValueError(f'{directory / filename}: 已完成结果不完整或被修改')
    if 'spatial_manifest_sha256' in meta:
        manifest = directory.parents[1] / 'spatial_pixel_manifest.csv.gz'
        if not manifest.is_file() or file_hash(manifest) != meta['spatial_manifest_sha256']:
            raise ValueError('空间划分清单缺失或变化，不能复用已完成模型')
    LOG.info('已完成且核验一致，跳过：%s', directory)
    return meta['comparison']


def run_one(samples, plan, wi, config, root, working):
    window = config.windows[wi]
    target = model_directory(config, window)
    digest = run_signature(config, samples.metadata['source_signature'], window)
    completed = completed_model_result(target, digest)
    if completed is not None:
        return completed
    dev, test, folds, descriptions = protocol_masks(samples, plan, config)
    directory = working / f'SOS_{window}d'
    directory.mkdir()
    schema = {**samples.schema, 'window_days': window, 'protocol': 'spatiotemporal'}
    write_json(directory / 'feature_schema.json', schema)
    best = tune_model(samples, wi, folds, config)
    model = xgb.XGBRegressor(**model_parameters(config), **best['parameters'],
                            n_estimators=best['final_boost_rounds'])
    training = feature_frame(samples, wi, dev)
    model.fit(training, samples.target[dev], verbose=False)
    del training
    model.set_params(device='cpu')
    model.save_model(directory / 'model.json')
    reloaded = load_sos_model(directory)
    check = feature_frame(samples, wi, dev[:min(2048, len(dev))])
    before, after = model.predict(check), reloaded.predict(check)
    difference = float(np.max(np.abs(before - after)))
    if not np.allclose(before, after, atol=1e-6, rtol=0):
        raise AssertionError('模型保存前后预测不一致')
    overall = evaluate_model(reloaded, samples, plan, wi, test, config, directory)
    pd.DataFrame([{'fold': i, **{k: v for k, v in item.items()
                                if k != 'unseen_validation_categories'}}
                  for i, item in enumerate(best['fold_results'])]).to_csv(directory / 'cv_metrics.csv', index=False)
    dev_categories = set(samples.features[dev, wi, -1].astype(int))
    test_categories = set(samples.features[test, wi, -1].astype(int))
    comparison = {
        'IGBP': IGBP_CODE, 'forest_type': 'Evergreen needleleaf forest', 'window_days': window,
        'protocol': 'spatiotemporal', 'cv_rmse_days': best['mean_validation_rmse_days'],
        'test_rmse_days': overall['rmse_days'], 'test_mae_days': overall['mae_days'],
        'test_bias_days': overall['bias_days'], 'test_r2': overall['r2'],
        'n_development': len(dev), 'n_test': len(test),
        'development_pixels': len(np.unique(samples.pixel[dev])),
        'test_pixels': len(np.unique(samples.pixel[test])),
        'final_boost_rounds': best['final_boost_rounds'], 'n_trials': config.n_trials,
        'model_directory': str(target), 'smoke_test_only': config.smoke,
    }
    meta = {
        'version': VERSION, 'run_signature': digest, 'igbp_code': IGBP_CODE,
        'config': asdict(config), 'comparison': comparison, 'best_tuning_result': best,
        'source_signature': samples.metadata['source_signature'],
        'spatial_manifest_sha256': file_hash(root / 'spatial_pixel_manifest.csv.gz'),
        'source_code_sha256': SOURCE_CODE_SHA256, 'reload_max_abs_difference': difference,
        'python': platform.python_version(), 'xgboost': xgb.__version__, 'optuna': optuna.__version__,
        'execution': fast_training.execution_info(config),
        'interpretation': schema['interpretation'], 'mask_rule': MASK_RULE,
        'preseason_reference': samples.metadata['preseason_reference'],
        'analysis_years': samples.metadata['years'],
        'excluded_reference_years': samples.metadata['excluded_reference_years'],
        'static_mask_audit': samples.metadata['static_mask_audit'],
        'annual_mask_audit': samples.metadata['annual_mask_audit'],
        'unseen_test_age_categories': sorted(test_categories - dev_categories),
        'spatial_definition': json.loads((working / 'spatial_definition.json').read_text(encoding='utf-8')),
        'split_definition': {'folds': descriptions, 'test_start_year': config.temporal_test_start_year,
                             'temporal_gap_years': config.temporal_gap_years,
                             'development_rows_sha256': hashlib.sha256(dev.tobytes()).hexdigest(),
                             'test_rows_sha256': hashlib.sha256(test.tobytes()).hexdigest(),
                             'spatial_manifest': '../../spatial_pixel_manifest.csv.gz'},
        'future_ale': ('Rebuild common samples using build_samples from this script and the original NetCDFs; '
                       'reproduce protocol_masks with the saved config and verify split hashes. '
                       'Use the saved nine-feature schema and its categorical age coding.'),
        'smoke_test_only': config.smoke, 'utc_created': datetime.now(timezone.utc).isoformat(),
        'output_sha256': {p.name: file_hash(p) for p in directory.iterdir() if p.is_file()},
    }
    # metadata最后提交；只把最终产物复制到正式目录，训练中间文件留在临时目录。
    write_json(directory / 'model_metadata.json', meta)
    target.mkdir(parents=True, exist_ok=True)
    for p in sorted(directory.iterdir(), key=lambda p: p.name == 'model_metadata.json'):
        publish_file(p, target / p.name)
    LOG.info('完成 IGBP1 %sd: 独立测试 RMSE %.3f d, R² %s', window, overall['rmse_days'], overall['r2'])
    del model, reloaded, check
    gc.collect()
    return comparison


def publish_file(source, target):
    target = Path(target)
    temporary = target.with_suffix(target.suffix + '.partial')
    temporary.write_bytes(Path(source).read_bytes())
    temporary.replace(target)


def parse_config(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-path')
    parser.add_argument('--output-path', help='常绿针叶林模型根目录；其下按SOS窗口/时空联合协议组织')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--n-trials', type=int)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='临时目录试算，结束自动清理')
    parser.add_argument('--cpu-folds', type=int, default=2)
    args = parser.parse_args(argv)
    updates = {key: value for key, value in {
        'input_path': args.input_path, 'model_save_path': args.output_path,
        'device': args.device, 'n_trials': args.n_trials}.items() if value is not None}
    config = replace(CONFIG, **updates)
    if args.smoke:
        config = replace(config, smoke=True, max_pixels=1500, n_trials=2, n_folds=2,
                         max_boost_rounds=40, early_stopping_rounds=5, n_jobs=2, device='cpu')
    if config.n_trials < 1 or config.n_folds < 2 or config.windows != (30, 40, 50):
        parser.error('要求正试验数、至少2折及固定30/40/50天训练窗口')
    if config.eligibility_windows != (30, 40, 50, 60):
        parser.error('须保留原30/40/50/60天共同有效样本筛选规则')
    if config.protocols != ('spatiotemporal',) or config.age_reference_year != 2020:
        parser.error('要求仅时空联合协议，固定2020年龄图')
    if not 0 <= args.cpu_folds < CONFIG.n_folds:
        parser.error('--cpu-folds必须在0至正式折数减一之间')
    fast_training.CPU_FOLDS = args.cpu_folds
    return config, args.audit_only


def validate_paths(config, audit_only=False):
    """Reject unconfigured placeholders before creating any output files."""
    required = [('input_path', config.input_path)]
    if not audit_only:
        required.append(('model_save_path', config.model_save_path))
    for name, value in required:
        if not str(value).strip() or str(value).strip().lower() == 'path':
            raise ValueError(f"Replace the '{name}' placeholder 'path' in RunConfig, "
                             'or supply --input-path / --output-path (see README.md).')
    source = Path(config.input_path).expanduser().resolve()
    missing = [name for name in FILES.values() if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError('Missing processed input files: ' + ', '.join(missing))
    if not audit_only and source == Path(config.model_save_path).expanduser().resolve():
        raise ValueError('Use different directories for input data and model outputs.')


def execute(config, audit_only=False):
    if config.windows != (30, 40, 50) or config.protocols != ('spatiotemporal',):
        raise ValueError('本脚本只允许30/40/50天时空联合模型')
    if config.eligibility_windows != (30, 40, 50, 60):
        raise ValueError('须保留原30/40/50/60天共同有效样本筛选规则')
    validate_paths(config, audit_only)
    source = source_signature(config)
    root = Path(config.model_save_path)
    if not audit_only:
        existing = [completed_model_result(model_directory(config, w), run_signature(config, source, w))
                    for w in config.windows]
        if all(item is not None for item in existing):
            LOG.info('三个模型均已完成，无需提取样本或重新训练。')
            summary = root / 'model_comparison.csv'
            temporary = summary.with_suffix('.csv.partial')
            pd.DataFrame(existing).to_csv(temporary, index=False)
            temporary.replace(summary)
            return existing
    # 样本、空间审计及训练暂存均处于系统临时目录，正常退出/异常退出时清理。
    with TemporaryDirectory(prefix='SOS_ENF_work_') as temporary:
        working = Path(temporary)
        samples = build_samples(config, working)
        try:
            plan = spatial_plan(samples, config, working)
            dev, test, _, folds = protocol_masks(samples, plan, config)
            LOG.info('掩膜后：%d像元，%d共同像元—年份；开发%d，独立测试%d',
                     int((samples.pixels.valid_year_count > 0).sum()), len(samples.target), len(dev), len(test))
            audit = {'igbp_code': IGBP_CODE, 'features': samples.schema['feature_names'],
                     'training_windows_days': list(config.windows),
                     'eligibility_windows_days': list(config.eligibility_windows),
                     'static_mask': samples.metadata['static_mask_audit'],
                     'common_pixel_years': len(samples.target), 'n_development': len(dev),
                     'n_test': len(test), 'development_pixels': len(np.unique(samples.pixel[dev])),
                     'test_pixels': len(np.unique(samples.pixel[test])), 'folds': folds,
                     'development_rows_sha256': hashlib.sha256(dev.tobytes()).hexdigest(),
                     'test_rows_sha256': hashlib.sha256(test.tobytes()).hexdigest()}
            print(json.dumps(audit, ensure_ascii=False))
            if audit_only:
                return {'pixels': int((samples.pixels.valid_year_count > 0).sum()),
                        'samples': len(samples.target), **audit}
            root.mkdir(parents=True, exist_ok=True)
            manifest = working / 'spatial_pixel_manifest.csv.gz'
            target_manifest = root / manifest.name
            if target_manifest.exists():
                old = pd.read_csv(target_manifest)
                new = pd.read_csv(manifest)
                pd.testing.assert_frame_equal(old, new)
            else:
                publish_file(manifest, target_manifest)
            results = []
            for wi in range(len(config.windows)):
                results.append(run_one(samples, plan, wi, config, root, working))
                # 汇总所有已提交窗口，续算时不暂时丢失先前完成的40/50天行。
                committed = []
                for w in config.windows:
                    marker = model_directory(config, w) / 'model_metadata.json'
                    if marker.exists():
                        committed.append(json.loads(marker.read_text(encoding='utf-8'))['comparison'])
                staged = working / 'model_comparison.csv'
                pd.DataFrame(committed).to_csv(staged, index=False)
                publish_file(staged, root / staged.name)
            return results
        finally:
            samples.close()


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout)])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    config, audit_only = parse_config(argv)
    if config.smoke:
        with TemporaryDirectory(prefix='SOS_ENF_smoke_') as temporary:
            results = execute(replace(config, model_save_path=temporary), audit_only)
            print('真实数据小规模试算完成；临时结果自动删除。', len(results) if isinstance(results, list) else results)
    else:
        execute(config, audit_only)


if __name__ == '__main__':
    main()

