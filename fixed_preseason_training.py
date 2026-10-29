"""固定窗口合同：历史参考期与全研究期回顾性参考分别声明评估范围。"""
import calendar

import numpy as np


METHOD = 'fixed_pixel_calendar_reference_v1'
FULL_PERIOD_METHOD = 'fixed_pixel_calendar_reference_full_period_v2'


def reference_schema(config):
    full = getattr(config, 'reference_scope', 'historical') == 'full_study_period'
    return {
        'method': FULL_PERIOD_METHOD if full else METHOD, 'reference_start_year': config.reference_start_year,
        'reference_end_year': config.reference_end_year,
        'minimum_reference_valid_years': config.minimum_reference_valid_years,
        'analysis_start_year': config.analysis_start_year,
        'calendar': 'Fixed month/day per pixel; actual leap days inside weather windows retained',
        'reference_scope': 'full_study_period' if full else 'historical',
        'spatial_validation_scope': ('Full-period phenology including held-out outcomes defines the calendar; '
                                     'model fitting is held out but preprocessing is not independent.' if full else
                                     'Historical phenology baseline is known at held-out spatial pixels'),
    }


def validate_fixed_preseason(phen, met, rain, event, config):
    full = getattr(config, 'reference_scope', 'historical') == 'full_study_period'
    if not full and config.analysis_start_year <= config.reference_end_year:
        raise ValueError('模型分析起始年必须晚于物候参考期。')
    years = phen.time.dt.year.values.astype(int)
    expected_flags = years >= config.analysis_start_year if full else years > config.reference_end_year
    expected_attrs = {
        'preseason_method': FULL_PERIOD_METHOD if full else METHOD, 'reference_start_year': config.reference_start_year,
        'reference_end_year': config.reference_end_year,
        'reference_minimum_valid_years': config.minimum_reference_valid_years,
    }
    pairs = []
    for name, data in (('meteorology', met), ('rainfall', rain)):
        for key, expected in expected_attrs.items():
            if data.attrs.get(key) != expected:
                raise ValueError(f'{name}: {key} 与固定窗口配置不一致；须先完成新数据提取。')
        variables = {f'reference_{event}_doy': ('lat', 'lon'),
                     f'reference_{event}_valid_years': ('lat', 'lon'),
                     f'{event}_window_end_doy': ('time', 'lat', 'lon'),
                     'analysis_eligible_year': ('time',)}
        for key, dimensions in variables.items():
            if key not in data or data[key].dims != dimensions:
                raise ValueError(f'{name}: 缺少固定参考变量或维度错误：{key}')
        flags = data.analysis_eligible_year.values
        if not np.array_equal(flags, expected_flags):
            raise ValueError(f'{name}: analysis_eligible_year 与参考期不一致。')
        ref = data[f'reference_{event}_doy'].values.astype('float32')
        count = data[f'reference_{event}_valid_years'].values
        supported = count >= config.minimum_reference_valid_years
        if (not np.isfinite(count).all() or np.any(count < 0)
                or np.any(count > config.reference_end_year - config.reference_start_year + 1)
                or np.any(count != np.floor(count))
                or not np.array_equal(np.isfinite(ref), supported)
                or np.any((ref[supported] < 0) | (ref[supported] > 365))
                or np.any(ref[supported] != np.floor(ref[supported]))):
            raise ValueError(f'{name}: 固定参考日期或有效年数不合法。')
        pairs.append((ref, count))
    if (not np.array_equal(pairs[0][0], pairs[1][0], equal_nan=True)
            or not np.array_equal(pairs[0][1], pairs[1][1])):
        raise ValueError('气象和降雨的固定参考日期/有效年数不同。')
    eligible = expected_flags & (years >= config.analysis_start_year)
    if not eligible.any():
        raise ValueError('声明的分析期内没有可用年份。')
    return eligible, pairs[0][0], pairs[0][1] >= config.minimum_reference_valid_years


def validate_window_endpoint(met, rain, event, ti, year, reference):
    expected = reference.copy()
    if calendar.isleap(int(year)):
        expected += reference >= 60
    for name, data in (('meteorology', met), ('rainfall', rain)):
        actual = data[f'{event}_window_end_doy'].isel(time=ti).values
        if not np.array_equal(actual, expected, equal_nan=True):
            raise ValueError(f'{year} {name}: {event} 固定窗口终点发生变化。')
