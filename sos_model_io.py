# -*- coding: utf-8 -*-
"""Unified model I/O and feature schema validation for training, SHAP, and ALE."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb


def prepare_features(data, schema: dict) -> pd.DataFrame:
    """Align column order, dtypes, and categorical levels according to feature_schema.json."""
    frame = pd.DataFrame(data)
    missing = set(schema['feature_names']) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing required input columns: {sorted(missing)}')
    frame = frame.loc[:, schema['feature_names']].copy()
    for name in schema['feature_names']:
        if name in schema.get('categories', {}):
            values = pd.to_numeric(frame[name].astype(object), errors='raise')
            allowed = schema['categories'][name]
            if not values.isin(allowed).all():
                raise ValueError(
                    f'{name} contains missing, non-integer, or unsupported categories; allowed: {allowed}'
                )
            frame[name] = pd.Categorical(values.astype('int16'), categories=allowed)
        else:
            frame[name] = pd.to_numeric(frame[name], errors='raise').astype('float32')
            arr = frame[name].to_numpy()
            if not np.isfinite(arr).all():
                raise ValueError(f'{name} contains non-finite values')
            nodata = schema.get('nodata_values', [])
            if nodata and np.isin(arr, nodata).any():
                raise ValueError(f'{name} contains declared nodata sentinel values')
    return frame


class SOSPredictor:
    """Wrapper around a saved XGBoost model and its feature schema."""

    def __init__(self, model_directory, model_filename: str = 'model.json'):
        self.directory = Path(model_directory)
        self.schema = json.loads((self.directory / 'feature_schema.json').read_text(encoding='utf-8'))
        self.model = xgb.XGBRegressor()
        self.model.load_model(self.directory / model_filename)

    def predict(self, data):
        """Run prediction after validating and aligning input features."""
        return self.model.predict(prepare_features(data, self.schema))


def load_sos_model(model_directory, model_filename: str = 'model.json') -> SOSPredictor:
    """Load a saved XGBoost phenology model from a model directory."""
    return SOSPredictor(model_directory, model_filename=model_filename)
