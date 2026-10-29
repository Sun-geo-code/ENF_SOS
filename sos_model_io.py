"""训练、预测和 ALE 共用的 SOS 模型加载接口。"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import xgboost as xgb


def prepare_features(data, schema):
    frame = pd.DataFrame(data)
    missing = set(schema['feature_names']) - set(frame.columns)
    if missing:
        raise ValueError(f'缺少模型输入列: {sorted(missing)}')
    frame = frame.loc[:, schema['feature_names']].copy()
    for name in schema['feature_names']:
        if name in schema['categories']:
            values = pd.to_numeric(frame[name].astype(object), errors='raise')
            allowed = schema['categories'][name]
            if not values.isin(allowed).all():
                raise ValueError(f'{name} 含缺测、非整数或未知类别；允许类别为 {allowed}')
            frame[name] = pd.Categorical(values.astype('int16'), categories=allowed)
        else:
            frame[name] = pd.to_numeric(frame[name], errors='raise').astype('float32')
            if not np.isfinite(frame[name].to_numpy()).all():
                raise ValueError(f'{name} 包含非有限值')
            if np.isin(frame[name].to_numpy(), schema.get('nodata_values', [])).any():
                raise ValueError(f'{name} 包含模型声明的缺测哨兵值')
    return frame


class SOSPredictor:
    def __init__(self, model_directory):
        self.directory = Path(model_directory)
        self.schema = json.loads((self.directory / 'feature_schema.json').read_text(encoding='utf-8'))
        self.model = xgb.XGBRegressor()
        self.model.load_model(self.directory / 'model.json')

    def predict(self, data):
        """直接用作 ALE predict；额外的样本编号/年份信息列会被忽略。"""
        return self.model.predict(prepare_features(data, self.schema))


def load_sos_model(model_directory):
    return SOSPredictor(model_directory)
