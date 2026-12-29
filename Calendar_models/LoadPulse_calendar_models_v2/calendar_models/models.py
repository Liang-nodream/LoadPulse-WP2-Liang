"""Nested calendar-only Ridge baselines; shared feature construction."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL = ['hour', 'weekday', 'month']
FEATURES = {
    'M0': CATEGORICAL,
    'M1': CATEGORICAL + ['trend_years'],
    'M2': CATEGORICAL + ['trend_years', 'holiday_weekday', 'holiday_weekend'],
    'M0-H': CATEGORICAL + ['holiday_weekday', 'holiday_weekend'],
}


def build_features(frame, timezone, trend_start):
    """Only target timestamp and statutory holiday calendar; no load inputs."""
    t = frame['timestamp'].dt.tz_convert(timezone)
    x = pd.DataFrame(index=frame.index)
    x['hour'] = t.dt.hour
    x['weekday'] = t.dt.dayofweek + 1
    x['month'] = t.dt.month
    x['trend_years'] = (frame['timestamp'] - trend_start) / pd.Timedelta(days=365.25)
    holiday = frame['day_type'].astype('string').eq('PUBLIC_HOLIDAY')
    x['holiday_weekday'] = (holiday & x['weekday'].le(5)).astype('Float64')
    x['holiday_weekend'] = (holiday & x['weekday'].ge(6)).astype('Float64')
    # An unknown calendar row is not silently interpreted as a non-holiday.
    x.loc[frame['day_type'].isna(), ['holiday_weekday', 'holiday_weekend']] = np.nan
    return x.astype(float)


def fit_model(model_id, x, y, alpha):
    cols = FEATURES[model_id]
    # Identical encoding and regularization for shared features at every step.
    encoder = OneHotEncoder(categories=[list(range(24)), list(range(1, 8)), list(range(1, 13))],
                            handle_unknown='error')
    parts = [('calendar', encoder, CATEGORICAL)]
    numeric = [c for c in cols if c not in CATEGORICAL]
    if numeric:
        parts.append(('additional', 'passthrough', numeric))
    model = Pipeline([('features', ColumnTransformer(parts)), ('ridge', Ridge(alpha=alpha, solver='lsqr'))])
    return model.fit(x[cols], y)


def predict_model(model_id, model, x):
    cols = FEATURES[model_id]
    eligible = x[cols].notna().all(axis=1)
    result = pd.Series(np.nan, index=x.index, dtype=float)
    if eligible.any():
        result.loc[eligible] = model.predict(x.loc[eligible, cols])
    return result
