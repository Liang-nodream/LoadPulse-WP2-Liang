"""Fixed HGBDT candidate: calendar-only, no tuning or eval-set fitting."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from models import FEATURES

# One predeclared configuration for every layer, fold and mode. No holdout
# validation or early stopping, no test-dependent hyperparameter selection.
GBDT_CONFIG = dict(loss='squared_error', learning_rate=0.06, max_iter=200,
                   max_leaf_nodes=31, max_depth=6, min_samples_leaf=40,
                   l2_regularization=1.0, max_bins=255,
                   early_stopping=False, random_state=42)

class CalendarGBDT:
    """Only the authorised calendar families (plus explicit PV oracle)."""
    def __init__(self, level, *, observed_pv=False):
        if level not in FEATURES:
            raise ValueError(f'Unsupported information level: {level}')
        self.level = level
        self.observed_pv = bool(observed_pv)
        self.input_columns = FEATURES[level] + (['pv_gw'] if observed_pv else [])

    def _design(self, x):
        # Fixed encoding with no learned preprocessing. Numeric hour/month
        # retain split ordering, cyclic pairs encode wrap-around. Weekday is
        # unordered via fixed one-hot. No labels, QC or other columns used.
        x = x[self.input_columns].astype(float)
        if not np.isfinite(x.to_numpy()).all():
            raise ValueError('Nonfinite authorised feature')
        for name,lo,hi in [('hour',0,23),('month',1,12),('weekday',1,7)]:
            v=x[name].to_numpy()
            if not ((v>=lo)&(v<=hi)&(v==np.floor(v))).all():
                raise ValueError(f'Invalid calendar domain: {name}')
        b = pd.DataFrame(index=x.index)
        for name,period,start in [('hour',24,0),('month',12,1)]:
            z = 2*np.pi*(x[name]-start)/period
            b[name]=x[name]
            b[name+'_sin']=np.sin(z)
            b[name+'_cos']=np.cos(z)
        for day in range(1,8):
            b[f'weekday_{day}'] = x.weekday.eq(day).astype(float)
        for name in self.input_columns:
            if name not in ('hour','month','weekday'):
                b[name]=x[name]
        return b

    def fit(self, x, y):
        if not x.index.equals(y.index):
            raise ValueError('Misaligned training indices')
        b=self._design(x)
        if not np.isfinite(y.to_numpy(dtype=float)).all():
            raise ValueError('Nonfinite training target')
        self.feature_names_=b.columns.tolist()
        self.estimator_=HistGradientBoostingRegressor(**GBDT_CONFIG, categorical_features=None)
        self.estimator_.fit(b,y.to_numpy(dtype=float))
        return self

    def predict(self, x):
        b=self._design(x)
        if b.columns.tolist()!=self.feature_names_:
            raise ValueError('GBDT feature mismatch')
        return pd.Series(self.estimator_.predict(b), index=x.index, dtype=float)
