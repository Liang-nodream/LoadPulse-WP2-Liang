"""Gaussian identity-link additive model with cyclic cubic P-splines.

No pyGAM dependency: explicit penalized least squares, fixed periodic knots,
cyclic second-difference penalty and small Ridge shrinkage. Same information
and additive structure as v2 Ridge; no hour×weekday interaction.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer
from models import FEATURES, CATEGORICAL

GAM_SPEC = {'hour_knots': list(range(0, 25, 2)),
            'month_knots': list(range(1, 14, 2)), 'degree': 3,
            'weekday': 'one_hot_1_to_7', 'trend': 'linear',
            'holiday': 'two_linear_indicators', 'interactions': False,
            'smooth_penalty': 'cyclic second differences plus alpha shrinkage'}


def cyclic_difference(n):
    eye = np.eye(n)
    return eye - 2*np.roll(eye, 1, axis=1) + np.roll(eye, 2, axis=1)


class CalendarGAM:
    def __init__(self, level, alpha=1., lam=10., *, observed_pv=False):
        if level not in FEATURES:
            raise ValueError(f'Unsupported level {level}; weather M3 is pending')
        if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(lam) or lam < 0:
            raise ValueError('alpha must be positive; lambda must be nonnegative')
        self.level, self.alpha, self.lam = level, alpha, lam
        self.cols = FEATURES[level] + (["pv_gw"] if observed_pv else [])
        self.extra = [c for c in self.cols if c not in CATEGORICAL]
        self.splines = {k: SplineTransformer(knots=np.array(GAM_SPEC[k+'_knots'], dtype=float).reshape(-1,1),
                           degree=3, extrapolation='periodic', include_bias=True)
                        for k in ('hour', 'month')}

    def _design(self, x, fitting=False):
        x = x[self.cols]  # feature whitelist enforced at fit AND predict
        for name, low, high in [('hour',0,23),('weekday',1,7),('month',1,12)]:
            a=x[name].to_numpy(dtype=float)
            if not (np.isfinite(a) & (a>=low) & (a<=high) & (a==np.floor(a))).all():
                raise ValueError(f'Invalid calendar feature: {name}')
        blocks=[np.ones((len(x),1))]; names=['intercept']; smooth=[]
        for key in ('hour','month'):
            b = self.splines[key].fit_transform(x[[key]]) if fitting else self.splines[key].transform(x[[key]])
            start=sum(z.shape[1] for z in blocks)
            smooth.append((start,b.shape[1]))
            blocks.append(b); names.extend(f'{key}_spline_{i}' for i in range(b.shape[1]))
        blocks.append((x.weekday.to_numpy()[:,None]==np.arange(1,8)).astype(float))
        names.extend(f'weekday_{i}' for i in range(1,8))
        if self.extra:
            blocks.append(x[self.extra].to_numpy(dtype=float)); names.extend(self.extra)
        return np.column_stack(blocks), names, smooth

    def fit(self, x, y):
        if not x.index.equals(y.index): raise ValueError('Misaligned training indices')
        b,names,smooth=self._design(x,True)
        y=y.to_numpy(dtype=float)
        if not np.isfinite(b).all() or not np.isfinite(y).all(): raise ValueError('Nonfinite training values')
        p=b.shape[1]; shrink=np.eye(p)*np.sqrt(self.alpha); shrink[0,0]=0
        penalties=[shrink]
        for start,n in smooth:
            d=np.zeros((n,p)); d[:,start:start+n]=np.sqrt(self.lam)*cyclic_difference(n)
            penalties.append(d)
        penalty=np.vstack(penalties)
        # Augmented least squares avoids forming the squared-condition normal matrix.
        self.coef_=np.linalg.lstsq(np.vstack([b,penalty]), np.r_[y,np.zeros(len(penalty))],rcond=None)[0]
        self.feature_names_=names
        return self

    def predict(self, x):
        result=pd.Series(np.nan,index=x.index,dtype=float)
        eligible=x[self.cols].notna().all(axis=1)
        if eligible.any():
            b,_,_=self._design(x.loc[eligible]); result.loc[eligible]=b@self.coef_
        return result

    def effect(self, name, values):
        """Uncentered smooth component; differences within the term are meaningful."""
        b=self.splines[name].transform(pd.DataFrame({name:values}))
        coef=self.coef_[[n.startswith(name+'_spline_') for n in self.feature_names_]]
        return b@coef
