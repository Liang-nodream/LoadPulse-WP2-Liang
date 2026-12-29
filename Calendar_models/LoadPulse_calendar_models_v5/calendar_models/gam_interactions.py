"""v4 Gaussian GAM with optional *pure* calendar tensor interactions.

Same fixed periodic bases and main effects as v3.1. Each tensor factor is
centered over the full discrete calendar domain, not over the evaluation data.
Penalty: alpha on all nonintercept coefficients; lambda on cyclic second
differences for each smooth dimension (no ordering penalty for weekdays).
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from gam_model import CalendarGAM, cyclic_difference

@dataclass(frozen=True)
class Architecture:
    name: str
    family: str
    hour_month: bool = False
    hour_weekday: bool = False

ARCHITECTURES = (
    Architecture('ridge_base', 'ridge'),
    Architecture('gam_A_additive', 'gam'),
    Architecture('gam_B_hour_month', 'gam', hour_month=True),
    Architecture('gam_C_hour_weekday', 'gam', hour_weekday=True),
    Architecture('gam_D_both', 'gam', hour_month=True, hour_weekday=True),
)
ALPHA = 1.
LAM = 10.
DOMAIN = {'hour': np.arange(24), 'month': np.arange(1, 13), 'weekday': np.arange(1, 8)}

class InteractionGAM(CalendarGAM):
    """Retain the base additive design; add centered products on demand."""
    def __init__(self, level, architecture, *, observed_pv=False):
        if architecture.family != 'gam':
            raise ValueError('InteractionGAM requires a GAM architecture')
        super().__init__(level, ALPHA, LAM, observed_pv=observed_pv)
        self.architecture = architecture
        self.terms = tuple(k for k, enable in 
                           [('month', architecture.hour_month),
                            ('weekday', architecture.hour_weekday)] if enable)

    def _centered_basis(self, key, values):
        vals = np.asarray(values)
        if key == 'weekday':
            b = (vals[:, None] == DOMAIN[key]).astype(float)
            return b - 1./7.
        s = self.splines[key]
        b = s.transform(pd.DataFrame({key: vals}))
        mean = s.transform(pd.DataFrame({key: DOMAIN[key]})).mean(axis=0)
        return b - mean

    def _design(self, x, fitting=False):
        b, names, smooth = super()._design(x, fitting)
        self.tensor_slices_ = {}
        blocks = [b]
        # Only authorised existing M0 calendar variables enter interactions.
        if self.terms:
            h = self._centered_basis('hour', x.hour)
            for key in self.terms:
                k = self._centered_basis(key, x[key])
                start = sum(block.shape[1] for block in blocks)
                nh, nk = h.shape[1], k.shape[1]
                tensor = (h[:, :, None] * k[:, None, :]).reshape(len(x), nh*nk)
                self.tensor_slices_[key] = (start, nh, nk)
                blocks.append(tensor)
                names.extend(f'hour_x_{key}_{i}_{j}' for i in range(nh) for j in range(nk))
        return np.column_stack(blocks), names, smooth

    def fit(self, x, y):
        if not x.index.equals(y.index):
            raise ValueError('Misaligned training indices')
        b, names, smooth = self._design(x, True)
        y = y.to_numpy(dtype=float)
        if not np.isfinite(b).all() or not np.isfinite(y).all():
            raise ValueError('Nonfinite training values')
        p = b.shape[1]
        shrink = np.eye(p)*np.sqrt(self.alpha)
        shrink[0, 0] = 0
        penalties = [shrink]
        for start, n in smooth:
            d = np.zeros((n, p))
            d[:, start:start+n] = np.sqrt(self.lam)*cyclic_difference(n)
            penalties.append(d)
        for key, (start, nh, nk) in self.tensor_slices_.items():
            # Row-major tensor coefficients C[i,j]. Penalize D_hour C and,
            # for month only, C D_month^T; weekdays are categories.
            ds = [np.kron(cyclic_difference(nh), np.eye(nk))]
            if key == 'month':
                ds.append(np.kron(np.eye(nh), cyclic_difference(nk)))
            for d in ds:
                block = np.zeros((d.shape[0], p))
                block[:, start:start+nh*nk] = np.sqrt(self.lam)*d
                penalties.append(block)
        penalty = np.vstack(penalties)
        self.coef_ = np.linalg.lstsq(np.vstack([b, penalty]),
                                     np.r_[y, np.zeros(len(penalty))], rcond=None)[0]
        self.feature_names_ = names
        return self

    def interaction_surface(self, key):
        """Pure interaction values (MW), zero marginal means over calendar grid."""
        start, nh, nk = self.tensor_slices_[key]
        h = self._centered_basis('hour', DOMAIN['hour'])
        k = self._centered_basis(key, DOMAIN[key])
        c = self.coef_[start:start+nh*nk].reshape(nh, nk)
        return h @ c @ k.T
