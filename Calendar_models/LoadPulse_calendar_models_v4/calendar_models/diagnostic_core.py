"""v3.1 diagnostic infrastructure. No model selection on historical pilot tests."""
from dataclasses import dataclass, asdict
from pathlib import Path
from uuid import uuid4
import hashlib, importlib.metadata, json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from models import FEATURES, CATEGORICAL, build_features, fit_model
from gam_model import CalendarGAM, GAM_SPEC
from data_loader import REGIONS, load_region, local_boundary
from main import schedule, csv
from solar_experiment import MODES

@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    alpha: float = 1.
    lam: float = 10.
    hour_basis: int = 12
    month_basis: int = 6
    penalty: str = 'fixed'
    solver: str = 'svd'
    reference_n: int = 8769

    def effective(self,n):
        if n <= 0 or self.reference_n <= 0: raise ValueError('Invalid sample count')
        scale=n/self.reference_n if self.penalty=='per_row' else 1.
        return self.alpha*scale,self.lam*scale

class DiagnosticGAM(CalendarGAM):
    """Same additive design/penalty; only periodic knot counts can vary."""
    def __init__(self,level,candidate,n,oracle=False):
        from sklearn.preprocessing import SplineTransformer
        a,l=candidate.effective(n)
        super().__init__(level,a,l,observed_pv=oracle)
        for key,count,start,end in [('hour',candidate.hour_basis,0,24),('month',candidate.month_basis,1,13)]:
            if count<4: raise ValueError('At least four cyclic basis functions required')
            self.splines[key]=SplineTransformer(knots=np.linspace(start,end,count+1).reshape(-1,1),degree=3,extrapolation='periodic',include_bias=True)

def dense_design(x,level,oracle):
    # Reuse exact v3 feature encoding. No label is used to fit the fixed encoder.
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    cols=FEATURES[level]+(['pv_gw'] if oracle else [])
    parts=[('calendar',OneHotEncoder(categories=[list(range(24)),list(range(1,8)),list(range(1,13))],handle_unknown='error'),CATEGORICAL)]
    extra=[c for c in cols if c not in CATEGORICAL]
    if extra: parts.append(('additional','passthrough',extra))
    enc=ColumnTransformer(parts,sparse_threshold=0.)
    return enc.fit_transform(x[cols]),enc,cols

def fit_ridge_candidate(x,y,xt,level,c,oracle):
    a,_=c.effective(len(x)); b,enc,cols=dense_design(x,level,oracle); bt=enc.transform(xt[cols]); names=enc.get_feature_names_out().tolist()
    # Legacy must use exactly original pipeline and default solver tolerance.
    if c.solver=='legacy':
        m=fit_model(level,x,y,a,observed_pv=oracle); r=m.named_steps['ridge']; pred=m.predict(xt[cols]); coef=r.coef_; intercept=r.intercept_
    else:
        r=Ridge(alpha=a,solver=c.solver,tol=1e-12,max_iter=10000).fit(b,y); pred=r.predict(bt);coef=r.coef_;intercept=r.intercept_
    residual=y.to_numpy()-intercept-b@coef
    objective=float(residual@residual+a*(coef@coef))
    gradient=b.T@residual-a*coef
    return np.asarray(pred),dict(zip(['intercept']+names,[float(intercept),*map(float,coef)])),dict(objective=objective,gradient_inf=float(max(np.max(np.abs(gradient)),abs(residual.sum()))),iterations=int(np.ravel(r.n_iter_)[0]) if r.n_iter_ is not None else None)

def fit_candidate(x,y,xt,level,c,oracle):
    if not x.index.equals(y.index): raise ValueError('Misaligned labels')
    if c.family=='ridge': return fit_ridge_candidate(x,y,xt,level,c,oracle)
    g=DiagnosticGAM(level,c,len(x),oracle).fit(x,y)
    return g.predict(xt).to_numpy(),dict(zip(g.feature_names_,map(float,g.coef_))),{}

def prepare(args,start,end,solar,loader=None):
    if args.release_delay_hours<0 or not np.isfinite(args.release_delay_hours): raise ValueError('Invalid release delay')
    if args.mock and loader is None:
        from mock_data import fake_loader,fake_solar_loader
        loader=fake_solar_loader if solar else fake_loader
    data,version=load_region(args.region,start,end,loader,solar=solar)
    tz=REGIONS[args.region]; x=build_features(data,tz,local_boundary(start,tz))
    ok=data.actual_ok & ~data.excluded_covid & x[FEATURES['M2']].notna().all(axis=1)
    if solar:
        ok &= data.pv_ok
        x['pv_gw']=data.rooftop_pv_mw.where(data.pv_ok)/1000.
    info={}
    if loader is None:
        from loadpulse_data import get_dataset_info
        info=get_dataset_info()
    return data,x,ok,dict(region=args.region,timezone=tz,data_source='aemo' if loader is None else 'mock_or_injected',data_version=version,dataset_info=info,solar=solar,release_delay_hours=args.release_delay_hours,input_sha256=hashlib.sha256(pd.util.hash_pandas_object(data,index=True).to_numpy().tobytes()).hexdigest())

def split(data,ok,tz,start,end,delay):
    lo,hi=local_boundary(start,tz),local_boundary(end,tz)
    target=schedule(data.loc[data.timestamp.ge(lo)&data.timestamp.lt(hi)&~data.excluded_covid].copy(),tz)
    if target.empty: raise ValueError('No evaluation grid')
    fit_cutoff=target.origin_time.min()
    available=data.timestamp+pd.Timedelta(hours=1+delay)
    train=ok&data.timestamp.lt(lo)&available.le(fit_cutoff)
    valid=ok.loc[target.index]
    if train.sum()<24 or not valid.any(): raise ValueError('Insufficient valid rows')
    assert data.loc[train,'timestamp'].max()+pd.Timedelta(hours=1+delay)<=fit_cutoff
    return train,target,valid,fit_cutoff

def losses(actual,pred):
    e=np.asarray(actual)-np.asarray(pred)
    if len(e)==0 or not np.isfinite(e).all(): raise ValueError('Invalid common sample prediction')
    return dict(n_valid=len(e),mae_mw=float(np.abs(e).mean()),rmse_mw=float(np.sqrt(np.mean(e**2))),bias_mw=float(e.mean()),sum_abs=float(np.abs(e).sum()),sum_squared=float(e@e),sum_residual=float(e.sum()))

def mode_map(solar): return MODES if solar else {'net_calendar':('load_mw',False)}

def outdir(args,kind):
    path=Path(args.output_dir)/kind/args.region/uuid4().hex[:12];path.mkdir(parents=True,exist_ok=False);return path

def save_meta(out,meta,**extra):
    meta=dict(meta,**extra,version='v3.1',packages={k:importlib.metadata.version(k) for k in ['numpy','pandas','scikit-learn']},code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))})
    (out/'experiment.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
