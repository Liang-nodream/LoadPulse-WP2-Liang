"""Offline reproduction of Ridge M0/M1 on a v3-PV sample_audit.csv or result ZIP.
No holiday labels are present in that audit. M2/M0-H are intentionally unsupported.
This is historical diagnosis, not development validation or a substitute for library QC.
"""
import argparse, zipfile, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from diagnostic_core import fit_candidate,losses
from diagnose import SOLVERS,collinearity
from models import build_features
from data_loader import REGIONS,local_boundary

def run(path, output):
    path=Path(path)
    if path.suffix.lower()=='.zip':
        with zipfile.ZipFile(path) as z:
            names=[n for n in z.namelist() if n.endswith('sample_audit.csv')]
            if len(names)!=1:raise ValueError('Provide one solar run ZIP containing exactly one sample_audit.csv')
            name=names[0];d=pd.read_csv(z.open(name));meta=json.load(z.open(name.replace('sample_audit.csv','experiment.json')))
    else:
        d=pd.read_csv(path);meta=json.loads(path.with_name('experiment.json').read_text(encoding='utf-8'))
    region=meta['region'];tz=REGIONS[region];start=meta['start_local'];d['timestamp']=pd.to_datetime(d.timestamp,utc=True)
    if d.timestamp.duplicated().any() or not d.timestamp.is_monotonic_increasing:raise ValueError('Invalid audit grid')
    tr=d.common_train_eligible;te=d.common_eval_eligible
    if not pd.api.types.is_bool_dtype(tr) or not pd.api.types.is_bool_dtype(te) or (tr&te).any():raise ValueError('Invalid audit masks')
    if int(tr.sum())!=meta['training_rows'] or int(te.sum())!=meta['n_common_valid']:raise ValueError('Audit counts do not match metadata')
    if d.loc[tr,'timestamp'].max()>=d.loc[te,'timestamp'].min():raise ValueError('Training overlaps evaluation')
    # Holiday features are not used by M0/M1, and no attempt is made to reconstruct them.
    d['day_type']='WEEKDAY';x=build_features(d,tz,local_boundary(start,tz));rows=[]
    with threadpool_limits(limits=1):
        for level in ['M0','M1']:
            xx=x.loc[tr];yy=d.loc[tr,'actual'];xt=x.loc[te];actual=d.loc[te,'actual'];diag=collinearity(xx,level,False)
            for c in SOLVERS:
                pred,co,stats=fit_candidate(xx,yy,xt,level,c,False)
                rows.append(dict(level=level,solver=c.name,train_rows=len(xx),**losses(actual,pred),**stats,trend_mw_per_year=co.get('additional__trend_years'),**diag))
    out=Path(output);out.mkdir(parents=True,exist_ok=False);df=pd.DataFrame(rows);df.to_csv(out/'offline_replay.csv',index=False);(out/'experiment.json').write_text(json.dumps(dict(purpose='historical_audit_replay_only',input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_meta=meta,limitation='M0/M1 net only, no holiday reconstruction; original audit masks reused'),ensure_ascii=False,indent=2),encoding='utf-8');print(df[['level','solver','mae_mw','trend_mw_per_year','trend_calendar_r2']].to_string(index=False));return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('audit');p.add_argument('--output-dir',default='outputs/offline_replay');a=p.parse_args();run(a.audit,a.output_dir)
