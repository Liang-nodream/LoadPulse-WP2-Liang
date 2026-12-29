"""Replay historical E1–E4 pilots for numerical diagnosis ONLY; not model selection."""
import argparse
from dataclasses import asdict
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from diagnostic_core import (Candidate,prepare,split,fit_candidate,dense_design,losses,mode_map,outdir,save_meta)
from main import csv
from models import FEATURES
from data_loader import REGIONS

WINDOWS={'E1':('2024-01-01','2025-01-01','2025-02-01'),
         'E2':('2023-01-01','2025-01-01','2025-02-01'),
         'E3':('2025-01-01','2026-01-01','2026-02-01'),
         'E4':('2024-01-01','2026-01-01','2026-02-01')}
SOLVERS=[Candidate('legacy_lsqr','ridge',solver='legacy'),Candidate('tight_lsqr','ridge',solver='lsqr'),Candidate('dense_svd','ridge',solver='svd')]

def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--region',choices=REGIONS,default='QLD1');p.add_argument('--experiments',nargs='+',choices=WINDOWS,default=list(WINDOWS));p.add_argument('--solar',action='store_true');p.add_argument('--release-delay-hours',type=float,default=0.);p.add_argument('--output-dir',default='outputs');p.add_argument('--mock',action='store_true');return p.parse_args(argv)

def collinearity(x,level,oracle):
    b,enc,_=dense_design(x,level,oracle); names=enc.get_feature_names_out(); z=b-b.mean(axis=0)
    s=np.linalg.svd(z,compute_uv=False); tol=max(z.shape)*np.finfo(float).eps*s[0]; rank=int((s>tol).sum())
    report=dict(n_columns=z.shape[1],centered_rank=rank,nonzero_condition=float(s[0]/s[rank-1]) if rank else None,rank_deficient=rank<z.shape[1],trend_calendar_r2=None,trend_calendar_holiday_pv_r2=None)
    if 'trend_years' in FEATURES[level]:
        t=x.trend_years.to_numpy(); t=t-t.mean(); k=next(i for i,n in enumerate(names) if n.endswith('__trend_years'))
        for key,mask in [('trend_calendar_r2',np.array([n.startswith('calendar__') for n in names])),('trend_calendar_holiday_pv_r2',np.arange(len(names))!=k)]:
            a=z[:,mask]; resid=t-a@np.linalg.lstsq(a,t,rcond=None)[0]; report[key]=float(1-(resid@resid)/(t@t)) if t@t>0 else None
    return report

def run(args,loader=None):
    out=outdir(args,'diagnosis'); rows=[]; coef=[]; pred_rows=[]; designs=[]; audits=[]; metas=[]
    with threadpool_limits(limits=1):
        for exp in dict.fromkeys(args.experiments):
            start,ts,end=WINDOWS[exp]; data,x,ok,meta=prepare(args,start,end,args.solar,loader); metas.append(dict(experiment=exp,**meta))
            train,target,valid,cut=split(data,ok,meta['timezone'],ts,end,args.release_delay_hours); xx=x.loc[train]; xt=x.loc[valid.index[valid]]
            audits.append(dict(experiment=exp,train_start=start,test_start=ts,test_end=end,fit_cutoff_utc=cut,first_train=data.loc[train,'timestamp'].min(),last_train=data.loc[train,'timestamp'].max(),train_rows=int(train.sum()),excluded_covid=int(data.excluded_covid.sum()),n_expected=len(target),n_valid=int(valid.sum())))
            for mode,(metric,oracle) in mode_map(args.solar).items():
                ycol='actual' if metric=='load_mw' else metric; yy=data.loc[train,ycol]; actual=data.loc[xt.index,ycol]
                for level in FEATURES:
                    design=collinearity(xx,level,oracle); designs.append(dict(experiment=exp,mode=mode,level=level,**design))
                    fitted=[]
                    for c in SOLVERS:
                        pred,co,details=fit_candidate(xx,yy,xt,level,c,oracle); fitted.append((c,pred,co,details))
                    ref=fitted[-1]; ref_obj=ref[3]['objective']
                    for c,pred,co,details in fitted:
                        key=dict(experiment=exp,mode=mode,target_metric=metric,level=level,solver=c.name,information_mode='observed_pv_oracle' if oracle else 'calendar_only_retrospective')
                        rows.append(dict(**key,train_rows=len(xx),**losses(actual,pred),**details,relative_objective_gap=(details['objective']-ref_obj)/max(ref_obj,1.),max_abs_prediction_diff_vs_svd_mw=float(np.max(np.abs(pred-ref[1]))),trend_mw_per_year=co.get('additional__trend_years')))
                        coef.extend(dict(**key,feature=k,coefficient=v) for k,v in co.items())
                        frame=target[['timestamp','origin_time','horizon']].copy(); frame['actual']=data.loc[target.index,ycol];frame['is_valid']=valid; frame['prediction']=np.nan; frame.loc[xt.index,'prediction']=pred;frame['residual']=(frame.actual-frame.prediction).where(valid);frame['loss']=frame.residual.abs();pred_rows.append(frame.assign(**key))
            print(f'{exp}: {int(train.sum())} train / {int(valid.sum())} evaluation; diagnostic only')
    for name,table in [('solver_comparison',rows),('design_diagnostics',designs),('model_coefficients',coef),('sample_summary',audits)]:csv(pd.DataFrame(table),out/(name+'.csv'))
    csv(pd.concat(pred_rows,ignore_index=True),out/'diagnostic_predictions.csv');save_meta(out,dict(experiments=metas),purpose='historical_pilot_diagnosis_only_no_selection',windows={e:WINDOWS[e] for e in args.experiments},candidates=[asdict(c) for c in SOLVERS],alpha=1.)
    print('Output:',out);return out

if __name__=='__main__':run(arguments())
