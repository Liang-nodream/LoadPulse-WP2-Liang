"""Predeclared one-factor sensitivity grid on development-only expanding folds."""
import argparse
from dataclasses import asdict, replace
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from diagnostic_core import Candidate,prepare,split,fit_candidate,losses,mode_map,outdir,save_meta
from models import FEATURES
from main import csv
from data_loader import REGIONS

# Candidate grid fixed before any evaluation. Same candidate across all levels.
def candidates(suite):
    r=Candidate('ridge_svd_base','ridge');g=Candidate('gam_base','gam')
    cs=[r,g]
    for a in [.1,10.,100.]:cs.extend([replace(r,name=f'ridge_alpha_{a:g}',alpha=a),replace(g,name=f'gam_alpha_{a:g}',alpha=a)])
    for l in [1.,100.,1000.]:cs.append(replace(g,name=f'gam_lambda_{l:g}',lam=l))
    cs.extend([replace(r,name='ridge_per_row',penalty='per_row'),replace(g,name='gam_per_row',penalty='per_row')])
    if suite=='full':
        for n in [6,24]:cs.append(replace(g,name=f'gam_hour_{n}',hour_basis=n))
        for n in [4,12]:cs.append(replace(g,name=f'gam_month_{n}',month_basis=n))
    return cs

def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--region',choices=REGIONS,default='QLD1');p.add_argument('--train-start',default='2024-01-01');p.add_argument('--dev-end',default='2026-01-01',help='Exclusive development boundary; no later rows queried');p.add_argument('--validation-starts',nargs='+',default=['2025-01-01','2025-04-01','2025-07-01','2025-10-01']);p.add_argument('--suite',choices=['core','full'],default='full');p.add_argument('--solar',action='store_true');p.add_argument('--release-delay-hours',type=float,default=0.);p.add_argument('--output-dir',default='outputs');p.add_argument('--mock',action='store_true');return p.parse_args(argv)

def folds(args):
    start=pd.Timestamp(args.train_start);end=pd.Timestamp(args.dev_end);vs=[pd.Timestamp(s) for s in args.validation_starts]
    # Hard lock for v3.1: Jan 2026 and later are NOT part of development tuning.
    if end>pd.Timestamp('2026-01-01'):raise ValueError('v3.1 development lock: dev-end must be <= 2026-01-01')
    if not start<end or len(set(vs))!=len(vs):raise ValueError('Invalid or duplicate validation dates')
    out=[]
    for s in sorted(vs):
        e=s+pd.DateOffset(months=1)
        if s.day!=1 or not start<s<e<=end or s<start+pd.DateOffset(months=12):raise ValueError('Each fold needs >=12 nominal training months and a full validation month within development')
        out.append((s.strftime('%Y-%m-%d'),e.strftime('%Y-%m-%d')))
    return out

def run(args,loader=None,grid_override=None):
    windows=folds(args);cs=candidates(args.suite) if grid_override is None else grid_override
    data,x,ok,meta=prepare(args,args.train_start,args.dev_end,args.solar,loader);out=outdir(args,'sensitivity');rows=[];coefs=[];audits=[];masks=[]
    with threadpool_limits(limits=1):
        for ts,end in windows:
            train,target,valid,cut=split(data,ok,meta['timezone'],ts,end,args.release_delay_hours); xx=x.loc[train];xt=x.loc[valid.index[valid]]
            audits.append(dict(fold=ts,validation_end=end,fit_cutoff_utc=cut,first_train=data.loc[train,'timestamp'].min(),last_train=data.loc[train,'timestamp'].max(),train_rows=int(train.sum()),training_months=int(xx.month.nunique()),n_expected=len(target),n_valid=int(valid.sum())))
            audit=data[['timestamp','excluded_covid','actual_ok']].copy();audit['fold']=ts;audit['train_eligible']=train;audit['validation_target']=audit.index.isin(target.index);audit['validation_valid']=audit.validation_target&ok
            if args.solar:audit['pv_ok']=data.pv_ok
            masks.append(audit)
            for c in cs:
                a,l=c.effective(len(xx))
                for level in FEATURES:
                    for mode,(metric,oracle) in mode_map(args.solar).items():
                        ycol='actual' if metric=='load_mw' else metric
                        pred,co,_=fit_candidate(xx,data.loc[train,ycol],xt,level,c,oracle)
                        key=dict(fold=ts,candidate=c.name,family=c.family,level=level,mode=mode,target_metric=metric,information_mode='observed_pv_oracle' if oracle else 'calendar_only_retrospective')
                        rows.append(dict(**key,train_rows=len(xx),n_expected=len(target),effective_alpha=a,effective_lambda=l if c.family=='gam' else None,**losses(data.loc[xt.index,ycol],pred)))
                        coefs.extend(dict(**key,feature=k,coefficient=v) for k,v in co.items())
            print(f'{ts}: {len(xx)} train / {len(xt)} validation; {len(cs)} candidates')
    df=pd.DataFrame(rows);keys=['candidate','family','level','mode','target_metric','information_mode'];agg=df.groupby(keys,as_index=False).agg(folds=('fold','nunique'),n_valid=('n_valid','sum'),n_expected=('n_expected','sum'),sum_abs=('sum_abs','sum'),sum_squared=('sum_squared','sum'),sum_residual=('sum_residual','sum'))
    agg['mae_mw']=agg.sum_abs/agg.n_valid;agg['rmse_mw']=np.sqrt(agg.sum_squared/agg.n_valid);agg['bias_mw']=agg.sum_residual/agg.n_valid
    # Report relative to family baseline, never pick a per-level best or evaluate the test set.
    ref=agg.loc[agg.candidate.isin(['ridge_svd_base','gam_base']),['family','level','mode','mae_mw','rmse_mw']].rename(columns={'mae_mw':'base_mae_mw','rmse_mw':'base_rmse_mw'})
    agg=agg.merge(ref,on=['family','level','mode'],how='left',validate='many_to_one');agg['delta_mae_vs_base_mw']=agg.base_mae_mw-agg.mae_mw;agg['delta_rmse_vs_base_mw']=agg.base_rmse_mw-agg.rmse_mw
    # Within-family information increments at each fixed configuration, not per-level selection.
    def increments(table,group):
        result=[]
        for _,part in table.groupby(group,sort=False):
            by=part.set_index('level')
            for ref_level,new_level in [('M0','M1'),('M1','M2'),('M0','M0-H'),('M0','M2')]:
                a,b=by.loc[ref_level],by.loc[new_level]
                if a.n_valid!=b.n_valid: raise ValueError('Mismatched validation samples')
                result.append(dict(**{k:a[k] for k in group},reference_level=ref_level,candidate_level=new_level,n_paired=int(a.n_valid),delta_mae_mw=a.mae_mw-b.mae_mw,delta_rmse_mw=a.rmse_mw-b.rmse_mw))
        return pd.DataFrame(result)
    grouped=['candidate','family','mode','target_metric','information_mode']
    fold_inc=increments(df,['fold',*grouped]); pooled_inc=increments(agg,grouped)
    for name,table in [('fold_information_increments',fold_inc),('development_information_increments',pooled_inc),('fold_metrics',df),('development_summary',agg),('fold_audit',pd.DataFrame(audits)),('sample_audit',pd.concat(masks,ignore_index=True)),('model_coefficients',pd.DataFrame(coefs)),('candidate_grid',pd.DataFrame([asdict(c) for c in cs]))]:csv(table,out/(name+'.csv'))
    save_meta(out,meta,purpose='development_sensitivity_no_test_no_automatic_selection',train_start=args.train_start,dev_end_exclusive=args.dev_end,folds=windows,candidate_grid=[asdict(c) for c in cs],suite=args.suite,selection='none; compare on development only; freeze one shared configuration per family before new independent evaluation',known_pilot_months=['2025-01','2026-01'])
    print('Output:',out);return out

if __name__=='__main__':run(arguments())
