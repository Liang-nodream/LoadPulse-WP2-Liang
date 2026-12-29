"""LoadPulse v5: fixed GBDT vs v4 GAM architectures, with optional PV diagnostics.

Default is development only (2025 Jan/Apr/Jul/Oct). Historical E1-E4 review
is separated; overlapping periods are never pooled. No automatic selection,
M3, historical-load features, or weather. GBDT parameters are fixed.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from data_loader import REGIONS, local_boundary
from diagnostic_core import Candidate, prepare, split, fit_ridge_candidate, losses, outdir
from diagnose import WINDOWS
from sensitivity import folds
from models import FEATURES
from main import csv
from gam_interactions import ARCHITECTURES as V4_ARCHITECTURES, Architecture, InteractionGAM, DOMAIN, ALPHA, LAM
from gbdt_model import CalendarGBDT, GBDT_CONFIG

GBDT = 'gbdt_fixed'
PRIMARY_GAM = 'gam_D_both'
ARCHITECTURES = (*V4_ARCHITECTURES, Architecture(GBDT, 'gbdt'))

BASE = 'gam_A_additive'
RIDGE = 'ridge_base'
NET = 'net_calendar'
GROSS = 'gross_calendar'
ORACLE = 'net_observed_pv_oracle'
DECOMP = 'net_gross_minus_observed_pv_oracle'
MODES = {
    NET: ('load_mw', False, 'calendar_only_retrospective'),
    GROSS: ('gross_load_mw', False, 'calendar_only_retrospective_reconstructed_gross'),
    ORACLE: ('load_mw', True, 'observed_pv_oracle'),
    DECOMP: ('load_mw', True, 'gross_minus_observed_pv_oracle'),
}
LEVEL_PAIRS = [('M0','M1'),('M1','M2'),('M0','M2'),('M0','M0-H')]

def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--region', choices=REGIONS, default='QLD1')
    p.add_argument('--solar', action='store_true', help='Run common PV sample, including observed-PV oracle and decomposition')
    p.add_argument('--review', nargs='+', choices=WINDOWS, help='Historical pilot review; no pooled result or independent test claim')
    p.add_argument('--train-start', default='2024-01-01')
    p.add_argument('--dev-end', default='2026-01-01')
    p.add_argument('--validation-starts', nargs='+', default=['2025-01-01','2025-04-01','2025-07-01','2025-10-01'])
    p.add_argument('--release-delay-hours', type=float, default=0.)
    p.add_argument('--output-dir', default='outputs')
    p.add_argument('--mock', action='store_true')
    return p.parse_args(argv)

def make_windows(args):
    if args.review:
        if len(set(args.review)) != len(args.review):
            raise ValueError('Duplicate review IDs')
        if (args.train_start != '2024-01-01' or args.dev_end != '2026-01-01'
            or args.validation_starts != ['2025-01-01','2025-04-01','2025-07-01','2025-10-01']):
            raise ValueError('--review uses fixed E1-E4 windows; do not combine with custom development dates')
        return [(e, *WINDOWS[e]) for e in args.review]
    # Refuse timestamp strings and ambiguous dates; folds are local calendar dates.
    for value in [args.train_start,args.dev_end,*args.validation_starts]:
        try:
            canonical=pd.Timestamp(value).strftime('%Y-%m-%d')
        except (ValueError,TypeError) as exc:
            raise ValueError('Use YYYY-MM-DD dates') from exc
        if canonical != value:
            raise ValueError('Use YYYY-MM-DD dates')
    # Reuse the v3.1 chronological lock and minimum nominal history.
    return [(s, args.train_start, s, e) for s,e in folds(args)]

def fit_one(arch, level, xx, y, xt, oracle):
    if arch.family == 'ridge':
        # Same SVD alpha=1 reference as v3.1 sensitivity (not old LSQR).
        c = Candidate(RIDGE,'ridge',alpha=ALPHA)
        pred, co, _ = fit_ridge_candidate(xx,y,xt,level,c,oracle)
        return pred, co, None
    if arch.family == 'gbdt':
        model = CalendarGBDT(level, observed_pv=oracle).fit(xx,y)
        return model.predict(xt).to_numpy(), {}, model
    model = InteractionGAM(level,arch,observed_pv=oracle).fit(xx,y)
    return model.predict(xt).to_numpy(), dict(zip(model.feature_names_,map(float,model.coef_))), model

def metadata(out, args, windows, source):
    doc = dict(version='v5',run_id=out.name,purpose='historical_pilot_review_no_selection' if args.review else 'development_family_comparison_no_selection',
               independent_confirmation=False,region=args.region,solar=args.solar,
               evaluation_windows=[dict(fold=f,train_start=s,eval_start=v,eval_end_exclusive=e) for f,s,v,e in windows],
               arguments=vars(args),source_per_load=source,architectures=[asdict(a) for a in ARCHITECTURES],
               features=FEATURES,alpha=ALPHA,gam_lambda=LAM,hour_basis=12,month_basis=6,degree=3,
               interaction_centering='uniform full discrete hour/month/weekday domains; pure product contrasts',
               interaction_penalty='cyclic hour/month second difference plus ridge; weekday unordered',
               ridge_solver='svd',release_delay_hours_assumed=args.release_delay_hours,
               origin_local_hour=12,fit='fixed per fold; labels available before first origin',
               library_git_commit='6c83fb38f4d70919faa2bcd0d1a4461076aa7036',
               shared_pv_qc='net OK and PV OK/DEGRADED_QI with two half-hour measurements and allowed QI; no imputation',
               modes={k:dict(target_metric=v[0],information_mode=v[2]) for k,v in MODES.items() if args.solar or k==NET},
               m3_status='deferred by project decision; not implemented; PV oracle is not M3',
               gbdt_status='implemented M0/M1/M2/M0-H; M3 deferred; one fixed candidate, zero tuning trials',
               gbdt_config=GBDT_CONFIG,gbdt_encoding='numeric hour/month plus fixed sine/cosine, weekday one-hot, authorised trend/holiday/PV only',
               gbdt_tuning_budget=0,random_seed=42,
               main_family_candidate=PRIMARY_GAM,second_family_candidate=GBDT,
               a_group_status='wide exports prepared; loadpulse_stats integration not yet verified',
               selection='none; shared architecture across M0/M1/M2; independent new period needed before final claims',
               known_pilots=['2025-01','2026-01'],
               python_version=platform.python_version(),packages={k:importlib.metadata.version(k) for k in ['numpy','pandas','scikit-learn','threadpoolctl']},
               code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))})
    (out/'experiment.json').write_text(json.dumps(doc,indent=2,ensure_ascii=False,default=str),encoding='utf-8')

def summarize_pairs(table, group_cols):
    """Paired same-target contrasts, on rigorously shared valid samples."""
    rows=[]
    for _,part in table.groupby(group_cols,sort=False,dropna=False) if group_cols else [(None,table)]:
        ix=part.set_index(['candidate','level','mode'],verify_integrity=True)
        modes=part['mode'].unique().tolist()
        def pair(ref,can,kind):
            a,b=ix.loc[ref],ix.loc[can]
            if a.target_metric!=b.target_metric or a.n_valid!=b.n_valid or a.n_expected!=b.n_expected:
                raise ValueError('Paired contrast target / sample mismatch')
            keys=['candidate','level','mode']
            row={k:a[k] for k in group_cols}
            row.update(comparison_type=kind,target_metric=a.target_metric,n_expected=int(a.n_expected),n_paired=int(a.n_valid))
            row.update({'reference_'+k:v for k,v in zip(keys,ref)})
            row.update({'candidate_'+k:v for k,v in zip(keys,can)})
            row.update(reference_mae_mw=a.mae_mw,candidate_mae_mw=b.mae_mw,
                       delta_mae_mw=a.mae_mw-b.mae_mw,delta_rmse_mw=a.rmse_mw-b.rmse_mw,
                       delta_bias_mw=a.bias_mw-b.bias_mw)
            rows.append(row)
        for mode in modes:
            for level in FEATURES:
                for arch in ARCHITECTURES:
                    if arch.family=='gam' and arch.name!=BASE:
                        pair((BASE,level,mode),(arch.name,level,mode),'architecture_vs_additive')
                pair((RIDGE,level,mode),(BASE,level,mode),'gam_vs_ridge')
                pair((PRIMARY_GAM,level,mode),(GBDT,level,mode),'gbdt_vs_gam_D')
                pair((BASE,level,mode),(GBDT,level,mode),'gbdt_vs_gam_A')
                pair((RIDGE,level,mode),(GBDT,level,mode),'gbdt_vs_ridge')
                pair(('gam_B_hour_month',level,mode),('gam_D_both',level,mode),'add_weekday_given_month')
                pair(('gam_C_hour_weekday',level,mode),('gam_D_both',level,mode),'add_month_given_weekday')
            for arch in ARCHITECTURES:
                for ref,can in LEVEL_PAIRS:
                    pair((arch.name,ref,mode),(arch.name,can,mode),'information_increment')
        if DECOMP in modes:
            for arch in ARCHITECTURES:
                for level in FEATURES:
                    pair((arch.name,level,NET),(arch.name,level,ORACLE),'observed_pv_oracle')
                    pair((arch.name,level,NET),(arch.name,level,DECOMP),'gross_minus_observed_pv_oracle')
                    pair((arch.name,level,ORACLE),(arch.name,level,DECOMP),'oracle_path_comparison')
    return pd.DataFrame(rows)

def robustness_metrics(table, group_cols):
    """Do the candidate families agree on direction of conditional increments?

    Raw differences, not hypothesis tests. No test-period thresholds or selection.
    """
    rows=[]
    for _,part in table.groupby(group_cols,sort=False,dropna=False) if group_cols else [(None,table)]:
        ix=part.set_index(['candidate','level','mode'],verify_integrity=True)
        for mode in part['mode'].unique():
            for ref,can in LEVEL_PAIRS:
                ag,bg=ix.loc[(PRIMARY_GAM,ref,mode)],ix.loc[(PRIMARY_GAM,can,mode)]
                at,bt=ix.loc[(GBDT,ref,mode)],ix.loc[(GBDT,can,mode)]
                if len({r.n_valid for r in (ag,bg,at,bt)})!=1 or len({r.target_metric for r in (ag,bg,at,bt)})!=1:
                    raise ValueError('Robustness sample or target mismatch')
                row={k:ag[k] for k in group_cols}
                row.update(mode=mode,target_metric=ag.target_metric,reference_level=ref,candidate_level=can,n_paired=int(ag.n_valid))
                for metric in ('mae_mw','rmse_mw'):
                    g=float(ag[metric]-bg[metric]); t=float(at[metric]-bt[metric])
                    row['gam_D_delta_'+metric]=g
                    row['gbdt_delta_'+metric]=t
                    row['same_direction_'+metric]=bool(np.sign(g)==np.sign(t))
                rows.append(row)
    return pd.DataFrame(rows)

def pooled(df):
    keys=['candidate','family','level','mode','target_metric','information_mode']
    a=df.groupby(keys,as_index=False).agg(folds=('fold','nunique'),n_expected=('n_expected','sum'),
        n_valid=('n_valid','sum'),sum_abs=('sum_abs','sum'),sum_squared=('sum_squared','sum'),sum_residual=('sum_residual','sum'))
    a['mae_mw']=a.sum_abs/a.n_valid
    a['rmse_mw']=np.sqrt(a.sum_squared/a.n_valid)
    a['bias_mw']=a.sum_residual/a.n_valid
    return a

def write_wide(out, records, meta, fold, cutoff, args, start, eval_start, eval_end):
    for a in ARCHITECTURES:
        for mode in [m for m in MODES if args.solar or m==NET]:
            ref=records[(a.name,'M0',mode)]
            keys=['timestamp','actual','origin_time','horizon','local_timestamp','is_valid','quality_flag']
            wide=ref[keys].copy()
            for level in FEATURES:
                p=records[(a.name,level,mode)]
                if not ref.timestamp.equals(p.timestamp) or not ref.actual.equals(p.actual) or not ref.is_valid.equals(p.is_valid):
                    raise ValueError('Wide export mismatch')
                wide[level]=p.prediction
            wide=wide.assign(family=a.family,candidate=a.name,mode=mode,target_metric=MODES[mode][0],
                information_mode=MODES[mode][2],region_id=args.region,data_source=meta['data_source'],
                data_version=meta['data_version'],unit='MW',timezone=meta['timezone'],model_version='v5',
                train_start_local=start,eval_start_local=eval_start,eval_end_local_exclusive=eval_end,
                fit_cutoff_utc=cutoff,run_id=out.name,fold=fold,split='historical_review' if args.review else 'development')
            folder=out/'wide'/fold/mode/a.name
            folder.mkdir(parents=True)
            csv(wide,folder/'predictions.csv')
            csv(wide.loc[wide.is_valid,['timestamp','actual','M0','M1','M2']],folder/'predictions_common_valid.csv')

def run(args, loader=None):
    windows=make_windows(args)
    # For development, load once with the exclusive dev cutoff. For each
    # historical review use its own requested start/end and Trend origin.
    out=outdir(args,'family_review' if args.review else 'family_development')
    def log(message):
        line=f'{datetime.now(timezone.utc).isoformat()} {message}'
        with (out/'run_log.txt').open('a',encoding='utf-8') as fp:
            fp.write(line+'\n')
        print(message,flush=True)
    log('START v5; '+json.dumps(vars(args),sort_keys=True))
    tables=[]; all_predictions=[]; coefficients=[]; effects=[]; gbdt_fits=[]; fold_audit=[]; sample_audit=[]; source=[]
    if not args.review:
        loaded=prepare(args,args.train_start,args.dev_end,args.solar,loader)
        source.append(loaded[-1])
    with threadpool_limits(limits=1):
        for fold,start,ts,end in windows:
            data,x,ok,meta=prepare(args,start,end,args.solar,loader) if args.review else loaded
            if args.review:
                source.append(dict(fold=fold,**meta))
            train,target,valid,cut=split(data,ok,meta['timezone'],ts,end,args.release_delay_hours)
            xx=x.loc[train]
            xt=x.loc[valid.index[valid]]
            tz=meta['timezone']
            fold_audit.append(dict(fold=fold,train_start_local=start,eval_start_local=ts,eval_end_local_exclusive=end,
                train_rows=int(train.sum()),n_expected=len(target),n_valid=int(valid.sum()),n_excluded_eval=len(target)-int(valid.sum()),
                first_train_utc=data.loc[train,'timestamp'].min(),last_train_utc=data.loc[train,'timestamp'].max(),
                fit_cutoff_utc=cut,training_months=int(xx.month.nunique()),
                excluded_covid_training=int((data.excluded_covid&data.timestamp.lt(local_boundary(ts,tz))).sum())))
            # All model/mode predictions share the common validity mask.
            audit_cols=['timestamp','actual','source_quality_flag','actual_ok','excluded_covid','day_type']
            if args.solar:
                audit_cols+=['rooftop_pv_mw','gross_load_mw','pv_quality_flag','pv_interval_count','pv_mean_qi','pv_ok']
            audit=data.loc[data.timestamp.lt(local_boundary(end,tz)),audit_cols].copy()
            audit['fold']=fold
            audit['calendar_ok']=x.loc[audit.index,FEATURES['M2']].notna().all(axis=1)
            audit['available_before_fit']=audit.timestamp+pd.Timedelta(hours=1+args.release_delay_hours)<=cut
            audit['nominal_training']=audit.timestamp.lt(local_boundary(ts,tz))
            audit['train_eligible']=train.loc[audit.index]
            audit['evaluation_target']=audit.index.isin(target.index)
            audit['evaluation_valid']=audit.evaluation_target&ok.loc[audit.index]
            sample_audit.append(audit)
            records={}
            eval_modes=[NET,GROSS,ORACLE] if args.solar else [NET]
            for arch in ARCHITECTURES:
                for level in FEATURES:
                    fitted={}
                    for mode in eval_modes:
                        metric,oracle,info=MODES[mode]
                        ycol='actual' if metric=='load_mw' else metric
                        pred,co,model=fit_one(arch,level,xx,data.loc[train,ycol],xt,oracle)
                        fitted[mode]=pred
                        key=dict(fold=fold,candidate=arch.name,family=arch.family,level=level,mode=mode,
                                 target_metric=metric,information_mode=info)
                        coefficients.extend(dict(**key,feature=k,coefficient=v) for k,v in co.items())
                        if arch.family == 'gbdt':
                            gbdt_fits.append(dict(**key,train_rows=len(xx),n_iterations=int(model.estimator_.n_iter_),
                                                  feature_names=json.dumps(model.feature_names_),
                                                  config=json.dumps(GBDT_CONFIG,sort_keys=True)))
                        if arch.family == 'gam':
                            for term in model.terms:
                                surface=model.interaction_surface(term)
                                effects.extend(dict(**key,term='hour_x_'+term,hour=int(h),other_value=int(k),effect_mw=float(surface[i,j]))
                                    for i,h in enumerate(DOMAIN['hour']) for j,k in enumerate(DOMAIN[term]))
                    if args.solar:
                        # Reuse EXACTLY the calendar gross prediction; no fourth fit.
                        fitted[DECOMP]=fitted[GROSS]-data.loc[xt.index,'rooftop_pv_mw'].to_numpy()
                    for mode,pred in fitted.items():
                        metric,_,info=MODES[mode]
                        ycol='actual' if metric=='load_mw' else metric
                        key=dict(fold=fold,candidate=arch.name,family=arch.family,level=level,mode=mode,
                                 target_metric=metric,information_mode=info)
                        table=dict(**key,train_rows=len(xx),n_expected=len(target),**losses(data.loc[xt.index,ycol],pred))
                        tables.append(table)
                        columns=['timestamp','origin_time','horizon','day_type','source_quality_flag','actual_ok']
                        if args.solar:
                            columns+=['rooftop_pv_mw','gross_load_mw','pv_quality_flag','pv_ok']
                        frame=target[columns].copy()
                        frame['actual']=target[ycol]
                        frame['net_actual']=target.actual
                        frame['prediction']=np.nan
                        frame.loc[xt.index,'prediction']=pred
                        frame['is_valid']=valid
                        frame['quality_flag']=np.select([
                            (~target.actual_ok).to_numpy(bool),
                            (~target.pv_ok).to_numpy(bool) if args.solar else np.zeros(len(target),dtype=bool),
                            (~x.loc[target.index,FEATURES['M2']].notna().all(axis=1)).to_numpy(bool)],
                            ['invalid_net','invalid_pv','unavailable_calendar'],default='ok')
                        frame['residual']=(frame.actual-frame.prediction).where(valid)
                        frame['loss']=frame.residual.abs()
                        frame['squared_loss']=frame.residual**2
                        frame['local_timestamp']=frame.timestamp.dt.tz_convert(tz).astype(str)
                        frame['local_hour']=frame.timestamp.dt.tz_convert(tz).dt.hour
                        frame['local_month']=frame.timestamp.dt.tz_convert(tz).dt.month
                        frame['local_weekday']=frame.timestamp.dt.tz_convert(tz).dt.dayofweek+1
                        frame=frame.assign(**key,region_id=args.region,run_id=out.name,model_version='v5',
                            data_source=meta['data_source'],data_version=meta['data_version'],fit_cutoff_utc=cut,
                            split='historical_review' if args.review else 'development')
                        records[(arch.name,level,mode)]=frame
                        all_predictions.append(frame)
            write_wide(out,records,meta,fold,cut,args,start,ts,end)
            log(f'{fold}: {len(xx)} train / {len(xt)}/{len(target)} valid; {len(ARCHITECTURES)*len(FEATURES)*len(eval_modes)} fits')

    df=pd.DataFrame(tables)
    predictions=pd.concat(all_predictions,ignore_index=True)
    if predictions.duplicated(['fold','candidate','level','mode','timestamp']).any():
        raise ValueError('Duplicate predictions')
    # Retain per-fold, per-hour structure for downstream analysis. No plots
    # required; loss is retained even for high-error valid rows.
    by_hour=predictions.groupby(['fold','candidate','family','level','mode','target_metric','local_hour'],as_index=False).agg(
        n_expected=('is_valid','size'),n_valid=('is_valid','sum'),mae_mw=('loss','mean'),
        mse_mw2=('squared_loss','mean'),bias_mw=('residual','mean'))
    by_hour['rmse_mw']=np.sqrt(by_hour.pop('mse_mw2'))
    for name,t in [('fold_metrics',df),('fold_comparisons',summarize_pairs(df,['fold'])),
                   ('fold_robustness',robustness_metrics(df,['fold'])),('gbdt_fit_audit',pd.DataFrame(gbdt_fits)),
                   ('predictions',predictions),('hourly_metrics',by_hour),
                   ('fold_audit',pd.DataFrame(fold_audit)),('sample_audit',pd.concat(sample_audit,ignore_index=True)),
                   ('model_coefficients',pd.DataFrame(coefficients)),('interaction_effects',pd.DataFrame(effects)),
                   ('architecture_grid',pd.DataFrame([asdict(a) for a in ARCHITECTURES]))]:
        csv(t,out/(name+'.csv'))
    if not args.review:
        a=pooled(df)
        csv(a,out/'development_summary.csv')
        csv(summarize_pairs(a,[]),out/'development_comparisons.csv')
        csv(robustness_metrics(a,[]),out/'development_robustness.csv')
    metadata(out,args,windows,source)
    log('SUCCESS; output: '+str(out))
    return out

if __name__=='__main__':
    run(arguments())
