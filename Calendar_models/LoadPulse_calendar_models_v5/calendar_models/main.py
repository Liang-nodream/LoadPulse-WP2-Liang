"""LoadPulse v3 | fixed-fit Ridge vs cyclic P-spline GAM, M0–M2 + M0-H pilot."""
import argparse
import json
import math
import hashlib
from pathlib import Path
from uuid import uuid4
import importlib.metadata
import numpy as np
import pandas as pd
from data_loader import REGIONS, load_region, local_boundary
from models import FEATURES, build_features, fit_model, predict_model
from gam_model import CalendarGAM, GAM_SPEC

PRESETS = {'pilot': ('2024-01-01','2025-01-01','2025-02-01'),
           'pre': ('2018-01-01','2019-01-01','2020-01-01'),
           'post': ('2024-01-01','2025-01-01','2026-01-01')}
KEY = ['run_id','data_source','region_id','data_version','information_mode','split','timestamp','origin_time','horizon']
VERSIONS = {'ridge':'calendar_ridge_pilot_v2','gam':'calendar_cyclic_pspline_gam_v3'}
PAIRS = [('M0','M1'),('M1','M2'),('M0','M2'),('M0','M0-H'),('M0-H','M2'),('M1','M0-H')]
COLS = ['timestamp','origin_time','horizon','split','model_id','model_version','actual','prediction','residual','loss','quality_flag','is_valid','run_id','region_id','data_version','information_mode','data_source','fit_id','squared_loss','local_timestamp','source_quality_flag','day_type','family','level','fit_cutoff_utc']


def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--region', choices=REGIONS, default='QLD1')
    p.add_argument('--period', choices=PRESETS, default='pilot')
    p.add_argument('--train-start'); p.add_argument('--test-start'); p.add_argument('--test-end',help='Exclusive local date')
    p.add_argument('--alpha',type=float,default=1.)
    p.add_argument('--gam-lam',type=float,default=10.)
    p.add_argument('--release-delay-hours',type=float,default=0.)
    p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent/'outputs')
    p.add_argument('--no-plots',action='store_true')
    p.add_argument('--mock',action='store_true',help='Synthetic engineering test, not evidence')
    return p.parse_args(argv)


def schedule(target,tz):
    t=target.timestamp.dt.tz_convert(tz)
    origin=(t.dt.tz_localize(None).dt.normalize()-pd.Timedelta(days=1)+pd.Timedelta(hours=12)).dt.tz_localize(tz).dt.tz_convert('UTC')
    return target.assign(origin_time=origin,horizon=(target.timestamp-origin)/pd.Timedelta(hours=1))


def metrics(frame, mask=None):
    v=frame.loc[frame.is_valid if mask is None else mask]
    if v.empty: return dict(n_expected=len(frame),n_valid=0,mae_mw=None,rmse_mw=None,bias_mw=None)
    return dict(n_expected=len(frame),n_valid=len(v),mae_mw=float(v.loss.mean()),rmse_mw=float(np.sqrt(v.squared_loss.mean())),bias_mw=float(v.residual.mean()))


def make_pair(a,b):
    p=a[KEY+['actual','loss','is_valid']].merge(b[KEY+['actual','loss','is_valid']],on=KEY,how='outer',suffixes=('_reference','_candidate'),validate='one_to_one',indicator=True)
    if not p['_merge'].eq('both').all(): raise ValueError('Different target grids')
    if not (p.actual_reference.eq(p.actual_candidate)|(p.actual_reference.isna()&p.actual_candidate.isna())).all(): raise ValueError('Different actual values')
    ref,can=a.model_id.iloc[0],b.model_id.iloc[0]
    p['reference_model'],p['candidate_model']=ref,can
    p['is_paired']=p.is_valid_reference & p.is_valid_candidate
    p['delta_loss']=(p.loss_reference-p.loss_candidate).where(p.is_paired)
    p['comparison_type']='cross_family_same_level' if a.family.iloc[0]!=b.family.iloc[0] else 'within_family'
    s=dict(reference_model=ref,candidate_model=can,comparison_type=p.comparison_type.iloc[0],n_expected=len(p),n_valid_ref=int(p.is_valid_reference.sum()),n_valid_candidate=int(p.is_valid_candidate.sum()),n_paired=int(p.is_paired.sum()),mean_delta_loss_mw=p.delta_loss.mean(),paired_mae_reference_mw=p.loc[p.is_paired,'loss_reference'].mean(),paired_mae_candidate_mw=p.loc[p.is_paired,'loss_candidate'].mean())
    return p.drop(columns='_merge'),s


def csv(frame,path):
    frame.to_csv(path,index=False,date_format='%Y-%m-%dT%H:%M:%SZ')


def plots(records,out):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    for level in FEATURES:
        a,b=records['ridge_'+level],records['gam_'+level]
        fig,ax=plt.subplots(2,1,figsize=(14,6),sharex=True)
        ax[0].plot(a.timestamp,a.actual.where(a.actual_ok),label='Actual',linewidth=1)
        for p in (a,b):
            ax[0].plot(p.timestamp,p.prediction,label=p.family.iloc[0].upper(),linewidth=.9)
            ax[1].plot(p.timestamp,p.residual,label=p.family.iloc[0].upper(),linewidth=.8)
        ax[0].set_ylabel('Net dispatch load (MW)'); ax[1].set_ylabel('Actual - prediction (MW)'); ax[1].set_xlabel('UTC'); ax[1].axhline(0,linewidth=.7)
        for q in ax:q.legend()
        fig.suptitle(f'{a.region_id.iloc[0]} | {level} | Pilot'); fig.tight_layout(); fig.savefig(out/f'{level}_comparison.png',dpi=140); plt.close(fig)
    for family in VERSIONS:
        fig,ax=plt.subplots(figsize=(14,4)); a=records[family+'_M0']; ax.plot(a.timestamp,a.actual.where(a.actual_ok),label='Actual',linewidth=1)
        for level in FEATURES:
            p=records[family+'_'+level]; ax.plot(p.timestamp,p.prediction,label=level,linewidth=.8)
        ax.set(xlabel='UTC',ylabel='Net dispatch load (MW)',title=f'{family.upper()} | Pilot'); ax.legend();fig.tight_layout();fig.savefig(out/family/'all_models_comparison.png',dpi=140);plt.close(fig)
        for level in FEATURES:
            p=records[family+'_'+level]; fig,ax=plt.subplots(2,1,figsize=(14,6),sharex=True)
            ax[0].plot(p.timestamp,p.actual.where(p.actual_ok),label='Actual',linewidth=.9);ax[0].plot(p.timestamp,p.prediction,label=level,linewidth=.9);ax[0].legend();ax[0].set_ylabel('Net dispatch load (MW)')
            ax[1].plot(p.timestamp,p.residual,linewidth=.8);ax[1].axhline(0,linewidth=.7);ax[1].set(xlabel='UTC',ylabel='Actual - prediction (MW)');fig.tight_layout();fig.savefig(out/family/f'{level}_prediction.png',dpi=140);plt.close(fig)


def run(args,loader=None):
    if not all(map(math.isfinite,[args.alpha,args.gam_lam,args.release_delay_hours])) or args.alpha<=0 or args.gam_lam<0 or args.release_delay_hours<0: raise ValueError('Invalid alpha, lambda or release delay')
    start,test_start,end=[pd.Timestamp(v).strftime('%Y-%m-%d') for v in (args.train_start or PRESETS[args.period][0],args.test_start or PRESETS[args.period][1],args.test_end or PRESETS[args.period][2])]
    if not start<test_start<end: raise ValueError('Require train_start < test_start < test_end')
    if args.mock and loader is None:
        from mock_data import fake_loader
        loader=fake_loader
    tz=REGIONS[args.region]; data,version=load_region(args.region,start,end,loader)
    cutoff=local_boundary(test_start,tz); target=schedule(data.loc[(data.timestamp>=cutoff)&~data.excluded_covid].copy(),tz)
    if target.empty: raise ValueError('No eligible evaluation targets')
    fit_cutoff=target.origin_time.min(); available=data.timestamp+pd.Timedelta(hours=1+args.release_delay_hours)
    x=build_features(data,tz,local_boundary(start,tz))
    nominal=data.timestamp.lt(cutoff)&~data.excluded_covid
    train_mask=nominal&data.actual_ok&available.le(fit_cutoff)&x[FEATURES['M2']].notna().all(axis=1)
    if train_mask.sum()<24: raise ValueError('Fewer than 24 eligible training hours')
    if x.loc[train_mask,'month'].nunique()<12: print('[WARNING] Training does not cover all months')
    if x.loc[train_mask,['holiday_weekday','holiday_weekend']].sum().min()==0: print('[WARNING] Holiday stratum absent in training')
    run_id=uuid4().hex[:12]; source='aemo' if loader is None else 'mock'
    out=args.output_dir/args.region/f'{args.period}_{start}_{test_start}_{end}_{run_id}';out.mkdir(parents=True,exist_ok=False)
    for f in VERSIONS:(out/f).mkdir()
    csv(data.loc[data.excluded_covid,['timestamp','source_quality_flag']].assign(exclusion_reason='pheic_period'),out/'data_exclusion_audit.csv')
    # Preserve every excluded training row with its primary reason; no QC inputs to models.
    reasons=np.select([(~data.actual_ok).to_numpy(bool),(~available.le(fit_cutoff)).to_numpy(bool),(~x[FEATURES['M2']].notna().all(axis=1)).to_numpy(bool)],['invalid_actual','not_available_at_fit_cutoff','unavailable_feature'],default='eligible')
    audit=data.loc[nominal&~train_mask,['timestamp','source_quality_flag']].copy();audit['exclusion_reason']=reasons[nominal&~train_mask];csv(audit,out/'training_exclusion_audit.csv')
    records={};coefs=[];effects=[];summaries=[]
    for family in VERSIONS:
        for level in FEATURES:
            model_id=family+'_'+level
            xx=x.loc[train_mask]; yy=data.loc[train_mask,'actual']; xt=x.loc[target.index]
            if family=='ridge':
                model=fit_model(level,xx,yy,args.alpha); pred=predict_model(level,model,xt)
                r=model.named_steps['ridge']; names=['intercept',*model.named_steps['features'].get_feature_names_out()]; values=[r.intercept_,*r.coef_]
            else:
                model=CalendarGAM(level,args.alpha,args.gam_lam).fit(xx,yy); pred=model.predict(xt);names=model.feature_names_;values=model.coef_
                for term,vals in [('hour',list(range(24))),('month',list(range(1,13)))]:
                    ev=model.effect(term,vals); ev=ev-ev.mean()
                    effects.extend(dict(family=family,level=level,term=term,value=v,centered_effect_mw=float(e)) for v,e in zip(vals,ev))
            coefs.extend(dict(family=family,level=level,model_id=model_id,feature=str(n),coefficient=float(v)) for n,v in zip(names,values))
            p=target.copy();p['prediction']=pred; good=np.isfinite(p.prediction);p['is_valid']=p.actual_ok&good
            p['quality_flag']=np.select([p.source_quality_flag.eq('ABSENT_ROW').to_numpy(bool),p.source_quality_flag.eq('PARTIAL_HOUR').to_numpy(bool),(~np.isfinite(p.actual)).to_numpy(bool),(~p.actual_ok).to_numpy(bool),(~good).to_numpy(bool)],['missing_actual','invalid_observation','missing_actual','invalid_observation','unavailable_feature'],default='ok' if source=='aemo' else 'mock')
            p['residual']=(p.actual-p.prediction).where(p.is_valid);p['loss']=p.residual.abs();p['squared_loss']=p.residual**2
            p=p.assign(run_id=run_id,region_id=args.region,data_version=version,data_source=source,information_mode='retrospective',split='pilot',model_id=model_id,model_version=VERSIONS[family],fit_id=f'{run_id}_{model_id}',family=family,level=level,fit_cutoff_utc=fit_cutoff)
            p['local_timestamp']=p.timestamp.dt.tz_convert(tz).astype(str);records[model_id]=p
            # Family-local files retain the v2 model_id convention; combined files use unique IDs.
            csv(p[COLS].assign(model_id=level),out/family/f'predictions_{level}.csv')
            summaries.append(dict(family=family,level=level,model_id=model_id,train_rows=int(train_mask.sum()),**metrics(p)))
            print(f'[{args.region} | {model_id}] MAE={summaries[-1]["mae_mw"]} RMSE={summaries[-1]["rmse_mw"]} valid={summaries[-1]["n_valid"]}/{len(p)}')
    summary=pd.DataFrame(summaries);csv(summary,out/'model_metrics_comparison.csv');csv(pd.DataFrame(coefs),out/'model_coefficients.csv');csv(pd.DataFrame(effects),out/'gam_smooth_effects.csv')
    long=pd.concat([p[COLS] for p in records.values()],ignore_index=True);csv(long,out/'oos_predictions_pilot.csv')
    pairs=[];stats=[]
    for family in VERSIONS:
        fp=[];fs=[]
        for a,b in PAIRS:
            p,s=make_pair(records[family+'_'+a],records[family+'_'+b]);pairs.append(p);stats.append(s)
            fp.append(p.assign(reference_model=a,candidate_model=b));fs.append(dict(s,reference_model=a,candidate_model=b))
        csv(pd.concat(fp,ignore_index=True),out/family/'paired_losses.csv');csv(pd.DataFrame(fs),out/family/'paired_loss_summary.csv')
        csv(summary.loc[summary.family.eq(family)].assign(model_id=lambda d:d.level),out/family/'model_metrics_comparison.csv')
        csv(pd.DataFrame(coefs).loc[lambda d:d.family.eq(family)].assign(model_id=lambda d:d.level),out/family/'model_coefficients.csv')
        csv(long.loc[long.family.eq(family)].assign(model_id=lambda d:d.level),out/family/'oos_predictions_pilot.csv')
    cross=[];cross_stats=[]
    for level in FEATURES:
        p,s=make_pair(records['ridge_'+level],records['gam_'+level]);pairs.append(p);stats.append(s);cross.append(p);cross_stats.append(s)
    csv(pd.concat(pairs,ignore_index=True),out/'paired_losses.csv');csv(pd.DataFrame(stats),out/'paired_loss_summary.csv');csv(pd.concat(cross,ignore_index=True),out/'ridge_vs_gam_paired_losses.csv');csv(pd.DataFrame(cross_stats),out/'ridge_vs_gam_summary.csv')
    # A/C wide table: identical shared mask for all main levels across both families.
    common=pd.concat([records[f+'_'+m].is_valid for f in VERSIONS for m in ('M0','M1','M2')],axis=1).all(axis=1)
    common_all=pd.concat([p.is_valid for p in records.values()],axis=1).all(axis=1)
    csv(pd.DataFrame([dict(family=p.family.iloc[0],level=p.level.iloc[0],model_id=k,**metrics(p,common_all)) for k,p in records.items()]),out/'common_sample_metrics.csv')
    for family in VERSIONS:
        wide=target[['timestamp','actual','origin_time','horizon','source_quality_flag','actual_ok']].copy();wide['local_timestamp']=wide.timestamp.dt.tz_convert(tz).astype(str)
        for level in FEATURES:
            p=records[family+'_'+level];wide[level]=p.prediction;wide['valid_'+level]=p.is_valid;wide['quality_'+level]=p.quality_flag
        wide['common_valid_M0_M2']=common;wide['common_valid_all']=common_all;wide['family']=family;wide['region_id']=args.region;wide['data_version']=version;wide['model_version']=VERSIONS[family];wide['fit_cutoff_utc']=fit_cutoff;wide['split']='pilot';wide['information_mode']='retrospective';wide['unit']='MW';wide['timezone']=tz;wide['run_id']=run_id;wide['data_source']=source
        csv(wide,out/family/'predictions.csv')
        csv(wide.loc[common,['timestamp','actual','M0','M1','M2']],out/family/'predictions_common_valid.csv')
        csv(wide.loc[~common,['timestamp','actual','source_quality_flag','quality_M0','quality_M1','quality_M2']],out/family/'evaluation_exclusion_audit.csv')
    metadata=dict(run_id=run_id,data_version=version,data_source=source,region=args.region,timezone=tz,unit='MW',target='hourly mean net dispatch load',start_local=start,test_start_local=test_start,test_end_local_exclusive=end,period=args.period,split='pilot',confirmation=False,model_versions=VERSIONS,features=FEATURES,comparisons=PAIRS,alpha=args.alpha,gam_lam=args.gam_lam,gam_spec=GAM_SPEC,origin_local_hour=12,interval_hours=1,release_delay_hours_assumed=args.release_delay_hours,fit_cutoff_utc=fit_cutoff.isoformat(),last_train_target_utc=data.loc[train_mask,'timestamp'].max().isoformat(),nominal_eligible_train_rows=int(nominal.sum()),training_rows=int(train_mask.sum()),excluded_covid_rows=int(data.excluded_covid.sum()),n_grid_rows=len(data),n_expected_targets=len(target),n_common_valid_main=int(common.sum()),n_common_valid_all=int(common_all.sum()),covid_policy='local dates [2020-01-30,2023-05-06)',training_fixed=True,calibration=False,significance_testing=False,holiday_policy='PUBLIC_HOLIDAY split weekday/weekend',holiday_availability='retrospective statutory calendar; historical publication not verified',tuning='none; fixed candidate defaults',random_seed=None,m3_status='pending weather data',stats_integration='pending A group API',package_versions={k:importlib.metadata.version(k) for k in ['numpy','pandas','scikit-learn','matplotlib']},code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))},input_table_sha256=hashlib.sha256(pd.util.hash_pandas_object(data,index=True).to_numpy().tobytes()).hexdigest())
    if source=='aemo':
        from loadpulse_data import get_dataset_info
        metadata['package_versions']['loadpulse-data']=importlib.metadata.version('loadpulse-data')
        metadata['dataset_info']=get_dataset_info()
    metadata['target_metric']='load_mw'
    (out/'experiment.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    for family in VERSIONS:
        (out/family/'experiment.json').write_text(json.dumps(dict(metadata,family=family,model_version=VERSIONS[family]),indent=2,ensure_ascii=False),encoding='utf-8')
        csv(audit,out/family/'training_exclusion_audit.csv')
    if not args.no_plots:plots(records,out)
    print(f'Output: {out}');return out


if __name__=='__main__':run(arguments())
