"""v3-PV: matched-sample calendar net/gross forecasts and observed-PV oracle.

Oracle uses future observed PV, intentionally retrospective, NOT a deployable forecast.
Original net-only experiment remains main.py.
"""
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from uuid import uuid4
import numpy as np
import pandas as pd
from data_loader import REGIONS, load_region, local_boundary
from main import arguments, PRESETS, VERSIONS, schedule, csv, metrics
from models import FEATURES, build_features, fit_model, predict_model
from gam_model import CalendarGAM, GAM_SPEC

MODES = {'net_calendar': ('load_mw', False), 'gross_calendar': ('gross_load_mw', False),
         'net_observed_pv_oracle': ('load_mw', True)}


def run_solar(args, loader=None):
    if not all(map(math.isfinite, [args.alpha,args.gam_lam,args.release_delay_hours])) or args.alpha<=0 or args.gam_lam<0 or args.release_delay_hours<0:
        raise ValueError('Invalid alpha, lambda or release delay')
    start,test_start,end=[pd.Timestamp(v).strftime('%Y-%m-%d') for v in (args.train_start or PRESETS[args.period][0],args.test_start or PRESETS[args.period][1],args.test_end or PRESETS[args.period][2])]
    if not start<test_start<end: raise ValueError('Require train_start < test_start < test_end')
    if args.mock and loader is None:
        from mock_data import fake_solar_loader
        loader=fake_solar_loader
    source='aemo' if loader is None else 'mock'
    tz=REGIONS[args.region]
    data,base_version=load_region(args.region,start,end,loader,solar=True)
    dataset_info={}
    if source=='aemo':
        from loadpulse_data import get_dataset_info
        dataset_info=get_dataset_info()
        if dataset_info['package_version']!='2.2.0': raise RuntimeError('Incorrect data package')
    cutoff=local_boundary(test_start,tz)
    target=schedule(data.loc[data.timestamp.ge(cutoff)&~data.excluded_covid].copy(),tz)
    if target.empty: raise ValueError('No evaluation targets')
    fit_cutoff=target.origin_time.min()
    available=data.timestamp+pd.Timedelta(hours=1+args.release_delay_hours)
    x=build_features(data,tz,local_boundary(start,tz))
    calendar_ok=x[FEATURES['M2']].notna().all(axis=1)
    nominal=data.timestamp.lt(cutoff)&~data.excluded_covid
    net_mask=nominal&data.actual_ok&available.le(fit_cutoff)&calendar_ok
    # All three modes share EXACTLY the same training rows, even net baseline.
    train_mask=net_mask&data.pv_ok
    if train_mask.sum()<24: raise ValueError('Fewer than 24 common training hours; check PV coverage (starts 2016-07-31T14Z) and QC')
    if not (target.actual_ok&target.pv_ok&calendar_ok.loc[target.index]).any(): raise ValueError('No common evaluation hours')
    if x.loc[train_mask,'month'].nunique()<12: print('[WARNING] Common training lacks some calendar months')
    # PV actual only allowed in explicitly named oracle. GW scaling for alpha penalty.
    x['pv_gw']=data.rooftop_pv_mw.where(data.pv_ok)/1000.
    run_id=uuid4().hex[:12]
    out=args.output_dir/'solar'/args.region/f'{args.period}_{start}_{test_start}_{end}_{run_id}'
    out.mkdir(parents=True,exist_ok=False)
    audit=data[['timestamp','actual','rooftop_pv_mw','gross_load_mw','source_quality_flag','pv_quality_flag','pv_mean_qi','pv_interval_count','actual_ok','pv_ok','excluded_covid']].copy()
    audit['calendar_ok']=calendar_ok; audit['net_train_eligible']=net_mask; audit['common_train_eligible']=train_mask
    audit['available_before_fit']=available.le(fit_cutoff); audit['evaluation_target']=audit.index.isin(target.index)
    audit['common_eval_eligible']=audit.evaluation_target&audit.actual_ok&audit.pv_ok&audit.calendar_ok
    csv(audit,out/'sample_audit.csv')
    records={}; summaries=[]; coefs=[]; effects=[]; hourly=[]
    eval_common=target.actual_ok&target.pv_ok&calendar_ok.loc[target.index]
    xx=x.loc[train_mask]; xt=x.loc[target.index]
    for family in VERSIONS:
        for level in FEATURES:
            for mode,(metric,oracle) in MODES.items():
                ycol='actual' if metric=='load_mw' else metric
                yy=data.loc[train_mask,ycol]
                if family=='ridge':
                    m=fit_model(level,xx,yy,args.alpha,observed_pv=oracle)
                    pred=predict_model(level,m,xt,observed_pv=oracle)
                    ridge=m.named_steps['ridge']; names=['intercept',*m.named_steps['features'].get_feature_names_out()]; values=[ridge.intercept_,*ridge.coef_]
                else:
                    m=CalendarGAM(level,args.alpha,args.gam_lam,observed_pv=oracle).fit(xx,yy); pred=m.predict(xt)
                    names=m.feature_names_;values=m.coef_
                    for term,vals in [('hour',range(24)),('month',range(1,13))]:
                        vals=list(vals);ev=m.effect(term,vals);ev=ev-ev.mean()
                        effects.extend(dict(family=family,level=level,mode=mode,target_metric=metric,term=term,value=v,centered_effect_mw=float(e)) for v,e in zip(vals,ev))
                mid=f'{family}_{level}_{mode}'
                coefs.extend(dict(family=family,level=level,mode=mode,target_metric=metric,model_id=mid,feature=str(n),coefficient=float(v)) for n,v in zip(names,values))
                p=target[['timestamp','origin_time','horizon','day_type','source_quality_flag','pv_quality_flag','pv_ok','rooftop_pv_mw','gross_load_mw']].copy()
                p['net_actual']=target.actual;p['actual']=target[ycol];p['prediction']=pred
                p['is_valid']=eval_common&np.isfinite(pred)
                if not p.is_valid.equals(eval_common): raise ValueError('Unexpected missing model prediction on common valid sample')
                p['quality_flag']=np.select([(~target.actual_ok).to_numpy(bool),(~target.pv_ok).to_numpy(bool),(~calendar_ok.loc[target.index]).to_numpy(bool)],['invalid_net','invalid_pv','unavailable_calendar'],default='ok' if source=='aemo' else 'mock')
                p['residual']=(p.actual-p.prediction).where(p.is_valid); p['loss']=p.residual.abs();p['squared_loss']=p.residual**2
                p['local_timestamp']=p.timestamp.dt.tz_convert(tz).astype(str); p['local_hour']=p.timestamp.dt.tz_convert(tz).dt.hour
                p=p.assign(family=family,level=level,mode=mode,target_metric=metric,model_id=mid,model_version=VERSIONS[family]+('_pv_oracle' if oracle else ''),data_source=source,data_version=base_version,library_version='2.2.0' if source=='aemo' else 'mock',run_id=run_id,fit_id=run_id+'_'+mid,region_id=args.region,split='pilot',fit_cutoff_utc=fit_cutoff,information_mode='observed_pv_oracle' if oracle else 'calendar_only_retrospective')
                records[(family,level,mode)]=p
                summaries.append(dict(family=family,level=level,mode=mode,target_metric=metric,model_id=mid,train_rows=int(train_mask.sum()),**metrics(p)))
                for h,g in p.groupby('local_hour'):
                    hourly.append(dict(family=family,level=level,mode=mode,target_metric=metric,local_hour=h,**metrics(g)))
                print(f'{mid}: MAE {summaries[-1]["mae_mw"]:.2f} MW; {int(p.is_valid.sum())}/{len(p)}')
    summary=pd.DataFrame(summaries); csv(summary,out/'model_metrics_comparison.csv');csv(pd.DataFrame(coefs),out/'model_coefficients.csv');csv(pd.DataFrame(effects),out/'gam_smooth_effects.csv');csv(pd.DataFrame(hourly),out/'hourly_metrics.csv')
    csv(pd.concat(records.values(),ignore_index=True),out/'oos_predictions_pilot.csv')
    # Compare ONLY the same target using paired loss. Gross is a different target.
    paired=[]; pair_summary=[]; gross_summary=[]; family_summary=[]
    for f in VERSIONS:
        for l in FEATURES:
            a,g,b=[records[(f,l,k)] for k in MODES]
            if not a.timestamp.equals(b.timestamp) or not a.actual.equals(b.actual): raise ValueError('Pair mismatch')
            if not a.is_valid.equals(b.is_valid) or not a.is_valid.equals(g.is_valid): raise ValueError('Validity mismatch')
            valid=a.is_valid
            q=a[['timestamp','origin_time','horizon','actual','is_valid','rooftop_pv_mw','pv_quality_flag','local_hour','day_type']].copy()
            q['family']=f;q['level']=l;q['run_id']=run_id;q['region_id']=args.region;q['target_metric']='load_mw';q['candidate_information_mode']='observed_pv_oracle';q['reference_prediction']=a.prediction;q['candidate_prediction']=b.prediction;q['reference_loss']=a.loss;q['candidate_loss']=b.loss;q['delta_loss_mw']=a.loss-b.loss
            paired.append(q)
            pair_summary.append(dict(family=f,level=l,n_expected=len(q),n_paired=int(valid.sum()),net_calendar_mae_mw=a.loss.mean(),net_oracle_mae_mw=b.loss.mean(),mean_delta_loss_mw=q.delta_loss_mw.mean(),net_calendar_rmse_mw=metrics(a)['rmse_mw'],net_oracle_rmse_mw=metrics(b)['rmse_mw'],net_calendar_bias_mw=metrics(a)['bias_mw'],net_oracle_bias_mw=metrics(b)['bias_mw'],information_mode='observed_pv_oracle'))
            gross_summary.append(dict(family=f,level=l,n_common=int(valid.sum()),net_mae_mw=a.loss.mean(),gross_mae_mw=g.loss.mean(),net_rmse_mw=metrics(a)['rmse_mw'],gross_rmse_mw=metrics(g)['rmse_mw'],net_bias_mw=metrics(a)['bias_mw'],gross_bias_mw=metrics(g)['bias_mw'],interpretation='different_targets_not_information_gain'))
    for mode in MODES:
        for l in FEATURES:
            a,b=[records[(f,l,mode)] for f in VERSIONS]
            family_summary.append(dict(mode=mode,target_metric=MODES[mode][0],level=l,n_paired=int(a.is_valid.sum()),ridge_mae_mw=a.loss.mean(),gam_mae_mw=b.loss.mean(),mean_delta_loss_mw=(a.loss-b.loss).mean()))
    csv(pd.concat(paired,ignore_index=True),out/'pv_oracle_paired_losses.csv');csv(pd.DataFrame(pair_summary),out/'pv_oracle_summary.csv');csv(pd.DataFrame(gross_summary),out/'net_vs_gross_summary.csv');csv(pd.DataFrame(family_summary),out/'ridge_vs_gam_summary.csv')
    for mode in MODES:
        for f in VERSIONS:
            a=records[(f,'M0',mode)]; wide=a[['timestamp','actual','origin_time','horizon','local_timestamp','is_valid','pv_quality_flag']].copy()
            for l in FEATURES: wide[l]=records[(f,l,mode)].prediction
            wide=wide.assign(family=f,target_metric=MODES[mode][0],information_mode=a.information_mode.iloc[0],run_id=run_id,region_id=args.region,data_version=base_version,unit='MW',timezone=tz,model_version=a.model_version.iloc[0],fit_cutoff_utc=fit_cutoff,split='pilot',data_source=source)
            folder=out/mode/f;folder.mkdir(parents=True)
            csv(wide,folder/'predictions.csv');csv(wide.loc[wide.is_valid,['timestamp','actual','M0','M1','M2']],folder/'predictions_common_valid.csv')
    profile=target.loc[eval_common,['timestamp','actual','gross_load_mw','rooftop_pv_mw']].copy(); profile['local_hour']=profile.timestamp.dt.tz_convert(tz).dt.hour
    profile=profile.groupby('local_hour').agg(net_mw=('actual','mean'),gross_mw=('gross_load_mw','mean'),pv_mw=('rooftop_pv_mw','mean'),n=('actual','size')).reset_index();csv(profile,out/'hourly_actual_profile.csv')
    meta=dict(run_id=run_id,region=args.region,timezone=tz,data_source=source,base_data_version=base_version,dataset_info=dataset_info,library_version='2.2.0' if source=='aemo' else 'mock',start_local=start,test_start_local=test_start,test_end_local_exclusive=end,split='pilot',confirmation=False,fit_cutoff_utc=fit_cutoff.isoformat(),last_train_target_utc=data.loc[train_mask,'timestamp'].max().isoformat(),training_rows=int(train_mask.sum()),net_only_eligible_training_rows=int(net_mask.sum()),training_rows_removed_for_pv=int((net_mask&~data.pv_ok).sum()),n_expected_targets=len(target),n_common_valid=int(eval_common.sum()),excluded_covid_rows=int(data.excluded_covid.sum()),pv_qc_policy='OK or DEGRADED_QI, 2 intervals, valid QI; no imputation; net QC OK',features=FEATURES,oracle_extra_feature='pv_gw (observed PV MW/1000); unavailable at forecast origin; retrospective only',gross_target='load_mw + rooftop_pv_mw; retrospective reconstructed labels, not operationally verified',alpha=args.alpha,gam_lam=args.gam_lam,gam_spec=GAM_SPEC,release_delay_hours_assumed=args.release_delay_hours,origin_local_hour=12,model_versions=VERSIONS,source_v3_git_tree='965f7a8fd9751dc063d4f4705f782009347d5d7f',library_git_commit='6c83fb38f4d70919faa2bcd0d1a4461076aa7036',m3_status='pending weather data; PV oracle is not M3',package_versions={k:importlib.metadata.version(k) for k in ['numpy','pandas','scikit-learn','matplotlib']},code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))},input_table_sha256=hashlib.sha256(pd.util.hash_pandas_object(data,index=True).to_numpy().tobytes()).hexdigest())
    (out/'experiment.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    if not args.no_plots: plots(out,records,profile)
    print(f'Output: {out}');return out


def plots(out,records,profile):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5))
    for k,label in [('net_mw','Net load'),('gross_mw','Reconstructed gross load'),('pv_mw','Observed rooftop PV')]: ax.plot(profile.local_hour,profile[k],marker='o',label=label)
    ax.set(xlabel='Local hour',ylabel='MW',title='Common valid hours | Actual average profile');ax.legend();fig.tight_layout();fig.savefig(out/'hourly_actual_profile.png',dpi=140);plt.close(fig)
    for f in VERSIONS:
        for l in FEATURES:
            a,g,b=[records[(f,l,k)] for k in MODES]
            fig,axes=plt.subplots(2,1,figsize=(14,7),sharex=True)
            axes[0].plot(a.timestamp,a.actual.where(a.is_valid),label='Actual net',lw=.9)
            axes[0].plot(a.timestamp,a.prediction.where(a.is_valid),label='Calendar net',lw=.8)
            axes[0].plot(b.timestamp,b.prediction.where(b.is_valid),label='Observed-PV ORACLE (not deployable)',lw=.8)
            axes[1].plot(g.timestamp,g.actual.where(g.is_valid),label='Actual gross',lw=.9);axes[1].plot(g.timestamp,g.prediction.where(g.is_valid),label='Calendar gross',lw=.8)
            for ax in axes:ax.set_ylabel('MW');ax.legend()
            axes[1].set_xlabel('UTC');fig.suptitle(f'{f.upper()} {l} | Matched pilot');fig.tight_layout();fig.savefig(out/f'{f}_{l}_solar_comparison.png',dpi=140);plt.close(fig)


if __name__=='__main__': run_solar(arguments())
