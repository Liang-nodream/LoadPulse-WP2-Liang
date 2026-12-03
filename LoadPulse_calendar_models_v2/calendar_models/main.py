"""LoadPulse WP2 | M0-M2 plus M0-H calendar-only fixed-fit engineering pilot."""
import argparse
import json
import math
from pathlib import Path
from uuid import uuid4
import importlib.metadata
import numpy as np
import pandas as pd
from data_loader import REGIONS, load_region, local_boundary
from models import FEATURES, build_features, fit_model, predict_model

PRESETS = {
    'pilot': ('2024-01-01', '2025-01-01', '2025-02-01'),
    'pre': ('2018-01-01', '2019-01-01', '2020-01-01'),
    'post': ('2024-01-01', '2025-01-01', '2026-01-01'),
}
KEY = ['run_id','data_source','region_id','data_version','information_mode','split','timestamp','origin_time','horizon']
VERSION = 'calendar_ridge_pilot_v2'
PAIRS = [('M0','M1'),('M1','M2'),('M0','M2'),('M0','M0-H'),('M0-H','M2'),('M1','M0-H')]


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--region', choices=REGIONS, default='QLD1')
    p.add_argument('--period', choices=PRESETS, default='pilot')
    p.add_argument('--train-start')
    p.add_argument('--test-start')
    p.add_argument('--test-end', help='Exclusive local date')
    p.add_argument('--alpha', type=float, default=1.0)
    p.add_argument('--release-delay-hours', type=float, default=0.0)
    p.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent / 'outputs')
    return p.parse_args(argv)


def schedule(target, tz):
    t = target['timestamp'].dt.tz_convert(tz)
    origin = (t.dt.tz_localize(None).dt.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=12)).dt.tz_localize(tz).dt.tz_convert('UTC')
    return target.assign(origin_time=origin, horizon=(target['timestamp']-origin)/pd.Timedelta(hours=1))


def metrics(frame):
    v = frame.loc[frame['is_valid']]
    if v.empty:
        return dict(n_expected=len(frame), n_valid=0, mae_mw=None, rmse_mw=None, bias_mw=None)
    return dict(n_expected=len(frame), n_valid=len(v), mae_mw=float(v['loss'].mean()),
                rmse_mw=float(np.sqrt(v['squared_loss'].mean())), bias_mw=float(v['residual'].mean()))


def make_pair(a, b):
    ref, candidate = a['model_id'].iloc[0], b['model_id'].iloc[0]
    p = a[KEY+['actual','loss','is_valid']].merge(b[KEY+['actual','loss','is_valid']], on=KEY, how='outer',
                                                suffixes=('_reference','_candidate'), validate='one_to_one', indicator=True)
    if not p['_merge'].eq('both').all():
        raise ValueError('Different target grids')
    if not (p['actual_reference'].eq(p['actual_candidate']) | (p['actual_reference'].isna() & p['actual_candidate'].isna())).all():
        raise ValueError('Different actual values')
    p['reference_model'], p['candidate_model'] = ref, candidate
    p['is_paired'] = p['is_valid_reference'] & p['is_valid_candidate']
    p['delta_loss'] = (p['loss_reference']-p['loss_candidate']).where(p['is_paired'])
    s = dict(reference_model=ref, candidate_model=candidate, n_expected=len(p),
             n_valid_ref=int(p['is_valid_reference'].sum()), n_valid_candidate=int(p['is_valid_candidate'].sum()),
             n_paired=int(p['is_paired'].sum()), mean_delta_loss_mw=p['delta_loss'].mean(),
             paired_mae_reference_mw=p.loc[p['is_paired'],'loss_reference'].mean(),
             paired_mae_candidate_mw=p.loc[p['is_paired'],'loss_candidate'].mean())
    return p.drop(columns='_merge'), s


def plots(results, out):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    for model_id, p in results.items():
        fig, axes = plt.subplots(2,1,figsize=(14,6),sharex=True)
        axes[0].plot(p['timestamp'],p['actual'].where(p['actual_ok']),label='Actual',linewidth=.9)
        axes[0].plot(p['timestamp'],p['prediction'],label=model_id,linewidth=.9)
        axes[0].set_ylabel('Net dispatch load (MW)'); axes[0].legend()
        axes[1].plot(p['timestamp'],p['residual'],linewidth=.8); axes[1].axhline(0,linewidth=.7)
        axes[1].set_ylabel('Actual - prediction (MW)'); axes[1].set_xlabel('UTC')
        fig.suptitle(f'{p.region_id.iloc[0]} | {model_id} | Engineering pilot'); fig.tight_layout()
        fig.savefig(out/f'{model_id}_prediction.png',dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(14,4))
    p = results['M0']; ax.plot(p.timestamp,p.actual.where(p.actual_ok),label='Actual',linewidth=1)
    for k,p in results.items(): ax.plot(p.timestamp,p.prediction,label=k,linewidth=.8,alpha=.85)
    ax.set(xlabel='UTC',ylabel='Net dispatch load (MW)'); ax.legend(); fig.tight_layout()
    fig.savefig(out/'all_models_comparison.png',dpi=140); plt.close(fig)


def run(args, loader=None):
    if not math.isfinite(args.alpha) or args.alpha <= 0 or not math.isfinite(args.release_delay_hours) or args.release_delay_hours < 0:
        raise ValueError('alpha must be positive and release delay nonnegative')
    start, test_start, end = [pd.Timestamp(v).strftime('%Y-%m-%d') for v in (
        args.train_start or PRESETS[args.period][0], args.test_start or PRESETS[args.period][1], args.test_end or PRESETS[args.period][2])]
    if not start < test_start < end: raise ValueError('Require train_start < test_start < test_end')
    tz = REGIONS[args.region]
    data, data_version = load_region(args.region,start,end,loader)
    trend_start = local_boundary(start,tz)
    cutoff = local_boundary(test_start,tz)
    target = schedule(data.loc[(data.timestamp >= cutoff) & ~data.excluded_covid].copy(),tz)
    if target.empty: raise ValueError('No eligible evaluation targets')
    fit_cutoff = target.origin_time.min()
    available = data.timestamp + pd.Timedelta(hours=1+args.release_delay_hours)
    x = build_features(data,tz,trend_start)
    nominal = data.timestamp.lt(cutoff) & ~data.excluded_covid
    train_mask = nominal & data.actual_ok & available.le(fit_cutoff) & x[FEATURES['M2']].notna().all(axis=1)
    if train_mask.sum() < 24: raise ValueError('Fewer than 24 eligible training hours')
    if x.loc[train_mask,'month'].nunique() < 12: print('[WARNING] Training does not cover all 12 calendar months.')
    if x.loc[train_mask,['holiday_weekday','holiday_weekend']].sum().min() == 0: print('[WARNING] At least one holiday stratum has no training examples.')
    # Dataset's retrospective statutory calendar is assumed available; not a verified vintage archive.
    run_id = uuid4().hex[:12]
    source = 'aemo' if loader is None else 'mock'
    out = args.output_dir / args.region / f'{args.period}_{start}_{test_start}_{end}_{run_id}'
    out.mkdir(parents=True,exist_ok=False)
    data.loc[data.excluded_covid,['timestamp','source_quality_flag']].assign(exclusion_reason='pheic_period').to_csv(out/'data_exclusion_audit.csv',index=False)
    records, summaries, coefficients = {}, [], []
    for model_id in FEATURES:
        model = fit_model(model_id,x.loc[train_mask],data.loc[train_mask,'actual'],args.alpha)
        names = model.named_steps['features'].get_feature_names_out()
        ridge = model.named_steps['ridge']
        coefficients.append(dict(model_id=model_id, feature='intercept', coefficient=float(ridge.intercept_)))
        coefficients.extend(dict(model_id=model_id, feature=str(name), coefficient=float(value))
                            for name,value in zip(names, ridge.coef_))
        p = target.copy()
        p['prediction'] = predict_model(model_id,model,x.loc[p.index])
        good_pred = np.isfinite(p.prediction)
        p['is_valid'] = p.actual_ok & good_pred
        p['quality_flag'] = np.select([p.source_quality_flag.eq('ABSENT_ROW').to_numpy(dtype=bool),
                                      p.source_quality_flag.eq('PARTIAL_HOUR').to_numpy(dtype=bool),
                                      (~np.isfinite(p.actual)).to_numpy(dtype=bool),
                                      (~p.actual_ok).to_numpy(dtype=bool),
                                      (~good_pred).to_numpy(dtype=bool)],
                                     ['missing_actual','invalid_observation','missing_actual','invalid_observation','unavailable_feature'], default='ok' if source=='aemo' else 'mock')
        p['residual'] = (p.actual-p.prediction).where(p.is_valid)
        p['loss'] = p.residual.abs(); p['squared_loss'] = p.residual**2
        p = p.assign(run_id=run_id,region_id=args.region,data_version=data_version, data_source=source,
                     information_mode='retrospective',split='pilot',model_id=model_id,model_version=VERSION,
                     fit_id=f'{run_id}_{model_id}')
        p['local_timestamp'] = p.timestamp.dt.tz_convert(tz).astype(str)
        records[model_id] = p
        cols = ['timestamp','origin_time','horizon','split','model_id','model_version','actual','prediction','residual','loss','quality_flag','is_valid','run_id','region_id','data_version','information_mode','data_source','fit_id','squared_loss','local_timestamp','source_quality_flag','day_type']
        p[cols].to_csv(out/f'predictions_{model_id}.csv',index=False,date_format='%Y-%m-%dT%H:%M:%SZ')
        s = dict(model_id=model_id,train_rows=int(train_mask.sum()),**metrics(p)); summaries.append(s)
        print(f'[{args.region} | {model_id}] MAE={s["mae_mw"]} RMSE={s["rmse_mw"]} Bias={s["bias_mw"]} valid={s["n_valid"]}/{s["n_expected"]}')
    pd.DataFrame(coefficients).to_csv(out/'model_coefficients.csv',index=False)
    summary=pd.DataFrame(summaries)
    summary.to_csv(out/'model_metrics_comparison.csv',index=False)
    pd.concat([p[cols] for p in records.values()],ignore_index=True).to_csv(out/'oos_predictions_pilot.csv',index=False,date_format='%Y-%m-%dT%H:%M:%SZ')
    pair_frames,pair_stats=[],[]
    for a,b in PAIRS:
        p,s = make_pair(records[a],records[b]); pair_frames.append(p); pair_stats.append(s)
    pd.concat(pair_frames,ignore_index=True).to_csv(out/'paired_losses.csv',index=False,date_format='%Y-%m-%dT%H:%M:%SZ')
    pd.DataFrame(pair_stats).to_csv(out/'paired_loss_summary.csv',index=False)
    metadata=dict(run_id=run_id, data_version=data_version, data_source=source, region=args.region, timezone=tz,
                  start_local=start,test_start_local=test_start,test_end_local_exclusive=end, period=args.period,
                  model_version=VERSION, features=FEATURES, comparisons=PAIRS, alpha=args.alpha, origin_local_hour=12,
                  interval_hours=1, release_delay_hours_assumed=args.release_delay_hours,
                  fit_cutoff_utc=fit_cutoff.isoformat(), last_train_target_utc=data.loc[train_mask,'timestamp'].max().isoformat(),
                  nominal_eligible_train_rows=int(nominal.sum()), training_rows=int(train_mask.sum()),
                  excluded_covid_rows=int(data.excluded_covid.sum()), n_grid_rows=len(data),
                  n_expected_targets=len(target), covid_policy='local dates [2020-01-30,2023-05-06)',
                  training_fixed=True, calibration=False, significance_testing=False,
                  holiday_policy='PUBLIC_HOLIDAY split by weekday/weekend; no national/state or observed-name layers',
                  holiday_availability='retrospective statutory calendar; historical publication not verified',
                  package_versions={k:importlib.metadata.version(k) for k in ['numpy','pandas','scikit-learn','matplotlib']})
    (out/'experiment.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    plots(records,out)
    print(f'Output: {out}')
    return out


if __name__=='__main__':
    run(arguments())
