"""GBDT information restrictions, deterministic fit and v4 parity tests."""
import json
import tempfile
import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from models import FEATURES
from gbdt_model import CalendarGBDT, GBDT_CONFIG
from family_experiment import arguments,run,GBDT,PRIMARY_GAM,NET,GROSS,ORACLE,DECOMP,make_windows
from architecture_experiment import arguments as v4_args,run as v4_run
from mock_data import fake_solar_loader

class V5Tests(unittest.TestCase):
    def test_information_isolation_and_repeatability(self):
        rng=np.random.default_rng(42)
        n=1200
        x=pd.DataFrame(dict(hour=rng.integers(0,24,n),month=rng.integers(1,13,n),weekday=rng.integers(1,8,n),
            trend_years=rng.uniform(0,1,n),holiday_weekday=rng.integers(0,2,n),holiday_weekend=rng.integers(0,2,n),pv_gw=rng.uniform(0,2,n)))
        y=pd.Series(1000+300*np.sin(x.hour*np.pi/12)+20*x.month+x.trend_years*100)
        with threadpool_limits(limits=1):
            for level in FEATURES:
                for oracle in (False,True):
                    model=CalendarGBDT(level,observed_pv=oracle).fit(x,y)
                    altered=x.copy()
                    allowed=FEATURES[level]+(['pv_gw'] if oracle else [])
                    for col in set(x.columns)-set(allowed):
                        altered[col]=1e9
                    for col in ['actual','temperature','load_lag_24','quality_flag','is_covid_period']:
                        altered[col]=1e9
                    self.assertEqual(model.input_columns,allowed)
                    np.testing.assert_array_equal(model.predict(x),model.predict(altered))
                    self.assertEqual(model.estimator_.n_iter_,GBDT_CONFIG['max_iter'])
                    if level=='M2' and not oracle:
                        repeat=CalendarGBDT(level).fit(x,y)
                        np.testing.assert_array_equal(model.predict(x),repeat.predict(x))
        with self.assertRaises(ValueError):
            CalendarGBDT('M3')

    def test_development_lock(self):
        with self.assertRaises(ValueError):
            make_windows(arguments(['--validation-starts','2026-01-01']))

    def test_review_pv_v4_parity_and_no_future_labels(self):
        def changed_future(**kw):
            d=fake_solar_loader(**kw)
            future=d.timestamp_utc>=pd.Timestamp('2025-12-31T14:00Z')
            d.loc[future&d.load_mw.notna(),'load_mw']+=300
            d.loc[future&d.rooftop_pv_mw.notna(),'rooftop_pv_mw']+=150
            d['gross_load_mw']=d.load_mw+d.rooftop_pv_mw
            return d
        with tempfile.TemporaryDirectory() as tmp:
            argv=['--mock','--solar','--review','E3','--output-dir',tmp]
            a=run(arguments(argv),loader=fake_solar_loader)
            b=run(arguments(argv),loader=changed_future)
            v4=v4_run(v4_args(argv),loader=fake_solar_loader)
            p=pd.read_csv(a/'predictions.csv');q=pd.read_csv(b/'predictions.csv');old=pd.read_csv(v4/'predictions.csv')
            keys=['fold','candidate','level','mode','timestamp']
            self.assertEqual(len(p),6*4*4*744)
            self.assertFalse(p.duplicated(keys).any())
            self.assertTrue(p.groupby(['candidate','level','mode']).is_valid.sum().eq(740).all())
            self.assertTrue(p.loc[~p.is_valid,'loss'].isna().all())
            # Exact v4 results for all legacy families (sorted; numerical tolerance).
            j=old.merge(p,on=keys,suffixes=('_v4','_v5'),validate='one_to_one')
            self.assertEqual(len(j),len(old)); self.assertTrue(j.is_valid_v4.equals(j.is_valid_v5))
            np.testing.assert_allclose(j.prediction_v4,j.prediction_v5,atol=1e-8,rtol=0,equal_nan=True)
            for mode in (NET,GROSS):
                mask=p['mode'].eq(mode)&p.candidate.eq(GBDT)
                np.testing.assert_allclose(p.loc[mask,'prediction'],q.loc[mask,'prediction'],rtol=0,atol=1e-8,equal_nan=True)
            for _,g in p[p.candidate.eq(GBDT)].groupby('level'):
                gross=g[g['mode'].eq(GROSS)].reset_index(drop=True)
                dec=g[g['mode'].eq(DECOMP)].reset_index(drop=True)
                np.testing.assert_allclose(dec.prediction,gross.prediction-gross.rooftop_pv_mw,atol=1e-8,equal_nan=True)
            mask=p.candidate.eq(GBDT)&p['mode'].eq(DECOMP)&p.is_valid
            np.testing.assert_allclose(p.loc[mask,'prediction']-q.loc[mask,'prediction'],150.,atol=1e-8)
            audit=pd.read_csv(a/'sample_audit.csv')
            self.assertTrue(audit.loc[audit.train_eligible,'available_before_fit'].all())
            self.assertFalse((audit.train_eligible&audit.evaluation_target).any())
            self.assertFalse((a/'development_summary.csv').exists())
            self.assertEqual(len(pd.read_csv(a/'gbdt_fit_audit.csv')),12)
            self.assertEqual(len(pd.read_csv(a/'fold_robustness.csv')),16)
            self.assertEqual(len(pd.read_csv(a/'fold_metrics.csv')),96)
            wide=pd.read_csv(a/'wide/E3/net_calendar/gbdt_fixed/predictions_common_valid.csv')
            self.assertEqual(list(wide),['timestamp','actual','M0','M1','M2'])
            self.assertEqual(len(wide),740)
            self.assertTrue(wide.timestamp.is_unique)
            meta=json.loads((a/'experiment.json').read_text())
            self.assertEqual(meta['gbdt_tuning_budget'],0)
            self.assertIn('SUCCESS',(a/'run_log.txt').read_text())

    def test_development_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=run(arguments(['--mock','--validation-starts','2025-01-01','2025-04-01','--output-dir',tmp]))
            f=pd.read_csv(a/'fold_metrics.csv');s=pd.read_csv(a/'development_summary.csv')
            self.assertEqual(len(f),48);self.assertEqual(len(s),24)
            self.assertTrue(s.folds.eq(2).all());self.assertTrue(s.n_expected.eq(1464).all())
            self.assertTrue(np.allclose(s.mae_mw,s.sum_abs/s.n_valid))
            r=pd.read_csv(a/'development_robustness.csv')
            self.assertEqual(len(r),4)
            pairs=pd.read_csv(a/'development_comparisons.csv')
            self.assertEqual(len(pairs[pairs.comparison_type.eq('gbdt_vs_gam_D')]),4)
            self.assertTrue(np.allclose(pairs.delta_mae_mw,pairs.reference_mae_mw-pairs.candidate_mae_mw))

if __name__=='__main__':
    unittest.main()
