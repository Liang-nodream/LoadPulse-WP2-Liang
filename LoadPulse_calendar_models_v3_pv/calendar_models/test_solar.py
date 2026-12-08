"""Offline regression tests for v3-PV; never evidence about actual AEMO data."""
import tempfile
import unittest
import numpy as np
import pandas as pd
from data_loader import load_region, REGIONS, local_boundary
from main import arguments
from models import FEATURES, build_features, fit_model, predict_model
from gam_model import CalendarGAM
from mock_data import fake_solar_loader
from solar_experiment import run_solar

class TestSolar(unittest.TestCase):
    def test_qc(self):
        d,_=load_region('QLD1','2024-01-01','2025-02-01',fake_solar_loader,solar=True)
        self.assertFalse(d.loc[d.pv_quality_flag.isin(['MISSING','PARTIAL']),'pv_ok'].any())
        self.assertTrue(d.loc[d.pv_quality_flag.eq('DEGRADED_QI'),'pv_ok'].all())
        self.assertTrue(d.loc[d.rooftop_pv_mw.eq(0),'pv_ok'].any())
        self.assertTrue(d.loc[d.pv_quality_flag.eq('MISSING'),'rooftop_pv_mw'].isna().all())
        early,_=load_region('QLD1','2016-07-30','2016-08-03',fake_solar_loader,solar=True)
        self.assertFalse(early.loc[early.pv_quality_flag.eq('NO_RECORD'),'pv_ok'].any())
        def bad(*a,**kw):
            x=fake_solar_loader(*a,**kw);x.loc[0,'gross_load_mw']+=100;return x
        with self.assertRaisesRegex(ValueError,'Gross identity'):load_region('QLD1','2024-01-01','2025-02-01',bad,solar=True)
    def test_pipeline_and_future_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=arguments(['--output-dir',tmp,'--no-plots'])
            a=run_solar(args,loader=fake_solar_loader)
            m=pd.read_csv(a/'model_metrics_comparison.csv');p=pd.read_csv(a/'oos_predictions_pilot.csv');s=pd.read_csv(a/'pv_oracle_summary.csv');g=pd.read_csv(a/'net_vs_gross_summary.csv')
            self.assertEqual(len(m),24);self.assertEqual(len(p),24*744);self.assertEqual(len(s),8);self.assertEqual(len(g),8)
            self.assertEqual(set(m.n_valid),{740});self.assertEqual(set(m.train_rows),{8772})
            self.assertEqual(set(s.n_paired),{740});self.assertTrue(p.loc[~p.is_valid,'loss'].isna().all())
            self.assertTrue(p.loc[p['mode'].eq('net_observed_pv_oracle'),'information_mode'].eq('observed_pv_oracle').all())
            self.assertTrue(p.loc[p['mode'].eq('net_observed_pv_oracle'),'target_metric'].eq('load_mw').all())
            self.assertTrue(p.loc[p['mode'].eq('gross_calendar'),'target_metric'].eq('gross_load_mw').all())
            self.assertEqual(set(g.interpretation),{'different_targets_not_information_gain'})
            c=pd.read_csv(a/'model_coefficients.csv');self.assertTrue(c.loc[c.feature.str.endswith('pv_gw'),'mode'].eq('net_observed_pv_oracle').all())
            def changed(*aa,**kw):
                d=fake_solar_loader(*aa,**kw);cut=local_boundary('2025-01-01',REGIONS['QLD1'])-pd.Timedelta(hours=12)
                future=d.timestamp_utc.ge(cut)
                d.loc[future,'rooftop_pv_mw']+=500;d['gross_load_mw']=d.load_mw+d.rooftop_pv_mw
                return d
            b=run_solar(args,loader=changed);q=pd.read_csv(b/'oos_predictions_pilot.csv');mask=p['mode'].ne('net_observed_pv_oracle')
            np.testing.assert_allclose(p.loc[mask,'prediction'],q.loc[mask,'prediction'],rtol=1e-12,equal_nan=True)
            om=p['mode'].eq('net_observed_pv_oracle') & p.is_valid
            self.assertTrue((p.loc[om,'prediction']-q.loc[om,'prediction']).abs().max()>1e-6)
    def test_feature_whitelist(self):
        d,_=load_region('QLD1','2024-01-01','2025-02-01',fake_solar_loader,solar=True)
        x=build_features(d,REGIONS['QLD1'],local_boundary('2024-01-01',REGIONS['QLD1']));x['pv_gw']=d.rooftop_pv_mw/1000
        tr=x.iloc[:5000];y=d.actual.iloc[:5000];te=x.iloc[5000:5050].copy();changed=te.copy();changed['pv_gw']+=100
        for level in FEATURES:
            r=fit_model(level,tr,y,1.);g=CalendarGAM(level).fit(tr,y)
            np.testing.assert_allclose(predict_model(level,r,te),predict_model(level,r,changed));np.testing.assert_allclose(g.predict(te),g.predict(changed))
            self.assertNotIn('pv_gw',g.feature_names_)

if __name__=='__main__': unittest.main()
