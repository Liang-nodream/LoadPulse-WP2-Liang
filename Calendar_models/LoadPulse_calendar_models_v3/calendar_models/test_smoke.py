"""Offline tests: no AEMO download; all numbers are synthetic."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from data_loader import REGIONS,grid,load_region,local_boundary
from main import arguments,run
from models import FEATURES,build_features,fit_model,predict_model
from gam_model import CalendarGAM
from mock_data import fake_loader

class TestPilot(unittest.TestCase):
    def test_pilot(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=run(arguments(['--output-dir',tmp,'--no-plots']),loader=fake_loader)
            m=pd.read_csv(out/'model_metrics_comparison.csv');p=pd.read_csv(out/'oos_predictions_pilot.csv');d=pd.read_csv(out/'paired_loss_summary.csv')
            self.assertEqual(m.n_expected.tolist(),[744]*8)
            self.assertEqual(m.n_valid.tolist(),[742]*8)
            self.assertEqual(len(p),744*8);self.assertEqual(d.n_paired.tolist(),[742]*16)
            self.assertTrue(p.loc[p.actual.eq(-20),'is_valid'].all())
            self.assertTrue(p.loc[~p.is_valid,'loss'].isna().all())
            self.assertEqual(set(p.horizon),set(range(12,36)))
            self.assertEqual(set(p.data_source),{'mock'});self.assertEqual(m.train_rows.tolist(),[8772]*8)
            self.assertEqual(len(pd.read_csv(out/'ridge_vs_gam_summary.csv')),4)
            a,b=[pd.read_csv(out/f/'predictions.csv') for f in ('ridge','gam')]
            self.assertTrue(a.timestamp.is_unique);self.assertTrue(a.timestamp.is_monotonic_increasing)
            pd.testing.assert_series_equal(a.timestamp,b.timestamp);pd.testing.assert_series_equal(a.actual,b.actual)
            self.assertEqual(int(a.common_valid_M0_M2.sum()),742)
            self.assertEqual(len(pd.read_csv(out/'training_exclusion_audit.csv')),12)
            self.assertEqual(len(pd.read_csv(out/'gam'/'predictions_common_valid.csv')),742)
            self.assertNotIn('M3',a.columns)
            # Direct v2 Ridge recomputation using unchanged functions and shared training mask.
            data,_=load_region('QLD1','2024-01-01','2025-02-01',fake_loader);tz=REGIONS['QLD1'];cut=local_boundary('2025-01-01',tz)
            x=build_features(data,tz,local_boundary('2024-01-01',tz));mask=(data.timestamp<cut)&data.actual_ok&(data.timestamp+pd.Timedelta(hours=1)<=cut-pd.Timedelta(hours=12))&x[FEATURES['M2']].notna().all(axis=1)
            for level in FEATURES:
                mdl=fit_model(level,x.loc[mask],data.loc[mask,'actual'],1.)
                np.testing.assert_allclose(a[level],predict_model(level,mdl,x.loc[data.timestamp>=cut]),rtol=1e-12)
    def test_permissions_and_cyclic_boundary(self):
        data,_=load_region('QLD1','2024-01-01','2025-02-01',fake_loader);tz=REGIONS['QLD1'];x=build_features(data,tz,local_boundary('2024-01-01',tz));train=x.iloc[:5000];y=data.actual.iloc[:5000];test=x.iloc[-50:].copy()
        for level,cols in FEATURES.items():
            g=CalendarGAM(level).fit(train,y);r=fit_model(level,train,y,1.)
            changed=test.copy()
            for c in set(x.columns)-set(cols):changed[c]=np.nan
            changed['actual']=999999;changed['temperature']=777;changed['lag_24']=111
            np.testing.assert_allclose(g.predict(test),g.predict(changed));np.testing.assert_allclose(predict_model(level,r,test),predict_model(level,r,changed))
            np.testing.assert_allclose(g.effect('hour',[0]),g.effect('hour',[24]),atol=1e-9)
            np.testing.assert_allclose(g.effect('month',[1]),g.effect('month',[13]),atol=1e-9)
    def test_future_labels_do_not_affect_predictions(self):
        def changed_loader(*args,**kwargs):
            d=fake_loader(*args,**kwargs); cut=local_boundary('2025-01-01',REGIONS['QLD1'])-pd.Timedelta(hours=12)
            d.loc[d.timestamp_utc>=cut,'load_mw']+=100000
            return d
        with tempfile.TemporaryDirectory() as tmp:
            args=arguments(['--output-dir',tmp,'--no-plots']);a=run(args,loader=fake_loader);b=run(args,loader=changed_loader)
            x=pd.read_csv(a/'oos_predictions_pilot.csv');y=pd.read_csv(b/'oos_predictions_pilot.csv')
            np.testing.assert_allclose(x.prediction,y.prediction,rtol=1e-12,equal_nan=True)
    def test_missing_calendar(self):
        def absent(*args,**kwargs):
            d=fake_loader(*args,**kwargs);return d.drop(index=d.index[-5])
        with tempfile.TemporaryDirectory() as tmp:
            out=run(arguments(['--output-dir',tmp,'--no-plots']),loader=absent)
            p=pd.read_csv(out/'oos_predictions_pilot.csv');a=p.loc[p.source_quality_flag.eq('ABSENT_ROW')]
            self.assertEqual(len(a),8);self.assertTrue((~a.is_valid).all());self.assertTrue(a.loc[a.level.isin(['M2','M0-H']),'prediction'].isna().all());self.assertTrue(a.loc[a.level.isin(['M0','M1']),'prediction'].notna().all())
    def test_sa_dst_covid(self):
        t=grid('2025-01-01','2025-02-01',REGIONS['SA1']);self.assertEqual(len(t),744);self.assertEqual(t[0].tz_convert(REGIONS['SA1']).minute,30)
        self.assertEqual(len(grid('2025-04-06','2025-04-07',REGIONS['NSW1'])),25)
        d,_=load_region('QLD1','2023-05-05','2023-05-07',fake_loader);self.assertEqual(int(d.excluded_covid.sum()),24)
if __name__=='__main__':unittest.main()
