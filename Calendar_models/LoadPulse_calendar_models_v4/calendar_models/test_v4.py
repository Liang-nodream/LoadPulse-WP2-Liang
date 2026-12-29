"""v4 regression, identification, information isolation and integration tests."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from gam_model import CalendarGAM
from gam_interactions import ARCHITECTURES, InteractionGAM
from architecture_experiment import arguments, make_windows, run, NET, GROSS, ORACLE, DECOMP
from mock_data import fake_solar_loader

class V4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limit=threadpool_limits(limits=1)
        cls.limit.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.limit.__exit__(None,None,None)

    def grid(self):
        h,m,w=np.meshgrid(np.arange(24),np.arange(1,13),np.arange(1,8),indexing='ij')
        x=pd.DataFrame(dict(hour=h.ravel(),month=m.ravel(),weekday=w.ravel()))
        x['trend_years']=np.linspace(0,1,len(x))
        x['holiday_weekday']=0.
        x['holiday_weekend']=0.
        x['pv_gw']=1.
        y=pd.Series(6000+500*np.sin(x.hour*np.pi/12)*np.cos((x.month-1)*np.pi/6)
                    +400*np.cos(x.hour*np.pi/12)*(x.weekday.ge(6)-2/7),index=x.index)
        return x,y

    def test_original_gam_reproduction(self):
        x,y=self.grid()
        for level in ('M0','M1','M2','M0-H'):
            for oracle in (False,True):
                a=CalendarGAM(level,observed_pv=oracle).fit(x,y)
                b=InteractionGAM(level,ARCHITECTURES[1],observed_pv=oracle).fit(x,y)
                np.testing.assert_allclose(a.predict(x),b.predict(x),atol=1e-8,rtol=0)
                np.testing.assert_allclose(a.coef_,b.coef_,atol=1e-8,rtol=0)

    def test_pure_interaction_and_synthetic_signal(self):
        x,y=self.grid()
        a=InteractionGAM('M0',ARCHITECTURES[1]).fit(x,y)
        b=InteractionGAM('M0',ARCHITECTURES[4]).fit(x,y)
        self.assertLess(np.abs(b.predict(x)-y).mean(),np.abs(a.predict(x)-y).mean()*.4)
        for k in b.terms:
            surface=b.interaction_surface(k)
            np.testing.assert_allclose(surface.mean(axis=0),0,atol=1e-9)
            np.testing.assert_allclose(surface.mean(axis=1),0,atol=1e-9)
        np.testing.assert_allclose(b._centered_basis('hour',[0]),b._centered_basis('hour',[24]),atol=1e-10)
        np.testing.assert_allclose(b._centered_basis('month',[1]),b._centered_basis('month',[13]),atol=1e-10)
        changed=x.copy()
        for name in ['trend_years','holiday_weekday','holiday_weekend','pv_gw']:
            changed[name]=123456.
        changed['actual']=999999.
        changed['temperature']=999999.
        changed['load_lag_24']=999999.
        np.testing.assert_allclose(b.predict(x),b.predict(changed),atol=1e-10)
        self.assertNotIn('pv_gw',b.feature_names_)

    def test_development_lock(self):
        for argv in [
            ['--dev-end','2026-02-01'],
            ['--validation-starts','2026-01-01'],
            ['--validation-starts','2025-01-01','2025-01-01'],
            ['--validation-starts','2025-01-01T01:00:00'],
            ['--review','E1','E1'],
            ['--review','E3','--dev-end','2025-12-01'],
        ]:
            with self.assertRaises(ValueError):
                make_windows(arguments(argv))

    def test_pv_decomposition_and_future_isolation(self):
        # Explicit E3 historical review to exercise real pilot window & ensure
        # no pooling of already observed historical pilots.
        calls=[]
        def sample(**kw):
            calls.append(kw['end'])
            return fake_solar_loader(**kw)
        def changed_future(**kw):
            d=fake_solar_loader(**kw)
            future=d.timestamp_utc>=pd.Timestamp('2025-12-31T14:00Z')
            ok=future&d.load_mw.notna()
            pv=ok&d.rooftop_pv_mw.notna()
            d.loc[ok,'load_mw']+=300
            d.loc[pv,'rooftop_pv_mw']+=150
            d['gross_load_mw']=d.load_mw+d.rooftop_pv_mw
            return d
        with tempfile.TemporaryDirectory() as tmp:
            args=arguments(['--mock','--solar','--review','E3','--output-dir',tmp])
            a=run(args,loader=sample)
            b=run(args,loader=changed_future)
            self.assertEqual(len(calls),1)
            self.assertFalse((a/'development_summary.csv').exists())
            m=pd.read_csv(a/'fold_metrics.csv')
            self.assertEqual(len(m),5*4*4)
            self.assertEqual(set(m.n_valid),{740})
            self.assertEqual(set(m.train_rows),{8748}) # 365 days minus final 12 unavailable hours
            p=pd.read_csv(a/'predictions.csv')
            q=pd.read_csv(b/'predictions.csv')
            self.assertEqual(len(p),5*4*4*744)
            self.assertFalse(p.duplicated(['fold','candidate','level','mode','timestamp']).any())
            self.assertTrue(p.loc[~p.is_valid,'loss'].isna().all())
            self.assertTrue((p.loc[p.is_valid,'loss']>=0).all())
            self.assertTrue(p.groupby(['candidate','level','mode']).is_valid.sum().eq(740).all())
            for mode in (NET,GROSS):
                mask=p['mode'].eq(mode)
                np.testing.assert_allclose(p.loc[mask,'prediction'],q.loc[mask,'prediction'],atol=1e-8,rtol=0,equal_nan=True)
            mask=p['mode'].eq(DECOMP)&p.is_valid
            self.assertTrue(np.allclose(p.loc[mask,'prediction']-q.loc[mask,'prediction'],150.,atol=1e-8))
            for _,g in p.groupby(['candidate','level']):
                gross=g[g['mode'].eq(GROSS)].reset_index(drop=True)
                dec=g[g['mode'].eq(DECOMP)].reset_index(drop=True)
                net=g[g['mode'].eq(NET)].reset_index(drop=True)
                np.testing.assert_allclose(dec.prediction,gross.prediction-gross.rooftop_pv_mw,atol=1e-8,equal_nan=True)
                np.testing.assert_allclose(dec.actual,net.actual,equal_nan=True)
            pairs=pd.read_csv(a/'fold_comparisons.csv')
            self.assertTrue(pairs.loc[pairs.reference_mode.ne(pairs.candidate_mode),'target_metric'].eq('load_mw').all())
            self.assertFalse(pairs.loc[pairs.reference_mode.ne(pairs.candidate_mode),'reference_mode'].eq(GROSS).any())
            sample_audit=pd.read_csv(a/'sample_audit.csv')
            self.assertFalse((sample_audit.train_eligible&sample_audit.evaluation_target).any())
            self.assertTrue(sample_audit.loc[sample_audit.train_eligible,'available_before_fit'].all())
            wide=pd.read_csv(a/'wide/E3/net_calendar/gam_D_both/predictions_common_valid.csv')
            self.assertEqual(list(wide.columns),['timestamp','actual','M0','M1','M2'])
            self.assertEqual(len(wide),740)

    def test_development_pooled(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=run(arguments(['--mock','--validation-starts','2025-01-01','2025-04-01','--output-dir',tmp]))
            f=pd.read_csv(out/'fold_metrics.csv')
            a=pd.read_csv(out/'development_summary.csv')
            self.assertEqual(len(f),40)
            self.assertEqual(len(a),20)
            self.assertEqual(set(a.folds),{2})
            self.assertEqual(set(a.n_expected),{1464})
            self.assertTrue(np.allclose(a.mae_mw,a.sum_abs/a.n_valid))
            self.assertTrue(np.allclose(a.rmse_mw,np.sqrt(a.sum_squared/a.n_valid)))
            audit=pd.read_csv(out/'sample_audit.csv')
            self.assertTrue((pd.to_datetime(audit.timestamp,utc=True)<pd.Timestamp('2026-01-01T00:00:00+10:00')).all())

if __name__=='__main__':
    unittest.main()
