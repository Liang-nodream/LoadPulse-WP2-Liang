"""Offline end-to-end smoke test using the documented v2.1.0 schema, NOT AEMO data."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from data_loader import REGIONS, grid, load_region
from main import arguments, run
from models import FEATURES


def fake_loader(region, start, end, **kwargs):
    t = pd.date_range(start,end,freq='h')
    local=t.tz_convert(REGIONS[region]); dow=local.dayofweek+1
    holiday=np.isin(local.day, [1,15]); weekend=dow>=6
    covid=(local.tz_localize(None).normalize()>=pd.Timestamp('2020-01-30')) & (local.tz_localize(None).normalize()<pd.Timestamp('2023-05-06'))
    y=5000+450*np.sin(local.hour*2*np.pi/24)+250*np.cos(local.month*2*np.pi/12)+np.arange(len(t))*.025-400*holiday
    result=pd.DataFrame(dict(region_id=region,timestamp_utc=t,local_date=local.strftime('%Y-%m-%d'),local_hour=local.hour,day_of_week=dow,is_weekend=weekend.astype(int),load_mw=np.asarray(y,dtype=float),day_type=np.where(holiday,'PUBLIC_HOLIDAY',np.where(weekend,'WEEKEND','WEEKDAY')),is_public_holiday=holiday.astype(int),is_covid_period=covid.astype(int),is_missing=0,quality_flag='OK',version='v2.1.0+mock'))
    if len(result)>100:
        result.loc[len(result)-3,['load_mw','is_missing','quality_flag']]=[np.nan,1,'MISSING']
        result.loc[len(result)-2,'quality_flag']='PARTIAL_HOUR'
        result.loc[len(result)-1,'load_mw']=-20
    return result


class TestPilot(unittest.TestCase):
    def test_pilot(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=run(arguments(['--output-dir',tmp]),loader=fake_loader)
            m=pd.read_csv(out/'model_metrics_comparison.csv'); p=pd.read_csv(out/'oos_predictions_pilot.csv'); d=pd.read_csv(out/'paired_loss_summary.csv')
            self.assertEqual(m.n_expected.tolist(),[744]*4)
            self.assertEqual(m.n_valid.tolist(),[742]*4)
            self.assertEqual(len(p),744*4)
            self.assertEqual(d.n_paired.tolist(),[742]*6)
            self.assertTrue(p.loc[p.actual.eq(-20),'is_valid'].all())
            self.assertTrue(p.loc[~p.is_valid,'loss'].isna().all())
            self.assertEqual(set(p.horizon),set(range(12,36)))
            self.assertEqual(set(p.data_source),{'mock'})
            self.assertEqual(m.train_rows.tolist(),[8772]*4)
            self.assertEqual(set(m.model_id), {'M0','M1','M2','M0-H'})
            self.assertEqual(set(FEATURES['M0-H']), {'hour','weekday','month','holiday_weekday','holiday_weekend'})
            c=pd.read_csv(out/'model_coefficients.csv')
            self.assertFalse(c.loc[c.model_id.eq('M0-H'),'feature'].str.contains('trend').any())
            self.assertTrue(c.loc[c.model_id.eq('M2'),'feature'].str.contains('trend').any())
            self.assertTrue((out/'M0-H_prediction.png').exists())
            self.assertIn('day_type',p.columns)
    def test_sa_and_dst(self):
        t=grid('2025-01-01','2025-02-01',REGIONS['SA1'])
        self.assertEqual(len(t),744); self.assertEqual(t[0].tz_convert(REGIONS['SA1']).minute,30)
        self.assertEqual(len(grid('2025-04-06','2025-04-07',REGIONS['NSW1'])),25)
    def test_covid(self):
        d,_=load_region('QLD1','2023-05-05','2023-05-07',fake_loader)
        self.assertEqual(int(d.excluded_covid.sum()),24)

if __name__=='__main__': unittest.main()
