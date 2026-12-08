"""v2 documented mock loader, not real AEMO observations."""
import numpy as np
import pandas as pd
from data_loader import REGIONS

def fake_loader(region,start,end,**kwargs):
    t=pd.date_range(start,end,freq='h');local=t.tz_convert(REGIONS[region]);dow=local.dayofweek+1
    holiday=np.isin(local.day,[1,15]);weekend=dow>=6
    covid=(local.tz_localize(None).normalize()>=pd.Timestamp('2020-01-30'))&(local.tz_localize(None).normalize()<pd.Timestamp('2023-05-06'))
    y=5000+450*np.sin(local.hour*2*np.pi/24)+250*np.cos(local.month*2*np.pi/12)+np.arange(len(t))*.025-400*holiday
    result=pd.DataFrame(dict(region_id=region,timestamp_utc=t,local_date=local.strftime('%Y-%m-%d'),local_hour=local.hour,day_of_week=dow,is_weekend=weekend.astype(int),load_mw=np.asarray(y,dtype=float),day_type=np.where(holiday,'PUBLIC_HOLIDAY',np.where(weekend,'WEEKEND','WEEKDAY')),is_public_holiday=holiday.astype(int),is_covid_period=covid.astype(int),is_missing=0,quality_flag='OK',version='v2.1.0+mock'))
    if len(result)>100:
        result.loc[len(result)-3,['load_mw','is_missing','quality_flag']]=[np.nan,1,'MISSING'];result.loc[len(result)-2,'quality_flag']='PARTIAL_HOUR';result.loc[len(result)-1,'load_mw']=-20
    return result


def fake_solar_loader(region,start,end,**kwargs):
    d=fake_loader(region,start,end,**kwargs)
    local=d.timestamp_utc.dt.tz_convert(REGIONS[region]); hour=local.dt.hour
    pv=1600*np.maximum(0,np.sin(np.pi*(hour-6)/12))*(1+.2*np.cos(2*np.pi*(local.dt.month-1)/12))
    pv=pv.astype(float); pv.loc[hour.ge(18)|hour.lt(6)]=0.
    d['rooftop_pv_mw']=pv; d['gross_load_mw']=d.load_mw+pv
    d['pv_quality_flag']='OK'; d['pv_interval_count']=2; d['pv_mean_qi']=1.
    if len(d)>100:
        d.loc[d.index[-7],['rooftop_pv_mw','gross_load_mw','pv_mean_qi','pv_interval_count','pv_quality_flag']]=[np.nan,np.nan,np.nan,0,'MISSING']
        d.loc[d.index[-6],['pv_quality_flag','pv_interval_count']]=['PARTIAL',1]
        d.loc[d.index[-5],['pv_quality_flag','pv_mean_qi']]=['DEGRADED_QI',.85]
    early=d.timestamp_utc.lt(pd.Timestamp('2016-07-31T14:00:00Z'))
    d.loc[early,['rooftop_pv_mw','gross_load_mw','pv_mean_qi','pv_interval_count','pv_quality_flag']]=[np.nan,np.nan,np.nan,0,'NO_RECORD']
    return d
