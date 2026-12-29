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
