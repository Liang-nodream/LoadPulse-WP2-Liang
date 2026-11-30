"""Adapter for LoadPulse Data v2.1.0; strict UTC-grid alignment."""
import numpy as np
import pandas as pd

REGIONS = {'QLD1': 'Australia/Brisbane', 'NSW1': 'Australia/Sydney',
           'VIC1': 'Australia/Melbourne', 'SA1': 'Australia/Adelaide', 'TAS1': 'Australia/Hobart'}
COVID_START = pd.Timestamp('2020-01-30')
COVID_END = pd.Timestamp('2023-05-06')
REQUIRED = {'region_id', 'timestamp_utc', 'local_date', 'local_hour', 'day_of_week',
            'is_weekend', 'load_mw', 'day_type', 'is_public_holiday', 'is_covid_period',
            'is_missing', 'quality_flag', 'version'}


def local_boundary(date, tz):
    return pd.Timestamp(date).tz_localize(tz).tz_convert('UTC')


def grid(start, end, tz):
    # SA1 local midnight is a UTC half-hour. Use the actual UTC hourly grid.
    return pd.date_range(local_boundary(start, tz).ceil('h'), local_boundary(end, tz).ceil('h'), freq='h', inclusive='left')


def load_region(region, start, end, loader=None):
    tz = REGIONS[region]
    timestamps = grid(start, end, tz)
    if not len(timestamps):
        raise ValueError('Empty requested period')
    if loader is None:
        from loadpulse_data import load_aemo_data, __version__
        if __version__ != '2.1.0':
            raise RuntimeError(f'Expected loadpulse-data 2.1.0, found {__version__}')
        loader = load_aemo_data
    raw = loader(region=region, start=timestamps[0], end=timestamps[-1], full_qc=True,
                 exclude_covid=False, drop_missing=False).copy()
    missing = REQUIRED - set(raw.columns)
    if missing:
        raise ValueError(f'Missing data columns: {sorted(missing)}')
    if raw.empty:
        raise ValueError('No data for requested region and dates')
    if not raw['region_id'].astype('string').eq(region).all():
        raise ValueError('Mixed region data')
    raw['timestamp'] = pd.to_datetime(raw['timestamp_utc'], utc=True)
    if raw['timestamp'].isna().any() or raw['timestamp'].duplicated().any():
        raise ValueError('Invalid or duplicate UTC timestamp')
    if not raw['timestamp'].isin(timestamps).all():
        raise ValueError('Unexpected UTC timestamp outside requested grid')
    t = raw['timestamp'].dt.tz_convert(tz)
    local_date = t.dt.tz_localize(None).dt.normalize()
    covid = local_date.ge(COVID_START) & local_date.lt(COVID_END)
    for name, expected in [('local_date', local_date.dt.strftime('%Y-%m-%d')),
                           ('local_hour', t.dt.hour), ('day_of_week', t.dt.dayofweek+1),
                           ('is_weekend', t.dt.dayofweek.ge(5).astype(int)),
                           ('is_covid_period', covid.astype(int))]:
        if not raw[name].eq(expected).fillna(False).all():
            raise ValueError(f'Calendar field mismatch: {name}')
    if not raw['is_public_holiday'].isin([0, 1]).all():
        raise ValueError('Unknown holiday flag')
    day_type = np.where(raw['is_public_holiday'].eq(1), 'PUBLIC_HOLIDAY',
                        np.where(raw['is_weekend'].eq(1), 'WEEKEND', 'WEEKDAY'))
    if not raw['day_type'].astype('string').eq(day_type).fillna(False).all():
        raise ValueError('day_type priority mismatch')
    versions = raw['version'].dropna().astype(str).unique()
    if len(versions) != 1 or not versions[0].startswith('v2.1.0') or raw['version'].isna().any():
        raise ValueError(f'Expected one v2.1.0 dataset version, got {versions}')
    if not raw['quality_flag'].isin(['OK', 'PARTIAL_HOUR', 'MISSING']).all():
        raise ValueError('Unknown QC flag')
    if not raw['is_missing'].isin([0,1]).all():
        raise ValueError('Unknown missing flag')
    # Restore absent rows; don't fabricate actual values or holiday labels.
    keep = raw[['timestamp','load_mw','day_type','quality_flag','is_missing']].rename(columns={'load_mw':'actual','quality_flag':'source_quality_flag'})
    data = pd.DataFrame({'timestamp':timestamps}).merge(keep, on='timestamp', how='left', validate='one_to_one')
    data['actual'] = pd.to_numeric(data['actual'], errors='raise').astype(float)
    data['source_quality_flag'] = data['source_quality_flag'].astype('string').fillna('ABSENT_ROW')
    local_date = data['timestamp'].dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
    data['excluded_covid'] = local_date.ge(COVID_START) & local_date.lt(COVID_END)
    data['actual_ok'] = data['source_quality_flag'].eq('OK') & data['is_missing'].eq(0) & np.isfinite(data['actual'])
    # Negative net dispatch load is physically valid (especially SA1).
    return data, str(versions[0])
