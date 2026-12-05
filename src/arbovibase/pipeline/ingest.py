"""Batch ingestion of SINAN files (AD1) with the validation layer (AD2).

Each yearly file becomes aggregated counts by municipality, onset week and reporting lags (the
"reporting triangle"), which is what the vintage store keeps (AD8). Individual records never leave this
step. Validation follows the ECSA findings: tolerate additive schema changes but report them, fail on
missing required fields, and make silent faults visible (code tables, encoding, municipality codes,
counts against published totals).
"""
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..contract import DataQuality, DataQualityCheck

MAX_LAG = 26
NEVER = 99
PREFIX = {'dengue': 'DENGBR', 'chikungunya': 'CHIKBR', 'zika': 'ZIKABR'}
REQUIRED = ['DT_SIN_PRI', 'DT_NOTIFIC', 'CLASSI_FIN']
USED = ['DT_SIN_PRI', 'DT_NOTIFIC', 'DT_DIGITA', 'DT_ENCERRA', 'CLASSI_FIN', 'ID_MN_RESI', 'ID_MUNICIP']
KNOWN_CLASSI = {'', '1', '2', '3', '4', '5', '8', '10', '11', '12', '13'}


def _str(s):
    return s.astype(str).str.strip().str.replace(r'\.0$', '', regex=True).replace({'nan': '', 'None': '', '<NA>': ''})


def to_date(s):
    s = _str(s)
    d = pd.to_datetime(s, format='%Y%m%d', errors='coerce')
    miss = d.isna() & s.ne('')
    if miss.any():
        d[miss] = pd.to_datetime(s[miss], format='%Y-%m-%d', errors='coerce')
    return d


def epiweek_start(d):
    """SINAN epidemiological weeks start on Sunday."""
    return (d - pd.to_timedelta((d.dt.weekday + 1) % 7, unit='D')).dt.normalize()


def read_year(path):
    parts = sorted(glob.glob(f'{path}/*.parquet')) or [path]
    names = pq.ParquetFile(parts[0]).schema.names
    frames = [pd.read_parquet(p, columns=[c for c in USED if c in pq.ParquetFile(p).schema.names]) for p in parts]
    return pd.concat(frames, ignore_index=True), names


def process_year(df, columns, year, published_total=None, previous_columns=None):
    """Aggregate one yearly file and validate it. Returns (triangle, gap table, checks)."""
    checks = []
    missing = [c for c in REQUIRED if c not in columns]
    has_mun = 'ID_MN_RESI' in columns or 'ID_MUNICIP' in columns
    if missing or not has_mun:
        checks.append(DataQualityCheck(name=f'{year} schema', status='error',
                                       detail=f'missing required fields: {missing + ([] if has_mun else ["ID_MN_RESI"])}'))
        return None, None, checks
    if previous_columns is not None:
        added = sorted(set(columns) - set(previous_columns))
        removed = sorted(set(previous_columns) - set(columns))
        if added or removed:
            checks.append(DataQualityCheck(name=f'{year} schema drift', status='warning',
                                           detail=f'added {added[:8]}{"..." if len(added) > 8 else ""}; '
                                                  f'removed {removed[:8]}{"..." if len(removed) > 8 else ""}'))
    has_dig = 'DT_DIGITA' in columns and df['DT_DIGITA'].notna().any()
    if not has_dig:
        checks.append(DataQualityCheck(name=f'{year} entry date', status='warning',
                                       detail='DT_DIGITA absent: real-time values estimated from notification date'))
    for c in USED:
        if c not in df:
            df[c] = np.nan
    onset, notif = to_date(df['DT_SIN_PRI']), to_date(df['DT_NOTIFIC'])
    digit, enc = to_date(df['DT_DIGITA']), to_date(df['DT_ENCERRA'])
    mun = _str(df['ID_MN_RESI']).str[:6]
    mun = mun.where(mun.str.fullmatch(r'\d{6}'), _str(df['ID_MUNICIP']).str[:6])
    classi_raw = df['CLASSI_FIN'].astype(str)
    classi = _str(df['CLASSI_FIN'])
    padded = int((classi_raw.str.len() != classi_raw.str.strip().str.len()).sum())
    if padded:
        checks.append(DataQualityCheck(name=f'{year} encoding', status='ok',
                                       detail=f'{padded} classification codes had padding spaces (stripped)'))
    unknown = classi[~classi.isin(KNOWN_CLASSI)]
    if len(unknown):
        checks.append(DataQualityCheck(name=f'{year} code table', status='warning',
                                       detail=f'{len(unknown)} records with unknown CLASSI_FIN codes '
                                              f'{sorted(unknown.unique())[:5]}'))
    ok = onset.notna() & notif.notna() & mun.str.fullmatch(r'\d{6}') & ((notif - onset).dt.days.between(-30, 730))
    if has_dig:
        ok &= digit.notna() & (digit >= onset) & ((digit - onset).dt.days <= 730)
    kept = float(ok.mean()) if len(ok) else 0.0
    status = 'ok' if kept >= 0.95 else ('warning' if kept >= 0.8 else 'error')
    checks.append(DataQualityCheck(name=f'{year} completeness', status=status,
                                   detail=f'{len(df)} records, {kept:.2%} usable, '
                                          f'{int((~mun.str.fullmatch(r"[0-9]{6}")).sum())} without municipality'))
    if published_total:
        diff = (len(df) - published_total) / published_total
        checks.append(DataQualityCheck(name=f'{year} reconciliation', status='ok' if abs(diff) <= 0.005 else 'warning',
                                       detail=f'{len(df)} records vs {published_total} published ({diff:+.2%})'))
    ow = epiweek_start(onset[ok])
    nl = ((epiweek_start(notif[ok]) - ow).dt.days // 7).clip(0, MAX_LAG)
    gap = None
    if has_dig:
        dl = ((epiweek_start(digit[ok]) - ow).dt.days // 7).clip(0, MAX_LAG)
        g = ((epiweek_start(digit[ok]) - epiweek_start(notif[ok])).dt.days // 7).clip(0, MAX_LAG)
        gap = (pd.DataFrame({'uf': mun[ok].str[:2].values, 'year': year, 'gap': g.values.astype(np.int16)})
               .groupby(['uf', 'year', 'gap']).size().rename('n').reset_index())
    else:
        dl = pd.Series(-1, index=ow.index)
    el = ((epiweek_start(enc[ok]) - ow).dt.days // 7).clip(0, MAX_LAG)
    disc = el.where(classi[ok].eq('5') & el.notna(), NEVER)
    tri = (pd.DataFrame({'mun': mun[ok].values, 'onset_week': ow.values,
                         'notif_lag': nl.values.astype(np.int16), 'dig_lag': dl.values.astype(np.int16),
                         'disc_lag': disc.values.astype(np.int16)})
           .groupby(['mun', 'onset_week', 'notif_lag', 'dig_lag', 'disc_lag']).size().rename('n').reset_index())
    return tri, gap, checks


def ingest(disease, raw_dir, store_dir, years=None, published_totals=None, log=print):
    """Read every available yearly file for a disease and (re)build its aggregated store."""
    raw_dir, out = Path(raw_dir), Path(store_dir) / disease
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(raw_dir / disease / f'{PREFIX[disease]}[0-9][0-9].parquet')))
    if years:
        files = [f for f in files if int(f[-10:-8]) in {y % 100 for y in years}]
    if not files:
        raise FileNotFoundError(f'no {PREFIX[disease]}yy.parquet files in {raw_dir / disease}')
    tris, gaps, checks, prev = [], [], [], None
    for f in files:
        year = 2000 + int(f[-10:-8])
        df, cols = read_year(f)
        tri, gap, ch = process_year(df, cols, year, (published_totals or {}).get(year), prev)
        prev = cols
        checks += ch
        if tri is not None:
            tris.append(tri)
        if gap is not None:
            gaps.append(gap)
        log(f'{disease} {year}: ' + '; '.join(f'{c.status}: {c.detail}' for c in ch))
        del df
    tri = pd.concat(tris).groupby(['mun', 'onset_week', 'notif_lag', 'dig_lag', 'disc_lag'])['n'].sum().reset_index()
    tri['n'] = tri['n'].astype(np.int32)
    tri.to_parquet(out / 'triangle.parquet', index=False, compression='zstd')
    if gaps:
        pd.concat(gaps).to_parquet(out / 'gap.parquet', index=False)
    worst = 'error' if any(c.status == 'error' for c in checks) else (
        'warning' if any(c.status == 'warning' for c in checks) else 'ok')
    dq = DataQuality(status=worst, checks=checks)
    (out / 'quality.json').write_text(dq.model_dump_json(indent=1))
    return dq
