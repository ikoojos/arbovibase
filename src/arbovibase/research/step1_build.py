"""ArboviBase AutoML, step 1: municipality-level reporting triangles from raw SINAN files.

For each case: municipality of residence, week of symptom onset, weeks from onset to entry into the
system (DT_DIGITA) and weeks from onset to the closing date if the case was discarded (DT_ENCERRA with
CLASSI_FIN = 5). Lags of 26 weeks or more are pooled into 26. Only aggregated counts are written.
Adapted from the ICML 2027 step-1 notebook (state level) to municipalities.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

MAX_LAG = 26
NEVER = 99
PLAN = {
    'dengue': ('dengue', 'DENGBR', [10, 11, 12, 13, 20, 21, 22, 23, 24]),
    'chikungunya': ('chikungunya', 'CHIKBR', [20, 21, 22, 23, 24]),
    'zika': ('zika', 'ZIKABR', [20, 21, 22, 23, 24]),
}
WANT = ['DT_SIN_PRI', 'DT_NOTIFIC', 'DT_DIGITA', 'DT_ENCERRA', 'CLASSI_FIN', 'ID_MN_RESI', 'ID_MUNICIP']


def to_date(s):
    s = s.astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
    d = pd.to_datetime(s, format='%Y%m%d', errors='coerce')
    miss = d.isna() & ~s.isin(['', 'nan', 'None', 'NaT', '<NA>'])
    if miss.any():
        d[miss] = pd.to_datetime(s[miss], format='%Y-%m-%d', errors='coerce')
    return d


def epiweek_start(d):
    """SINAN epidemiological weeks start on Sunday."""
    return (d - pd.to_timedelta((d.dt.weekday + 1) % 7, unit='D')).dt.normalize()


def build(raw_dir, out_dir, diseases=None, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    log = {}
    for dis, (folder, prefix, years) in PLAN.items():
        if diseases and dis not in diseases:
            continue
        out = f'{out_dir}/{dis}_tri_mun.parquet'
        if os.path.exists(out):
            if verbose:
                print(dis, 'already built, skipping')
            continue
        tris = []
        for yy in years:
            path = f'{raw_dir}/{folder}/{prefix}{yy:02d}.parquet'
            if not os.path.exists(path):
                log[f'{dis}{yy}'] = 'missing file'
                print(dis, yy, 'MISSING')
                continue
            parts = sorted(glob.glob(f'{path}/*.parquet')) or [path]
            frames = []
            for p in parts:
                names = pq.ParquetFile(p).schema.names
                frames.append(pd.read_parquet(p, columns=[c for c in WANT if c in names]))
            df = pd.concat(frames, ignore_index=True)
            del frames
            for c in WANT:
                if c not in df:
                    df[c] = np.nan
            onset, digit, enc = to_date(df['DT_SIN_PRI']), to_date(df['DT_DIGITA']), to_date(df['DT_ENCERRA'])
            mun = df['ID_MN_RESI'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str[:6]
            mun = mun.where(mun.str.fullmatch(r'\d{6}'),
                            df['ID_MUNICIP'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str[:6])
            ok = (onset.notna() & digit.notna() & (digit >= onset) & ((digit - onset).dt.days <= 730)
                  & mun.str.fullmatch(r'\d{6}'))
            ow = epiweek_start(onset[ok])
            dig_lag = ((epiweek_start(digit[ok]) - ow).dt.days // 7).clip(0, MAX_LAG)
            classi = df.loc[ok, 'CLASSI_FIN'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
            enc_lag = ((epiweek_start(enc[ok]) - ow).dt.days // 7).clip(0, MAX_LAG)
            disc_lag = enc_lag.where(classi.eq('5') & enc_lag.notna(), NEVER)
            T = pd.DataFrame({'mun': mun[ok].values, 'onset_week': ow.values,
                              'dig_lag': dig_lag.values.astype(np.int16),
                              'disc_lag': disc_lag.values.astype(np.int16)})
            tris.append(T.groupby(['mun', 'onset_week', 'dig_lag', 'disc_lag']).size().rename('n').reset_index())
            L = {'records': int(len(df)), 'kept_pct': round(float(ok.mean() * 100), 2),
                 'discarded_pct': round(float(classi.eq('5').mean() * 100), 2),
                 'municipalities': int(mun[ok].nunique())}
            log[f'{dis}{yy}'] = L
            if verbose:
                print(dis, 2000 + yy, L)
            del df, T
        if tris:
            tri = pd.concat(tris).groupby(['mun', 'onset_week', 'dig_lag', 'disc_lag'])['n'].sum().reset_index()
            tri['n'] = tri['n'].astype(np.int32)
            tri.to_parquet(out, index=False, compression='zstd')
            if verbose:
                print(dis, 'rows', len(tri), 'MB', round(os.path.getsize(out) / 1e6, 2))
    with open(f'{out_dir}/step1_log.json', 'a') as f:
        json.dump(log, f, indent=1, default=str)
    return log


# ------------------------------------------------------------------------------------------------
# Version 1.1: full history. Keeps the notification lag of every case and the notification-to-entry
# gap where both dates exist, so years without DT_DIGITA (dengue 2014-2019) can be given estimated
# vintages (see automl_lib.build_cube). dig_lag = -1 marks "entry date not in the file".
# ------------------------------------------------------------------------------------------------
PLAN_V2 = {'dengue': ('dengue', 'DENGBR', list(range(10, 25))),
           'zika': ('zika', 'ZIKABR', list(range(17, 25)))}


def build_v2(raw_dir, out_dir, disease='dengue', years=None, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    folder, prefix, default_years = PLAN_V2[disease]
    out = f'{out_dir}/{disease}_tri_mun_v2.parquet'
    gap_out = f'{out_dir}/{disease}_gap_v2.parquet'
    if os.path.exists(out) and os.path.exists(gap_out):
        if verbose:
            print(disease, 'v2 already built, skipping')
        return
    tris, gaps, log = [], [], {}
    for yy in (years or default_years):
        path = f'{raw_dir}/{folder}/{prefix}{yy:02d}.parquet'
        if not os.path.exists(path):
            log[f'{disease}{yy}'] = 'missing file'
            print(disease, yy, 'MISSING')
            continue
        parts = sorted(glob.glob(f'{path}/*.parquet')) or [path]
        frames = []
        for p in parts:
            names = pq.ParquetFile(p).schema.names
            frames.append(pd.read_parquet(p, columns=[c for c in WANT if c in names]))
        df = pd.concat(frames, ignore_index=True)
        del frames
        has_dig = 'DT_DIGITA' in df and df['DT_DIGITA'].notna().any()
        for c in WANT:
            if c not in df:
                df[c] = np.nan
        onset, notif = to_date(df['DT_SIN_PRI']), to_date(df['DT_NOTIFIC'])
        digit, enc = to_date(df['DT_DIGITA']), to_date(df['DT_ENCERRA'])
        mun = df['ID_MN_RESI'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str[:6]
        mun = mun.where(mun.str.fullmatch(r'\d{6}'),
                        df['ID_MUNICIP'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str[:6])
        base_ok = onset.notna() & notif.notna() & mun.str.fullmatch(r'\d{6}') & ((notif - onset).dt.days <= 730)
        if has_dig:
            ok = base_ok & digit.notna() & (digit >= onset) & ((digit - onset).dt.days <= 730)
        else:
            ok = base_ok
        ow = epiweek_start(onset[ok])
        nl = ((epiweek_start(notif[ok]) - ow).dt.days // 7).clip(0, MAX_LAG)
        if has_dig:
            dl = ((epiweek_start(digit[ok]) - ow).dt.days // 7).clip(0, MAX_LAG)
            g = ((epiweek_start(digit[ok]) - epiweek_start(notif[ok])).dt.days // 7).clip(0, MAX_LAG)
            G = pd.DataFrame({'uf': mun[ok].str[:2].values, 'year': 2000 + yy, 'gap': g.values.astype(np.int16)})
            gaps.append(G.groupby(['uf', 'year', 'gap']).size().rename('n').reset_index())
        else:
            dl = pd.Series(-1, index=ow.index)
        classi = df.loc[ok, 'CLASSI_FIN'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
        el = ((epiweek_start(enc[ok]) - ow).dt.days // 7).clip(0, MAX_LAG)
        disc = el.where(classi.eq('5') & el.notna(), NEVER)
        T = pd.DataFrame({'mun': mun[ok].values, 'onset_week': ow.values,
                          'notif_lag': nl.values.astype(np.int16), 'dig_lag': dl.values.astype(np.int16),
                          'disc_lag': disc.values.astype(np.int16)})
        tris.append(T.groupby(['mun', 'onset_week', 'notif_lag', 'dig_lag', 'disc_lag']).size().rename('n').reset_index())
        L = {'records': int(len(df)), 'kept_pct': round(float(ok.mean() * 100), 2), 'has_entry_date': bool(has_dig),
             'discarded_pct': round(float(classi.eq('5').mean() * 100), 2), 'municipalities': int(mun[ok].nunique())}
        log[f'{disease}{yy}'] = L
        if verbose:
            print(disease, 2000 + yy, L, flush=True)
        del df, T
    tri = pd.concat(tris).groupby(['mun', 'onset_week', 'notif_lag', 'dig_lag', 'disc_lag'])['n'].sum().reset_index()
    tri['n'] = tri['n'].astype(np.int32)
    tri.to_parquet(out, index=False, compression='zstd')
    pd.concat(gaps).to_parquet(gap_out, index=False)
    with open(f'{out_dir}/step1_v2_log.json', 'w') as f:
        json.dump(log, f, indent=1, default=str)
    if verbose:
        print(disease, 'v2 rows', len(tri), 'MB', round(os.path.getsize(out) / 1e6, 2))
