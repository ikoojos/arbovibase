"""Weekly forecast job: the active model behind the prediction contract (AD7).

For a data cutoff (default: the latest week in the store) it produces, for every municipality:
forecasts for 1-4 weeks ahead with 80% and 95% intervals, alert status, explanations of the main drivers,
and the recent history as known at the cutoff. Outputs go to <store>/<disease>/runs/<cutoff>/.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .contract import CONTRACT_VERSION, DataQuality, DataQualityCheck, Meta
from .models import registry
from .pipeline import features as F
from .pipeline import store as S
from .research.automl_lib import BASE_COLS, H, MAX_LAG

DRIVER_GROUPS = {
    'cases in the last 2 weeks': ['lag1', 'lag2'],
    'trend over weeks 3-8': ['lag3', 'lag4', 'lag5', 'lag6', 'lag7', 'lag8'],
    'level over the last 26 weeks': ['level'],
    'same week last year': ['snaive'],
    'time of year': ['sin', 'cos'],
}


def explain(model, X, ref):
    """Model-agnostic drivers: change in the forecast when a group of inputs is set to its typical value."""
    base = model.predict(X)
    out = {}
    for name, cols in DRIVER_GROUPS.items():
        x = X.copy()
        for c in cols:
            x[c] = np.float32(ref[c])
        out[name] = np.exp(base - model.predict(x))       # multiplicative effect on (1 + cases)
    return pd.DataFrame(out)


def thresholds(V, t, years, q, floor):
    lo = max(0, t - 52 * years)
    hi = max(lo + 1, t - MAX_LAG)                           # weeks old enough to be essentially final
    known = S.known_at(V, t)[:, lo:hi]
    return np.maximum(np.quantile(known, q, axis=1), floor)


def run(disease, settings, cutoff=None, log=print):
    store_dir, model_dir = settings.path('store_dir'), settings.path('model_dir')
    model, mm = registry.load(model_dir, disease)
    V, weeks, muns = S.cube(disease, store_dir)
    t = len(weeks) - 1 if cutoff is None else int(np.searchsorted(weeks, pd.Timestamp(cutoff), side='right') - 1)
    X = F.features_at(V, weeks, muns, t)
    yhat = model.predict(X[BASE_COLS + ['uf']])
    rq = mm['residual_quantiles']
    hv = X['h'].values.astype(int)
    bins = np.digitize(yhat, mm['interval_bins'])
    q = lambda p: np.array([rq[f'{h}_{b}'][p] for h, b in zip(hv, bins)])
    pts = pd.DataFrame({
        'municipality': X.municipality, 'state': X.municipality.str[:2], 'target_week': X.target_week.dt.date,
        'horizon': hv, 'median': np.expm1(yhat),
        'lower_80': np.expm1(yhat + q('0.1')), 'upper_80': np.expm1(yhat + q('0.9')),
        'lower_95': np.expm1(yhat + q('0.025')), 'upper_95': np.expm1(yhat + q('0.975'))})
    num = ['median', 'lower_80', 'upper_80', 'lower_95', 'upper_95']
    pts[num] = pts[num].clip(lower=0).round(1)
    thr = pd.Series(thresholds(V, t, settings.alert_years, settings.alert_quantile, settings.alert_min_cases),
                    index=muns)
    pts['threshold'] = pts.municipality.map(thr)
    pts['level'] = np.where(pts['median'] >= pts.threshold, 'alert',
                            np.where(pts.upper_80 >= pts.threshold, 'watch', 'none'))
    rank = {'none': 0, 'watch': 1, 'alert': 2}
    alerts = []
    for m, g in pts.sort_values('horizon').groupby('municipality', sort=False):
        lvl = max(g.level, key=rank.get)
        first = g.loc[g.level == lvl, 'target_week'].iloc[0] if lvl != 'none' else None
        alerts.append(dict(municipality=m, state=m[:2], level=lvl, first_week=first,
                           threshold=round(float(thr[m]), 1), max_median=float(g['median'].max())))
    alerts = pd.DataFrame(alerts)
    ex = explain(model, X[BASE_COLS + ['uf']], mm['reference_values'])
    ex.insert(0, 'municipality', X.municipality.values)
    ex.insert(1, 'target_week', X.target_week.dt.date.values)
    ex.insert(2, 'horizon', hv)
    k = S.known_at(V, t)[:, max(0, t - 51):t + 1]
    hist = pd.DataFrame(k, index=muns, columns=[w.date() for w in weeks[max(0, t - 51):t + 1]])
    hist = hist.stack().rename('known_cases').reset_index().rename(columns={'level_0': 'municipality',
                                                                            'level_1': 'week'})
    dq = DataQuality.model_validate_json((Path(store_dir) / disease / 'quality.json').read_text())
    lag_check = DataQualityCheck(name='recent weeks incomplete', status='ok',
                                 detail='the last weeks are still being reported; the models account for this')
    meta = Meta(disease=disease, model_name=mm['name'], model_version=mm['version'],
                trained_until=mm.get('trained_until'), data_cutoff=weeks[t].date(),
                issued_at=datetime.now(timezone.utc),
                data_quality=DataQuality(status=dq.status, checks=dq.checks + [lag_check]))
    out = Path(store_dir) / disease / 'runs' / str(weeks[t].date())
    out.mkdir(parents=True, exist_ok=True)
    pts.drop(columns=['threshold', 'level']).to_parquet(out / 'forecasts.parquet', index=False)
    alerts.to_parquet(out / 'alerts.parquet', index=False)
    ex.to_parquet(out / 'explanations.parquet', index=False)
    hist.to_parquet(out / 'history.parquet', index=False)
    (out / 'meta.json').write_text(meta.model_dump_json(indent=1))
    (Path(store_dir) / disease / 'runs' / 'LATEST').write_text(str(weeks[t].date()))
    n = alerts.level.value_counts().to_dict()
    log(f'{disease} cutoff {weeks[t].date()}: {len(muns)} municipalities; alerts {n}; model {mm["name"]}-{mm["version"]}')
    return out
