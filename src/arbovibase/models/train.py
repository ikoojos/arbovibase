"""Train a forecasting model on the vintage store, following the AutoML protocol's rules.

Rows: every origin whose target week is before the training cutoff. Inputs as known at each origin
(or final, if the selected option says so). Labels as known at the cutoff, never later (FM2).
Intervals come from residuals on the last 52 weeks before the cutoff, from a fit that did not see them;
the model is then refitted on all rows.
"""
import numpy as np
import pandas as pd

from ..research import automl_lib as A

KINDS = {
    'persistence': lambda s: A.Baseline('persistence'),
    'ma4': lambda s: A.Baseline('ma4'),
    'ewma': lambda s: A.Baseline('ewma'),
    'snaive': lambda s: A.Baseline('snaive'),
    'ridge': lambda s: A.Ridge(s),
    'randomforest': lambda s: A.RF(s),
    'lightgbm': lambda s: A.LGBM(s),
}
FEATURES = A.BASE_COLS + A.CAT_COLS


BIN_EDGES = [0.05, 0.5, 1.5, 2.5, 3.5]      # forecast size bands on log(1 + cases): interval width varies with size
QUANTILES = (0.025, 0.1, 0.9, 0.975)


def cap(idx, n=A.MAX_ROWS):
    """Random subset of row indices (seed fixed), as in the protocol's compute limits."""
    if len(idx) <= n:
        return idx
    return np.sort(np.random.default_rng(A.SEED).choice(idx, n, replace=False))


def _rows(V, weeks, muns, cutoff, history_from=None):
    cfg = dict(val_start=str(cutoff.date()), test_start=str(cutoff.date()))
    base, X = A.make_rows(V, weeks, muns, cfg)
    keep = base.split.values == 0
    if history_from is not None:
        keep &= base.t.values >= int(np.searchsorted(weeks, pd.Timestamp(history_from)))
    return base[keep].reset_index(drop=True), {k: v[keep].reset_index(drop=True) for k, v in X.items()}


def train(V, weeks, muns, kind='lightgbm', cutoff=None, train_features='rt', skip1=False,
          history_from=None, params=None, log=print):
    """Return (model, meta). cutoff: first week NOT used for training (default: last week + 1)."""
    cutoff = pd.Timestamp(cutoff) if cutoff is not None else weeks[-1] + pd.Timedelta(weeks=1)
    base, X = _rows(V, weeks, muns, cutoff, history_from)
    feat = lambda mode, idx: X[mode].iloc[idx].join(base.iloc[idx][['snaive', 'sin', 'cos', 'h', 'uf']])
    tw = weeks[base.t.values] + pd.to_timedelta(base.h.values.astype(int) * 7, unit='D')
    hold = np.flatnonzero(tw >= cutoff - pd.Timedelta(weeks=52))
    fit_idx = np.flatnonzero(tw < cutoff - pd.Timedelta(weeks=52))
    y = base['y_known'].values
    make = KINDS[kind]
    m0 = make(skip1)
    for k, v in (params or {}).items():
        setattr(m0, k, v)
    if kind not in ('persistence', 'ma4', 'ewma', 'snaive'):
        i0 = cap(fit_idx)
        m0.fit(feat(train_features, i0), y[i0])
    ph = m0.predict(feat('rt', hold))
    res = y[hold] - ph
    hh = base.h.values[hold].astype(int)
    bins = np.digitize(ph, BIN_EDGES)
    quant = {}
    for h in range(1, A.H + 1):
        for b in range(len(BIN_EDGES) + 1):
            r = res[(hh == h) & (bins == b)]
            if len(r) < 200:                                 # too few: pool horizons for this size band
                r = res[bins == b] if (bins == b).sum() >= 200 else res[hh == h]
            quant[f'{h}_{b}'] = {str(q): float(np.quantile(r, q)) for q in QUANTILES}
    model = make(skip1)
    for k in ('alpha', 'n_iter', 'epochs'):
        if hasattr(m0, k) and getattr(m0, k) is not None:
            setattr(model, k, getattr(m0, k))
    for k, v in (params or {}).items():
        setattr(model, k, v)
    if kind not in ('persistence', 'ma4', 'ewma', 'snaive'):
        idx = cap(np.arange(len(base)))
        model.fit(feat(train_features, idx), y[idx])
    ref = feat('rt', hold)[A.BASE_COLS].median().to_dict()
    meta = dict(name=kind, kind=kind, train_features=train_features, skip1=bool(skip1),
                history_from=str(history_from) if history_from else None,
                trained_until=str((cutoff - pd.Timedelta(weeks=1)).date()), rows=int(len(base)),
                holdout_mae=float(np.mean(np.abs(res))), residual_quantiles=quant, interval_bins=BIN_EDGES, reference_values=ref,
                features=FEATURES)
    log(f'trained {kind}: {len(base)} rows, holdout MAE (log1p) {meta["holdout_mae"]:.4f}')
    return model, meta
