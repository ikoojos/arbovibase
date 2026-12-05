"""Model inputs at a forecast origin, as known at that date (no future information; FM2).

Identical definitions to the AutoML protocol (research/automl_lib.make_rows): eight weekly lags, a 26-week
level, the value 52 weeks before the target, season of the target week, horizon and state.
"""
import numpy as np
import pandas as pd

from ..research.automl_lib import H, LAGS, MAX_LAG, NLAG


def features_at(V, weeks, muns, t):
    """One row per municipality and horizon for origin week index t (needs t >= 26)."""
    if t < MAX_LAG:
        raise ValueError('need at least 26 weeks of history before the origin')
    M = V.shape[0]
    fin = V[:, :, MAX_LAG]
    w8 = np.arange(t, t - NLAG, -1)
    lags = np.log1p(np.maximum(V[:, w8, np.arange(NLAG)], 0))
    w26 = np.arange(t, t - 26, -1)
    level = np.log1p(np.maximum(V[:, w26, np.clip(t - w26, 0, MAX_LAG)].mean(1), 0))
    uf = np.array([int(m[:2]) for m in muns], np.int16)
    rows = []
    for h in range(1, H + 1):
        target = weeks[t] + pd.Timedelta(weeks=h)
        sw = t + h - 52
        sn = np.log1p(np.maximum(fin[:, sw], 0)) if sw >= 0 else level
        woy = 2 * np.pi * target.dayofyear / 365.25
        f = pd.DataFrame(lags.astype(np.float32), columns=LAGS)
        f['level'] = level.astype(np.float32)
        f['snaive'] = sn.astype(np.float32)
        f['sin'] = np.float32(np.sin(woy))
        f['cos'] = np.float32(np.cos(woy))
        f['h'] = np.float32(h)
        f['uf'] = uf
        f['municipality'] = muns
        f['target_week'] = target
        rows.append(f)
    return pd.concat(rows, ignore_index=True)
