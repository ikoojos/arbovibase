"""ArboviBase AutoML, step 2: real-time evaluation of forecasting models and AutoML (PROTOCOL.md v1.0).

Two protocols are run for every model:
  'rt'  real-time (main): inputs as known at each origin; train/validation labels as known at
        deployment (test start); test labels final; data options selected on validation.
  'fin' final data (retrospective backtest, for comparison): final inputs and labels throughout.
Every unit of work writes its own JSON to OUT/results/<config>/ and is skipped if it already exists,
so a disconnected Colab session resumes where it stopped.
"""
import gc
import hashlib
import json
import os
import time
import traceback

import numpy as np
import pandas as pd

MAX_LAG = 26
SEED = 2026
H = 4
NLAG = 8
LAGS = [f'lag{k}' for k in range(1, NLAG + 1)]
BASE_COLS = LAGS + ['level', 'snaive', 'sin', 'cos', 'h']
CAT_COLS = ['uf']
MAX_ROWS = 1_500_000
MAX_ROWS_RF = 500_000
MAX_ROWS_AUTOML = 750_000   # deviation D1: AutoML runs out of memory on Colab with 1.5M rows
LEVELS = [0.5, 0.2, 0.05]          # central intervals 50, 80, 95%

CONFIGS = {
    # v1.1 main: continuous 2010-2024 history; 2014-2019 vintages estimated (no entry date in the files)
    'dengue_2010_2024': dict(disease='dengue', tri='dengue_tri_mun_v2.parquet', gap='dengue_gap_v2.parquet',
                             start='2010-01-03', end='2024-12-28', val_start='2023-01-01',
                             test_start='2024-01-01', full=True, short_from='2020-06-28',
                             gap_years=[2010, 2011, 2012, 2013, 2020, 2021, 2022],
                             check_eras={'2010-2013': ('2010-01-03', '2013-12-28', [2010, 2011, 2012, 2013]),
                                         '2020-2022': ('2019-12-29', '2022-12-31', [2020, 2021, 2022])}),
    'chikungunya_2020_2024': dict(disease='chikungunya', tri='chikungunya_tri_mun.parquet',
                                  start='2019-12-29', end='2024-12-28', val_start='2023-01-01',
                                  test_start='2024-01-01', full=False),
    'dengue_2010_2013': dict(disease='dengue', tri='dengue_tri_mun.parquet', start='2010-01-03',
                             end='2013-12-28', val_start='2012-01-01', test_start='2013-01-01', full=False),
    'zika_2020_2024': dict(disease='zika', tri='zika_tri_mun.parquet', start='2019-12-29', end='2024-12-28',
                           val_start='2023-01-01', test_start='2024-01-01', full=False),
    'zika_2017_2024': dict(disease='zika', tri='zika_tri_mun_v2.parquet', gap='zika_gap_v2.parquet',
                           start='2017-01-01', end='2024-12-28', val_start='2023-01-01',
                           test_start='2024-01-01', full=False, short_from='2020-06-28',
                           gap_years=[2020, 2021, 2022],
                           check_eras={'2020-2021': ('2019-12-29', '2021-12-25', [2020, 2021]),
                                       '2022': ('2021-12-26', '2022-12-31', [2022])}),
}


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


# ----------------------------------------------------------------------------------------------
# Data: vintage cube and feature rows
# ----------------------------------------------------------------------------------------------
def gap_distribution(gap, years):
    """P(entry week - notification week = g | state), g = 0..26, from years that have both dates."""
    g = gap[gap.year.isin(years)]
    tab = g.pivot_table(index='uf', columns='gap', values='n', aggfunc='sum', fill_value=0)
    tab = tab.reindex(columns=range(MAX_LAG + 1), fill_value=0)
    nat = tab.sum(0).values.astype(np.float64)
    P = {uf: (row.values / row.values.sum()) if row.values.sum() >= 200 else nat / nat.sum()
         for uf, row in tab.iterrows()}
    P['__national__'] = nat / nat.sum()
    return P


def build_cube(tri, start, end, gap_p=None, proxy_all=False):
    """V[m, w, l] = count for onset week w as known l weeks later (l = 26: final).

    Cases whose file has no entry date (dig_lag = -1), or every case if proxy_all, get an estimated
    entry week: notification week plus a gap drawn from gap_p (expected counts, so fractional)."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    tri = tri[(tri.onset_week >= start) & (tri.onset_week <= end)]
    weeks = pd.date_range(start, end, freq='7D')
    muns = np.sort(tri.mun.unique())
    mi = np.searchsorted(muns, tri.mun.values)
    wi = ((tri.onset_week.values - np.datetime64(start)) // np.timedelta64(7, 'D')).astype(int)
    keep = (wi >= 0) & (wi < len(weeks))
    mi, wi, t = mi[keep], wi[keep], tri[keep]
    M, W = len(muns), len(weeks)
    n = t.n.values.astype(np.float64)
    dig = t.dig_lag.values.astype(int)
    proxy = (dig < 0) | proxy_all
    E = np.zeros((M, W, MAX_LAG + 1), np.float32)
    real = ~proxy
    np.add.at(E, (mi[real], wi[real], dig[real]), n[real])
    if proxy.any():
        if gap_p is None:
            raise ValueError('cases without entry date need a gap distribution')
        nl = t.notif_lag.values.astype(int)[proxy]
        ufs = np.array([m[:2] for m in muns])[mi[proxy]]
        Pm = np.stack([gap_p.get(u, gap_p['__national__']) for u in ufs])
        for g in range(MAX_LAG + 1):
            np.add.at(E, (mi[proxy], wi[proxy], np.minimum(nl + g, MAX_LAG)), n[proxy] * Pm[:, g])
    D = np.zeros_like(E)
    d = t.disc_lag.values.astype(int) != 99
    entry_lb = np.where(proxy, t.notif_lag.values.astype(int) if 'notif_lag' in t else 0, dig)
    dl = np.maximum(t.disc_lag.values.astype(int), entry_lb)[d]
    np.add.at(D, (mi[d], wi[d], dl), n[d])
    V = np.cumsum(E, 2) - np.cumsum(D, 2)
    del E, D
    return V, weeks, muns


def proxy_check(tri, gap, eras):
    """How close are estimated vintages to true ones? For each era with real entry dates, build the
    cube from true entry dates and from the estimate (gap distribution from the other eras only), and
    compare log(1 + count) at lags 0-8. Also the naive estimate: entry = notification week."""
    out = {}
    for name, (start, end, years) in eras.items():
        other = [y for e, (_, _, ys) in eras.items() if e != name for y in ys]
        sub = tri[(tri.dig_lag >= 0)]
        Vt, _, _ = build_cube(sub, start, end)
        Vp, _, _ = build_cube(sub, start, end, gap_distribution(gap, other), proxy_all=True)
        zero = {'__national__': np.eye(MAX_LAG + 1)[0]}
        Vn, _, _ = build_cube(sub, start, end, zero, proxy_all=True)
        lt, lp, ln = (np.log1p(np.maximum(v[:, :, :9], 0)) for v in (Vt, Vp, Vn))
        out[name] = {'mae_by_lag_estimate': [round(float(x), 4) for x in np.abs(lp - lt).mean((0, 1))],
                     'mae_by_lag_naive': [round(float(x), 4) for x in np.abs(ln - lt).mean((0, 1))],
                     'share_of_final_true_lag0_4': [round(float(Vt[:, :, l].sum() / max(Vt[:, :, -1].sum(), 1)), 3)
                                                    for l in range(5)],
                     'share_of_final_estimate_lag0_4': [round(float(Vp[:, :, l].sum() / max(Vp[:, :, -1].sum(), 1)), 3)
                                                        for l in range(5)]}
        del Vt, Vp, Vn
    return out


def known(V, w, t):
    """Values of weeks w as known at the end of week t (arrays broadcast over municipalities)."""
    lag = np.clip(t - w, 0, MAX_LAG)
    return V[:, w, lag]


def make_rows(V, weeks, muns, cfg):
    """Feature rows for every origin t >= 26 and horizon h with target week t + h inside the data."""
    M, W, _ = V.shape
    val_i = int(np.searchsorted(weeks, pd.Timestamp(cfg['val_start'])))
    test_i = int(np.searchsorted(weeks, pd.Timestamp(cfg['test_start'])))
    cut = test_i - 1                                   # last complete week before deployment
    uf = np.array([int(m[:2]) for m in muns], np.int16)
    fin = V[:, :, MAX_LAG]
    parts = []
    for t in range(MAX_LAG, W - 1):
        w8 = np.arange(t, t - NLAG, -1)                # lag1 = week t
        rt_l = np.log1p(np.maximum(V[:, w8, np.arange(NLAG)], 0))
        fi_l = np.log1p(np.maximum(fin[:, w8], 0))
        w26 = np.arange(t, t - 26, -1)
        rt_lv = np.log1p(np.maximum(V[:, w26, np.clip(t - w26, 0, MAX_LAG)].mean(1), 0))
        fi_lv = np.log1p(np.maximum(fin[:, w26].mean(1), 0))
        for h in range(1, H + 1):
            tg = t + h
            if tg >= W:
                break
            sw = tg - 52
            sn = np.log1p(np.maximum(fin[:, sw], 0)) if sw >= 0 else fi_lv
            woy = 2 * np.pi * weeks[tg].dayofyear / 365.25
            lab_known = fin[:, tg] if tg > cut else V[:, tg, min(cut - tg, MAX_LAG)]
            split = 0 if tg < val_i else (1 if tg < test_i else 2)
            parts.append(dict(m=np.arange(M, dtype=np.int32), t=np.full(M, t, np.int16),
                              h=np.full(M, h, np.int8), split=np.full(M, split, np.int8),
                              rt=rt_l, fi=fi_l, rt_lv=rt_lv, fi_lv=fi_lv, sn=sn,
                              sin=np.full(M, np.sin(woy), np.float32), cos=np.full(M, np.cos(woy), np.float32),
                              y_fin=np.log1p(np.maximum(fin[:, tg], 0)),
                              y_known=np.log1p(np.maximum(lab_known, 0))))
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    base = pd.DataFrame({'m': cat['m'], 't': cat['t'], 'h': cat['h'].astype(np.float32), 'split': cat['split'],
                         'uf': uf[cat['m']], 'snaive': cat['sn'].astype(np.float32),
                         'sin': cat['sin'], 'cos': cat['cos'],
                         'y_fin': cat['y_fin'].astype(np.float32), 'y_known': cat['y_known'].astype(np.float32)})
    X = {}
    for mode, L, lv in [('rt', 'rt', 'rt_lv'), ('fin', 'fi', 'fi_lv')]:
        f = pd.DataFrame(cat[L].astype(np.float32), columns=LAGS)
        f['level'] = cat[lv].astype(np.float32)
        X[mode] = f
    return base, X


# ----------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------
def cols(skip1, with_cat=False):
    c = [x for x in BASE_COLS if not (skip1 and x == 'lag1')]
    return c + (CAT_COLS if with_cat else [])


class Baseline:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, *a, **k):
        return self

    def predict(self, X):
        L = np.expm1(X[LAGS].values.astype(np.float64))
        if self.kind == 'persistence':
            return X['lag1'].values
        if self.kind == 'ma4':
            return np.log1p(L[:, :4].mean(1))
        if self.kind == 'ewma':
            w = 0.5 ** np.arange(NLAG)
            return np.log1p((L * w).sum(1) / w.sum())
        if self.kind == 'snaive':
            return X['snaive'].values
        raise ValueError(self.kind)


class Ridge:
    def __init__(self, skip1):
        self.skip1 = skip1

    def fit(self, X, y, Xv=None, yv=None):
        from sklearn.linear_model import Ridge as R
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        c = cols(self.skip1)
        best = None
        for a in ([0.1, 1.0, 10.0] if Xv is not None else [getattr(self, 'alpha', 1.0)]):
            p = make_pipeline(StandardScaler(), R(alpha=a)).fit(X[c], y)
            s = np.mean(np.abs(p.predict(Xv[c]) - yv)) if Xv is not None else 0
            if best is None or s < best[0]:
                best = (s, a, p)
        self.alpha, self.p = best[1], best[2]
        return self

    def predict(self, X):
        return self.p.predict(X[cols(self.skip1)])


class RF:
    def __init__(self, skip1):
        self.skip1 = skip1

    def fit(self, X, y, Xv=None, yv=None):
        from sklearn.ensemble import RandomForestRegressor
        X, y = sample(X, y, MAX_ROWS_RF)
        self.p = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, max_features=0.5,
                                       n_jobs=-1, random_state=SEED).fit(X[cols(self.skip1, True)], y)
        return self

    def predict(self, X):
        return self.p.predict(X[cols(self.skip1, True)])


class LGBM:
    def __init__(self, skip1):
        self.skip1 = skip1
        self.n_iter = None

    def fit(self, X, y, Xv=None, yv=None):
        import lightgbm as lgb
        X, y = sample(X, y, MAX_ROWS)
        c = cols(self.skip1, True)
        prm = dict(objective='l1', learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
                   feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=SEED, verbose=-1)
        dtr = lgb.Dataset(X[c], y, categorical_feature=['uf'])
        if Xv is not None:
            dv = lgb.Dataset(Xv[c], yv, categorical_feature=['uf'], reference=dtr)
            self.p = lgb.train(prm, dtr, 2000, valid_sets=[dv],
                               callbacks=[lgb.early_stopping(50, verbose=False)])
            self.n_iter = self.p.best_iteration
        else:
            self.p = lgb.train(prm, dtr, self.n_iter or 500)
        return self

    def predict(self, X):
        return self.p.predict(X[cols(self.skip1, True)], num_iteration=self.n_iter)


class Torch:
    """LSTM or TCN over the lag sequence (oldest to newest) plus static inputs."""

    def __init__(self, kind, skip1):
        self.kind, self.skip1, self.epochs = kind, skip1, None

    def _arrays(self, X):
        seq = [c for c in reversed(LAGS) if not (self.skip1 and c == 'lag1')]
        S = X[seq].values.astype(np.float32)
        st = X[['level', 'snaive', 'sin', 'cos', 'h']].values.astype(np.float32)
        return S, st

    def _net(self, nseq, nst):
        import torch.nn as nn
        kind = self.kind

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                if kind == 'lstm':
                    s.enc = nn.LSTM(1, 64, batch_first=True)
                else:
                    s.c1 = nn.Conv1d(1, 32, 3, padding=2, dilation=1)
                    s.c2 = nn.Conv1d(32, 32, 3, padding=4, dilation=2)
                s.head = nn.Sequential(nn.Linear((64 if kind == 'lstm' else 32) + nst, 64), nn.ReLU(),
                                       nn.Linear(64, 1))

            def forward(s, x, st):
                import torch
                if kind == 'lstm':
                    _, (hN, _) = s.enc(x.unsqueeze(-1))
                    z = hN[-1]
                else:
                    z = torch.relu(s.c1(x.unsqueeze(1)))[..., :x.shape[1]]
                    z = torch.relu(s.c2(z))[..., :x.shape[1]].mean(-1)
                return s.head(torch.cat([z, st], 1)).squeeze(-1)
        return Net()

    def fit(self, X, y, Xv=None, yv=None):
        import torch
        torch.manual_seed(SEED)
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        X, y = sample(X, y, MAX_ROWS)
        S, st = self._arrays(X)
        self.mu = (S.mean(), S.std() + 1e-6, st.mean(0), st.std(0) + 1e-6)   # training rows only (CL-07)
        net = self._net(S.shape[1], st.shape[1]).to(dev)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        tS, tst, ty = (torch.tensor(a, device=dev) for a in self._norm(S, st) + (np.asarray(y, np.float32),))
        best, bad, max_ep = (np.inf, None), 0, (15 if Xv is not None else self.epochs)
        for ep in range(max_ep):
            net.train()
            perm = torch.randperm(len(ty), device=dev)
            for i in range(0, len(ty), 8192):
                b = perm[i:i + 8192]
                loss = torch.abs(net(tS[b], tst[b]) - ty[b]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            if Xv is not None:
                self.net, self.dev = net, dev
                s = np.mean(np.abs(self.predict(Xv) - yv))
                if s < best[0]:
                    best, bad = (s, ep + 1), 0
                    state = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 3:
                        break
        if Xv is not None:
            net.load_state_dict(state)
            self.epochs = best[1]
        self.net, self.dev = net, dev
        return self

    def _norm(self, S, st):
        return ((S - self.mu[0]) / self.mu[1]).astype(np.float32), ((st - self.mu[2]) / self.mu[3]).astype(np.float32)

    def predict(self, X):
        import torch
        S, st = self._norm(*self._arrays(X))
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(S), 65536):
                out.append(self.net(torch.tensor(S[i:i + 65536], device=self.dev),
                                    torch.tensor(st[i:i + 65536], device=self.dev)).cpu().numpy())
        return np.concatenate(out)


class AutoGluon:
    def __init__(self, skip1, path, time_limit, default=False):
        self.skip1, self.path, self.tl, self.default = skip1, path, time_limit, default
        self.internal_val = None

    def fit(self, X, y, Xv=None, yv=None):
        from autogluon.tabular import TabularPredictor
        X, y = sample(X, y, MAX_ROWS_AUTOML)
        c = cols(self.skip1, True)
        tr = X[c].assign(y=np.asarray(y))
        tr['uf'] = tr['uf'].astype('category')
        kw = dict(presets='medium_quality', time_limit=self.tl, verbosity=1)
        import shutil
        shutil.rmtree(self.path, ignore_errors=True)
        self.p = TabularPredictor(label='y', eval_metric='mean_absolute_error', path=self.path)
        if Xv is not None and not self.default:
            va = Xv[c].assign(y=np.asarray(yv))
            va['uf'] = va['uf'].astype('category')
            self.p.fit(tr, tuning_data=va, **kw)
            self.model = self.p.model_best
        else:
            self.p.fit(tr, **kw)                       # framework default validation (random holdout)
            self.model = self.p.model_best
        lb = self.p.leaderboard(silent=True)
        self.internal_val = float(-lb.loc[lb.model == self.p.model_best, 'score_val'].iloc[0])
        self.chosen = self.p.model_best
        self.release()
        return self

    def release(self):
        """Drop models from memory (they stay on disk and reload on predict)."""
        try:
            self.p.unpersist()
        except Exception:
            pass
        gc.collect()

    def discard(self):
        import shutil
        self.release()
        shutil.rmtree(self.path, ignore_errors=True)

    def refit(self, X=None, y=None):
        """Refit the chosen ensemble on training + validation rows (AutoGluon's refit_full)."""
        self.p.refit_full(model='best')
        self.model = self.p.model_refit_map().get(self.p.model_best, self.p.model_best)
        self.release()
        return self

    def predict(self, X):
        x = X[cols(self.skip1, True)].copy()
        x['uf'] = x['uf'].astype('category')
        return self.p.predict(x, model=self.model).values


class Flaml:
    def __init__(self, skip1, budget, default=False):
        self.skip1, self.budget, self.default = skip1, budget, default
        self.internal_val = None

    def fit(self, X, y, Xv=None, yv=None):
        from flaml import AutoML
        X, y = sample(X, y, MAX_ROWS_AUTOML)
        c = cols(self.skip1, True)
        self.p = AutoML()
        kw = dict(task='regression', metric='mae', time_budget=self.budget, seed=SEED, verbose=0,
                  estimator_list=['lgbm', 'rf', 'xgboost', 'extra_tree', 'xgb_limitdepth'])
        if Xv is not None and not self.default:
            self.p.fit(X[c], np.asarray(y), X_val=Xv[c], y_val=np.asarray(yv), retrain_full=False, **kw)
        else:
            self.p.fit(X[c], np.asarray(y), **kw)      # framework default validation
        self.internal_val = float(self.p.best_loss)
        self.chosen = self.p.best_estimator
        self.est = None
        return self

    def refit(self, X, y):
        """Retrain the chosen estimator and configuration on training + validation rows."""
        X, y = sample(X, y, MAX_ROWS_AUTOML)
        c = cols(self.skip1, True)
        self.est = type(self.p.model)(task='regression', **self.p.best_config)
        self.est.fit(X[c], np.asarray(y))
        return self

    def predict(self, X):
        if self.est is not None:
            return self.est.predict(X[cols(self.skip1, True)])
        return self.p.predict(X[cols(self.skip1, True)])


def sample(X, y, n):
    if len(X) <= n:
        return X, y
    idx = np.random.default_rng(SEED).choice(len(X), n, replace=False)
    idx.sort()
    return X.iloc[idx], np.asarray(y)[idx]


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------
def intervals(res_val_by_h, yhat, h):
    """Central intervals from validation residual quantiles per horizon (model-agnostic)."""
    out = {}
    for a in LEVELS:
        lo = np.array([np.quantile(res_val_by_h[int(k)], a / 2) for k in range(1, H + 1)], np.float32)
        hi = np.array([np.quantile(res_val_by_h[int(k)], 1 - a / 2) for k in range(1, H + 1)], np.float32)
        out[a] = (yhat + lo[h - 1], yhat + hi[h - 1])
    return out


def wis(y, yhat, iv):
    s = 0.5 * np.abs(y - yhat)
    for a, (l, u) in iv.items():
        s = s + (a / 2) * ((u - l) + 2 / a * (l - y) * (y < l) + 2 / a * (y - u) * (y > u))
    return s / (len(iv) + 0.5)


def boot_ci(err, m, n_boot=1000):
    """95% CI of the mean error, resampling municipalities."""
    M = int(m.max()) + 1
    s = np.bincount(m, err, M)
    c = np.bincount(m, None, M)
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(M, np.full(M, 1 / M), size=n_boot)
    est = (w @ s) / np.maximum(w @ c, 1)
    return [float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))]


def latest_week_sensitivity(model, X, n=20000):
    if model is None:
        return None
    idx = np.random.default_rng(SEED).choice(len(X), min(n, len(X)), replace=False)
    x = X.iloc[idx].copy()
    p0 = model.predict(x)
    x['lag1'] = x['lag1'] + 0.1
    return float(np.mean((model.predict(x) - p0) / 0.1))


# ----------------------------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------------------------
def model_specs(cfg_full, ag_dir, ag_time, flaml_time, use_torch):
    """name -> (factory(skip1, tag), skip options searched, family)."""
    S = {
        'Persistence': (lambda s, tag: Baseline('persistence'), [False], 'baseline'),
        'MA4': (lambda s, tag: Baseline('ma4'), [False], 'baseline'),
        'EWMA': (lambda s, tag: Baseline('ewma'), [False], 'baseline'),
        'SeasonalNaive': (lambda s, tag: Baseline('snaive'), [False], 'baseline'),
        'Ridge-AR': (lambda s, tag: Ridge(False), [False], 'linear'),
        'Ridge-AR-skip1': (lambda s, tag: Ridge(True), [True], 'linear'),
        'RandomForest': (lambda s, tag: RF(s), [False, True], 'classical'),
        'LightGBM': (lambda s, tag: LGBM(s), [False, True], 'classical'),
    }
    if use_torch:
        S['LSTM'] = (lambda s, tag: Torch('lstm', s), [False, True], 'deep')
        S['TCN'] = (lambda s, tag: Torch('tcn', s), [False, True], 'deep')
    S['AutoGluon'] = (lambda s, tag: AutoGluon(s, f'{ag_dir}/{tag}', ag_time), [False, True], 'automl')
    S['FLAML'] = (lambda s, tag: Flaml(s, flaml_time), [False, True], 'automl')
    if cfg_full:
        S['AutoGluon-default'] = (lambda s, tag: AutoGluon(False, f'{ag_dir}/{tag}', ag_time, default=True),
                                  [False], 'automl-default')
        S['FLAML-default'] = (lambda s, tag: Flaml(False, flaml_time, default=True), [False], 'automl-default')
    return S


def evaluate(name, family, protocol, m_val, m_test, base, X, test_mode, res_by_h, thr, extra):
    te = base.split.values == 2
    y = base.y_fin.values[te]
    m = base.m.values[te]
    h = base.h.values[te].astype(int)
    yhat = m_test.predict(X[test_mode][te].join(base.loc[te, ['snaive', 'sin', 'cos', 'h', 'uf']]))
    err = np.abs(yhat - y)
    iv = intervals(res_by_h, yhat, h)
    cov = {f'cov{int((1 - a) * 100)}': float(np.mean((y >= iv[a][0]) & (y <= iv[a][1]))) for a in LEVELS}
    cnt_true, cnt_pred = np.expm1(y), np.expm1(yhat)
    T = thr[m]
    tp = np.sum((cnt_true >= T) & (cnt_pred >= T))
    fn = np.sum((cnt_true >= T) & (cnt_pred < T))
    fp = np.sum((cnt_true < T) & (cnt_pred >= T))
    r = dict(model=name, family=family, protocol=protocol, n_test=int(te.sum()),
             mae=float(err.mean()), mae_ci=boot_ci(err, m),
             mae_by_h={int(k): float(err[h == k].mean()) for k in range(1, H + 1)},
             wis=float(wis(y, yhat, iv).mean()), **cov,
             alert_sens=float(tp / max(tp + fn, 1)), alert_prec=float(tp / max(tp + fp, 1)),
             alert_n=int(tp + fn), **extra)
    return r, yhat


def run_config(name, data_dir, out_dir, protocol_path, ag_time=900, flaml_time=600, use_torch=True,
               only=None, log=print, ag_dir='/tmp/ag', results='results_v11'):
    cfg = CONFIGS[name]
    res_dir = f'{out_dir}/{results}/{name}'
    os.makedirs(res_dir, exist_ok=True)
    phash = sha256(protocol_path)
    t0 = time.time()
    tri = pd.read_parquet(f'{data_dir}/{cfg["tri"]}')
    gap_p = None
    if cfg.get('gap'):
        gap = pd.read_parquet(f'{data_dir}/{cfg["gap"]}')
        gap_p = gap_distribution(gap, cfg['gap_years'])
        if not os.path.exists(f'{res_dir}/_proxy_check.json'):
            pc = proxy_check(tri, gap, cfg['check_eras'])
            json.dump(pc, open(f'{res_dir}/_proxy_check.json', 'w'), indent=1)
            log(f'[{name}] estimated-vintage check: {pc}')
    V, weeks, muns = build_cube(tri, cfg['start'], cfg['end'], gap_p)
    del tri
    base, X = make_rows(V, weeks, muns, cfg)
    test_i = int(np.searchsorted(weeks, pd.Timestamp(cfg['test_start'])))
    val_i = int(np.searchsorted(weeks, pd.Timestamp(cfg['val_start'])))
    thr_from = int(np.searchsorted(weeks, pd.Timestamp(cfg.get('short_from', weeks[MAX_LAG]))))
    hist_known = np.stack([V[:, w, min(test_i - 1 - w, MAX_LAG)] for w in range(thr_from, val_i)], 1)
    thr = np.maximum(np.quantile(hist_known, 0.9, axis=1), 10.0)      # alert level from 2020-2022
    del V, hist_known
    gc.collect()
    tr, va, te = (base.split.values == i for i in range(3))
    hists = {'long': tr}
    if cfg.get('short_from'):
        t_short = int(np.searchsorted(weeks, pd.Timestamp(cfg['short_from'])))
        hists['short'] = tr & (base.t.values >= t_short)
    rng = np.random.default_rng(SEED)
    def capped(mask):
        idx = np.flatnonzero(mask)
        return np.sort(rng.choice(idx, MAX_ROWS, replace=False)) if len(idx) > MAX_ROWS else idx
    tr_idx = {h: capped(m) for h, m in hists.items()}                  # same rows for every model
    trva_idx = {h: capped(m | va) for h, m in hists.items()}
    info = dict(config=name, municipalities=int(len(muns)), weeks=int(len(weeks)),
                rows={'train_' + h: int(m.sum()) for h, m in hists.items()} | {'val': int(va.sum()), 'test': int(te.sum())},
                protocol_sha256=phash, build_seconds=round(time.time() - t0, 1))
    json.dump(info, open(f'{res_dir}/_data.json', 'w'), indent=1)
    log(f'[{name}] data ready: {info}')

    feat = lambda mode, idx: X[mode].iloc[idx].join(base.iloc[idx][['snaive', 'sin', 'cos', 'h', 'uf']])
    lab = lambda col, idx: base[col].values[idx]
    va_idx, te_idx = np.flatnonzero(va), np.flatnonzero(te)
    hist_opts = list(hists)
    specs = model_specs(cfg['full'], ag_dir, ag_time, flaml_time, use_torch)
    if not cfg['full']:
        specs = {k: v for k, v in specs.items() if k not in ('AutoGluon-default', 'FLAML-default')}
    for mname, (make, skips, family) in specs.items():
        if only and mname not in only:
            continue
        for protocol in (['rt'] if family == 'automl-default' else ['rt', 'fin']):
            fn = f'{res_dir}/{mname}__{protocol}.json'
            if os.path.exists(fn):
                continue
            t1 = time.time()
            try:
                ylab = 'y_known' if protocol == 'rt' else 'y_fin'
                trained = family != 'baseline'
                if family == 'automl-default':
                    options = []
                elif not trained:
                    options = [(protocol, False, 'long')]
                elif family == 'automl':
                    options = [(protocol, False, h) for h in hist_opts]
                elif protocol == 'fin':
                    options = [('fin', s, h) for s in skips for h in hist_opts]
                else:
                    options = [(f, s, h) for f in ['rt', 'fin'] for s in skips for h in hist_opts]
                scores, fitted = [], {}
                yv = lab(ylab, va_idx)
                for (fm, s, h) in options:
                    mdl = make(s, f'{name}_{mname}_{protocol}_{fm}_{int(s)}_{h}_sel')
                    if trained:
                        mdl.fit(feat(fm, tr_idx[h]), lab(ylab, tr_idx[h]), feat(protocol, va_idx), yv)
                    pv = mdl.predict(feat(protocol, va_idx))
                    scores.append((float(np.mean(np.abs(pv - yv))), fm, s, h))
                    fitted[(fm, s, h)] = (mdl, pv)
                if family == 'automl-default':
                    # practitioner default: all years, final values, the framework's own validation
                    mdl = make(False, f'{name}_{mname}_default')
                    mdl.fit(feat('fin', trva_idx['long']), lab('y_fin', trva_idx['long']))
                    final, chosen, sel_val = mdl, dict(train_features='fin', skip1=False, history='long'), None
                    res = lab('y_known', va_idx) - final.predict(feat('rt', va_idx))   # in-sample; indicative
                else:
                    scores.sort()
                    sel_val, fm, s, h = scores[0]
                    mdl, pv = fitted[(fm, s, h)]
                    for key, (other, _) in fitted.items():          # free memory of candidates not chosen
                        if key != (fm, s, h) and hasattr(other, 'discard'):
                            other.discard()
                    gc.collect()
                    res = yv - pv
                    chosen = dict(train_features=fm, skip1=bool(s), history=h)
                    if family == 'automl':
                        final = mdl.refit(feat(fm, trva_idx[h]), lab(ylab, trva_idx[h]))
                    elif trained:
                        final = make(s, f'{name}_{mname}_{protocol}_final')
                        for k in ('alpha', 'n_iter', 'epochs'):
                            if hasattr(mdl, k):
                                setattr(final, k, getattr(mdl, k))
                        final.fit(feat(fm, trva_idx[h]), lab(ylab, trva_idx[h]))
                    else:
                        final = mdl
                    del fitted
                hv = base['h'].values[va_idx].astype(int)
                res_by_h = {k: res[hv == k] for k in range(1, H + 1)}
                extra = dict(chosen=chosen, val_mae=sel_val, val_options=scores or None,
                             internal_val=getattr(final, 'internal_val', None),
                             chosen_model=str(getattr(final, 'chosen', '')),
                             latest_week_sensitivity=latest_week_sensitivity(final, feat(protocol, te_idx)),
                             protocol_sha256=phash)
                r, yhat = evaluate(mname, family, protocol, None, final, base, X, protocol, res_by_h, thr, extra)
                if family == 'automl-default':
                    r2, _ = evaluate(mname, family, 'fin', None, final, base, X, 'fin', res_by_h, thr, {})
                    r['mae_final_inputs'] = r2['mae']
                r['seconds'] = round(time.time() - t1, 1)
                pd.DataFrame({'yhat': yhat.astype(np.float32)}).to_parquet(
                    f'{res_dir}/{mname}__{protocol}.pred.parquet', index=False)
                json.dump(r, open(fn, 'w'), indent=1, default=float)
                log(f'[{name}] {mname} {protocol}: test MAE {r["mae"]:.4f} (val {sel_val}) chosen {chosen} '
                    f'{r["seconds"]}s')
            except Exception as e:                                 # keep going; record the failure
                json.dump(dict(model=mname, protocol=protocol, error=repr(e), tb=traceback.format_exc()),
                          open(f'{res_dir}/{mname}__{protocol}.error.json', 'w'), indent=1)
                log(f'[{name}] {mname} {protocol}: FAILED {e!r}')
            gc.collect()
    if not os.path.exists(f'{res_dir}/_keys.parquet'):
        base.loc[te, ['m', 't', 'h', 'y_fin']].assign(mun=muns[base.loc[te, 'm'].values]).to_parquet(
            f'{res_dir}/_keys.parquet', index=False)
    return summarise(res_dir)


def summarise(res_dir):
    from scipy.stats import kendalltau
    rows = [json.load(open(f'{res_dir}/{f}')) for f in sorted(os.listdir(res_dir))
            if f.endswith('.json') and '__' in f and not f.endswith('.error.json')]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    keep = ['model', 'family', 'protocol', 'mae', 'mae_ci', 'val_mae', 'wis', 'cov50', 'cov80', 'cov95',
            'alert_sens', 'alert_prec', 'latest_week_sensitivity', 'chosen', 'chosen_model',
            'internal_val', 'mae_final_inputs', 'seconds']
    df = df[[c for c in keep if c in df]]
    rt = df[df.protocol == 'rt'].set_index('model')
    fi = df[df.protocol == 'fin'].set_index('model')
    both = rt.index.intersection(fi.index)
    tau = None
    if len(both) >= 3:
        k = kendalltau(rt.loc[both, 'mae'].rank(), fi.loc[both, 'mae'].rank())
        tau = dict(tau=float(k.statistic), p=float(k.pvalue), n=int(len(both)))
    sel = rt[rt.family != 'automl-default'].dropna(subset=['val_mae'])
    selected = sel['val_mae'].astype(float).idxmin() if len(sel) else None
    summ = dict(kendall_rt_vs_fin=tau, selected_model=selected,
                rank_rt=rt['mae'].rank().astype(int).to_dict(),
                rank_fin=fi['mae'].rank().astype(int).to_dict())
    df.to_csv(f'{res_dir}/_summary.csv', index=False)
    json.dump(summ, open(f'{res_dir}/_summary.json', 'w'), indent=1, default=str)
    return df, summ
