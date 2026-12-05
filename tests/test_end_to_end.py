"""End-to-end test on synthetic SINAN-like files: ingest -> validate -> store -> train -> forecast -> API."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient


def fake_year(path, year, n=4000, entry_date=True, seed=0):
    rng = np.random.default_rng(seed + year)
    onset = pd.Timestamp(f'{year}-01-01') + pd.to_timedelta(rng.integers(0, 364, n), unit='D')
    notif = onset + pd.to_timedelta(rng.integers(0, 10, n), unit='D')
    digit = notif + pd.to_timedelta(rng.integers(0, 40, n), unit='D')
    classi = rng.choice(['10', '5 ', '1 '], n, p=[0.6, 0.3, 0.1])
    enc = digit + pd.to_timedelta(rng.integers(0, 30, n), unit='D')
    f = lambda d: pd.Series(d).dt.strftime('%Y%m%d').values
    df = pd.DataFrame({'DT_SIN_PRI': f(onset), 'DT_NOTIFIC': f(notif), 'DT_ENCERRA': f(enc), 'CLASSI_FIN': classi,
                       'ID_MN_RESI': rng.choice(['355030', '330455', '230440', '521190'], n), 'ID_MUNICIP': '355030'})
    if entry_date:
        df['DT_DIGITA'] = f(digit)
    path.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path / 'part-0.parquet', index=False)
    return df


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp('arbo')
    raw = root / 'raw' / 'dengue'
    for y in (2020, 2021, 2022):
        fake_year(raw / f'DENGBR{y % 100:02d}.parquet', y, entry_date=(y != 2020))
    import os
    os.environ.update(ARBOVIBASE_RAW_DIR=str(root / 'raw'), ARBOVIBASE_STORE_DIR=str(root / 'store'),
                      ARBOVIBASE_MODEL_DIR=str(root / 'models'))
    return root


def test_pipeline_and_api(env):
    from arbovibase import config, forecast
    from arbovibase.models import registry, train
    from arbovibase.pipeline import ingest, store
    s = config.load()
    dq = ingest.ingest('dengue', s.path('raw_dir'), s.path('store_dir'), log=lambda m: None)
    assert dq.status == 'warning'                                  # 2020 has no entry date: reported
    assert any('DT_DIGITA absent' in c.detail for c in dq.checks)
    V, weeks, muns = store.cube('dengue', s.path('store_dir'))
    assert V.shape[0] == 4 and V.shape[2] == 27
    k = store.known_at(V, len(weeks) - 1)
    assert (k[:, -1] <= V[:, -1, -1] + 1e-6).all()                   # latest week incomplete, never above final
    for kind in ('ma4', 'ridge'):
        model, meta = train.train(V, weeks, muns, kind, cutoff='2022-10-02', log=lambda m: None)
        registry.save(model, meta, s.path('model_dir'), 'dengue')
    assert registry.load(s.path('model_dir'), 'dengue')[1]['kind'] == 'ridge'
    forecast.run('dengue', s, cutoff='2022-10-02', log=lambda m: None)
    from arbovibase.api import main
    main.settings = s
    c = TestClient(main.app)
    fc = c.get('/forecasts', params={'disease': 'dengue'}).json()
    assert fc['meta']['contract_version'] == '1.0' and fc['meta']['data_cutoff'] == '2022-10-02'
    assert len(fc['forecasts']) == 4 * 4
    p = fc['forecasts'][0]
    assert p['lower_95'] <= p['lower_80'] <= p['median'] <= p['upper_80'] <= p['upper_95']
    assert {a['level'] for a in c.get('/alerts', params={'disease': 'dengue'}).json()['alerts']} <= {'none', 'watch', 'alert'}
    ex = c.get('/explanations', params={'disease': 'dengue', 'municipality': '355030'}).json()['explanations']
    assert len(ex) == 4 and len(ex[0]['drivers']) == 3
    assert len(c.get('/history', params={'disease': 'dengue', 'municipality': '355030'}).json()['history']) == 52


def test_schema_error_is_reported(tmp_path):
    from arbovibase.pipeline import ingest
    df = pd.DataFrame({'DT_SIN_PRI': ['20240101'], 'ID_MN_RESI': ['355030']})
    tri, gap, checks = ingest.process_year(df, list(df.columns), 2024)
    assert tri is None and checks[0].status == 'error'
