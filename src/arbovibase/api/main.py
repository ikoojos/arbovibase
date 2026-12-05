"""Prediction API (AD7). Serves the latest forecast run (or a given cutoff) through the contract schemas.

    uvicorn arbovibase.api.main:app --port 8000
"""
import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from .. import config
from ..contract import (CONTRACT_VERSION, AlertResponse, Disease, Driver, Explanation, ExplanationResponse,
                        ForecastResponse, HistoryResponse, Meta)

app = FastAPI(title='ArboviBase prediction API', version=CONTRACT_VERSION,
              description='Weekly arbovirus forecasts by municipality (prediction contract v' + CONTRACT_VERSION + ')')
settings = config.load()


def run_dir(disease, cutoff=None):
    base = settings.path('store_dir') / disease / 'runs'
    if cutoff is None:
        if not (base / 'LATEST').exists():
            raise HTTPException(404, f'no forecast run for {disease}')
        cutoff = (base / 'LATEST').read_text().strip()
    d = base / str(cutoff)
    if not (d / 'meta.json').exists():
        raise HTTPException(404, f'no forecast run for {disease} at {cutoff}')
    return d


@lru_cache(maxsize=32)
def _read(path, mtime):
    return pd.read_parquet(path)


def table(d, name):
    p = d / f'{name}.parquet'
    return _read(str(p), p.stat().st_mtime)


def meta(d):
    return Meta.model_validate_json((d / 'meta.json').read_text())


def filt(df, municipality=None, state=None):
    if municipality:
        df = df[df.municipality == municipality]
    if state:
        df = df[df.municipality.str[:2] == state]
    return df


@app.get('/health')
def health():
    return {'status': 'ok', 'contract_version': CONTRACT_VERSION}


@app.get('/runs')
def runs(disease: Disease = 'dengue'):
    base = settings.path('store_dir') / disease / 'runs'
    return sorted(p.name for p in base.glob('*/') if (p / 'meta.json').exists()) if base.exists() else []


@app.get('/meta', response_model=Meta)
def get_meta(disease: Disease = 'dengue', cutoff: str | None = None):
    return meta(run_dir(disease, cutoff))


@app.get('/forecasts', response_model=ForecastResponse)
def forecasts(disease: Disease = 'dengue', municipality: str | None = None, state: str | None = None,
              cutoff: str | None = None):
    d = run_dir(disease, cutoff)
    df = filt(table(d, 'forecasts'), municipality, state)
    return ForecastResponse(meta=meta(d), forecasts=df.to_dict('records'))


@app.get('/alerts', response_model=AlertResponse)
def alerts(disease: Disease = 'dengue', state: str | None = None,
           level: list[str] = Query(default=['alert', 'watch', 'none']), cutoff: str | None = None):
    d = run_dir(disease, cutoff)
    df = filt(table(d, 'alerts'), state=state)
    df = df[df.level.isin(level)].sort_values('max_median', ascending=False)
    return AlertResponse(meta=meta(d), alerts=df.to_dict('records'))


@app.get('/explanations', response_model=ExplanationResponse)
def explanations(municipality: str, disease: Disease = 'dengue', cutoff: str | None = None, top: int = 3):
    d = run_dir(disease, cutoff)
    df = filt(table(d, 'explanations'), municipality)
    drivers = [c for c in df.columns if c not in ('municipality', 'target_week', 'horizon')]
    out = []
    for _, r in df.iterrows():
        ds = sorted(drivers, key=lambda c: -abs(r[c] - 1))[:top]
        out.append(Explanation(municipality=r.municipality, target_week=r.target_week, horizon=int(r.horizon),
                               drivers=[Driver(name=c, factor=round(float(r[c]), 3)) for c in ds]))
    return ExplanationResponse(meta=meta(d), explanations=out)


@app.get('/history', response_model=HistoryResponse)
def history(municipality: str, disease: Disease = 'dengue', cutoff: str | None = None):
    d = run_dir(disease, cutoff)
    df = filt(table(d, 'history'), municipality)
    if df.empty:
        raise HTTPException(404, f'unknown municipality {municipality}')
    return HistoryResponse(meta=meta(d), municipality=municipality,
                           history=[{'week': w, 'known_cases': float(c)} for w, c in zip(df.week, df.known_cases)])
