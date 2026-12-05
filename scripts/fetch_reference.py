"""Fetch IBGE reference data (run where there is internet access, e.g. Colab or your laptop).

    python scripts/fetch_reference.py            # municipality names -> data/reference/municipios.csv
    python scripts/fetch_reference.py --neighbours   # also boundaries and the neighbour list for the GNN

Names come from the IBGE localities API. Boundaries come from IBGE's official municipal mesh (Malha
Municipal) through the geobr package; two municipalities are neighbours if their boundaries touch.
SINAN uses 6-digit codes (the 7-digit IBGE code without its check digit).
"""
import argparse
from pathlib import Path

import pandas as pd
import requests

OUT = Path(__file__).resolve().parents[1] / 'data' / 'reference'


def names():
    r = requests.get('https://servicodados.ibge.gov.br/api/v1/localidades/municipios', timeout=120)
    r.raise_for_status()
    df = pd.DataFrame([{'municipality': str(m['id'])[:6], 'code7': str(m['id']), 'name': m['nome'],
                        'state': str(m['id'])[:2]} for m in r.json()])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / 'municipios.csv', index=False)
    print(f'{len(df)} municipalities -> {OUT / "municipios.csv"}')


def neighbours(year=2022):
    import geobr          # pip install geobr geopandas
    g = geobr.read_municipality(code_muni='all', year=year)
    g['municipality'] = g.code_muni.astype(int).astype(str).str[:6]
    g = g[['municipality', 'geometry']].to_crs(5880)            # SIRGAS 2000 / Brazil Polyconic (metres)
    g.to_file(OUT / f'municipios_{year}.gpkg', driver='GPKG')
    pairs = g.sjoin(g, predicate='touches')[['municipality_left', 'municipality_right']]
    pairs = pairs[pairs.municipality_left != pairs.municipality_right].drop_duplicates()
    pairs.columns = ['municipality', 'neighbour']
    pairs.to_csv(OUT / f'neighbours_{year}.csv', index=False)
    print(f'{len(pairs)} neighbour pairs among {g.municipality.nunique()} municipalities -> '
          f'{OUT / f"neighbours_{year}.csv"}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--neighbours', action='store_true')
    a = p.parse_args()
    names()
    if a.neighbours:
        neighbours()
