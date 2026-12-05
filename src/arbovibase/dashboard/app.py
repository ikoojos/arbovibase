"""ArboviBase dashboard for health authorities. Talks only to the prediction API (AD7).

    streamlit run src/arbovibase/dashboard/app.py
"""
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API = os.environ.get('ARBOVIBASE_API_URL', 'http://localhost:8000')
REF = Path(os.environ.get('ARBOVIBASE_REFERENCE_DIR', Path(__file__).resolve().parents[3] / 'data' / 'reference'))
UF = {'11': 'RO', '12': 'AC', '13': 'AM', '14': 'RR', '15': 'PA', '16': 'AP', '17': 'TO', '21': 'MA', '22': 'PI',
      '23': 'CE', '24': 'RN', '25': 'PB', '26': 'PE', '27': 'AL', '28': 'SE', '29': 'BA', '31': 'MG', '32': 'ES',
      '33': 'RJ', '35': 'SP', '41': 'PR', '42': 'SC', '43': 'RS', '50': 'MS', '51': 'MT', '52': 'GO', '53': 'DF'}
LEVEL_COLOUR = {'alert': '#c0392b', 'watch': '#e67e22', 'none': '#95a5a6'}

st.set_page_config(page_title='ArboviBase', layout='wide')


@st.cache_data(ttl=300)
def get(path, **params):
    r = requests.get(f'{API}{path}', params=params, timeout=60)
    r.raise_for_status()
    return r.json()


@st.cache_data
def names():
    p = REF / 'municipios.csv'                      # columns: municipality (6 digits), name
    if p.exists():
        df = pd.read_csv(p, dtype=str)
        return dict(zip(df.municipality, df.name))
    return {}


def label(code):
    n = names().get(code)
    return f'{n} ({UF.get(code[:2], code[:2])})' if n else f'{code} ({UF.get(code[:2], code[:2])})'


with st.sidebar:
    st.title('ArboviBase')
    try:
        available = {d: get('/runs', disease=d) for d in ['dengue', 'chikungunya', 'zika']}
    except Exception as e:
        st.error(f'API not reachable at {API}: {e}')
        st.stop()
    available = {d: r for d, r in available.items() if r}
    if not available:
        st.warning('No forecasts yet. Run the weekly pipeline first.')
        st.stop()
    disease = st.selectbox('Disease', list(available))
    runs = available[disease]
    cutoff = st.selectbox('Data up to week starting', runs[::-1])
    state = st.selectbox('State', ['All'] + [f'{k} {v}' for k, v in UF.items()])
    state = None if state == 'All' else state.split()[0]

al = get('/alerts', disease=disease, cutoff=cutoff, **({'state': state} if state else {}))
meta = al['meta']
A = pd.DataFrame(al['alerts'])

st.header(f"{disease.capitalize()}: forecasts for the next 4 weeks")
st.caption(f"Data up to the week starting {meta['data_cutoff']} · model {meta['model_name']} "
           f"{meta['model_version']} · contract v{meta['contract_version']}")
dq = meta['data_quality']
icon = {'ok': '🟢', 'warning': '🟠', 'error': '🔴'}[dq['status']]
with st.expander(f"{icon} Data quality: {dq['status']}"):
    st.dataframe(pd.DataFrame(dq['checks']), hide_index=True, use_container_width=True)

c1, c2, c3 = st.columns(3)
c1.metric('Municipalities in alert', int((A.level == 'alert').sum()))
c2.metric('On watch', int((A.level == 'watch').sum()))
c3.metric('Municipalities monitored', len(A))

st.subheader('Municipalities in alert or on watch')
show = A[A.level != 'none'].copy()
if show.empty:
    st.info('No municipality is expected to reach its alert level in the next 4 weeks.')
else:
    show['municipality_name'] = show.municipality.map(label)
    st.dataframe(show[['municipality_name', 'level', 'first_week', 'max_median', 'threshold']]
                 .rename(columns={'municipality_name': 'Municipality', 'level': 'Level', 'first_week': 'From week',
                                  'max_median': 'Highest weekly forecast', 'threshold': 'Alert threshold'}),
                 hide_index=True, use_container_width=True)

st.subheader('Municipality detail')
options = list(show.municipality) + [m for m in A.municipality if m not in set(show.municipality)]
mun = st.selectbox('Municipality', options, format_func=label)
if mun:
    fc = pd.DataFrame(get('/forecasts', disease=disease, cutoff=cutoff, municipality=mun)['forecasts'])
    hi = pd.DataFrame(get('/history', disease=disease, cutoff=cutoff, municipality=mun)['history'])
    thr = float(A.loc[A.municipality == mun, 'threshold'].iloc[0])
    fig = go.Figure()
    fig.add_bar(x=hi.week, y=hi.known_cases, name='Cases reported so far', marker_color='#7f8c8d')
    fig.add_scatter(x=list(fc.target_week) + list(fc.target_week[::-1]),
                    y=list(fc.upper_80) + list(fc.lower_80[::-1]), fill='toself', line_width=0,
                    fillcolor='rgba(41,128,185,0.25)', name='80% range')
    fig.add_scatter(x=fc.target_week, y=fc['median'], mode='lines+markers', name='Forecast',
                    line_color='#2980b9')
    fig.add_hline(y=thr, line_dash='dot', line_color=LEVEL_COLOUR['alert'], annotation_text='Alert threshold')
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), yaxis_title='Cases per week',
                      legend=dict(orientation='h', y=1.12))
    st.plotly_chart(fig, use_container_width=True)
    st.caption('The last few bars are still incomplete: cases keep being reported for several weeks.')
    ex = get('/explanations', disease=disease, cutoff=cutoff, municipality=mun)['explanations']
    st.markdown('**Main drivers of the forecast**')
    for e in ex:
        parts = [f"{d['name']} ({'+' if d['factor'] >= 1 else '−'}{abs(d['factor'] - 1) * 100:.0f}%)"
                 for d in e['drivers']]
        st.write(f"Week starting {e['target_week']} (+{e['horizon']}): " + '; '.join(parts))
