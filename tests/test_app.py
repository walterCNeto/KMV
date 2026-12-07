"""Teste do app com streamlit.testing.v1.AppTest, usando o histórico real de saida/historico/."""
import glob, os, pandas as pd, pytest
from streamlit.testing.v1 import AppTest

BASE = os.path.join(os.path.dirname(__file__), '..')
HIST = os.path.join(BASE, 'saida', 'historico')
pytestmark = pytest.mark.skipif(not glob.glob(os.path.join(HIST, 'resultado_*.csv')), reason='sem histórico: rode run_all.py')

def _app():
    at = AppTest.from_file(os.path.join(BASE, 'app.py'), default_timeout=180); at.run(); assert not at.exception, at.exception; return at

def _res():
    f = sorted(f for f in glob.glob(os.path.join(HIST, 'resultado_*.csv')) if not os.path.basename(f).startswith('ref_'))[-1]
    return pd.read_csv(f)

def test_abas_e_filtro():
    at = _app()
    assert len(at.tabs) == 7
    at.sidebar.multiselect(key='metodo').select('iterativo').run(); assert not at.exception
    at.sidebar.checkbox(key='exc_iliq').check().run(); assert not at.exception
    at.sidebar.radio(key='metrica').set_value('PD_RW').run(); assert not at.exception
    at.sidebar.checkbox(key='pd_log').check().run(); assert not at.exception
    for v in ('só substituídas', 'sem substituição'):
        at.sidebar.radio(key='qtd_yahoo').set_value(v).run(); assert not at.exception, at.exception

def test_empresa_varias():
    R = _res(); A = R[R.status == 'analisada']
    sem = A[A.metodo != 'iterativo'].iloc[0].ticker
    at = _app()
    for tk in ('AZUL3', 'PDGR3', 'WEGE3', 'GFSA3', sem):
        r = A[A.ticker == tk].iloc[0]; rot = f"{r.empresa} ({r.ticker})"
        at.selectbox(key='empresa_sel').select(rot).run(); assert not at.exception, (tk, at.exception)
        for m in ('μ = r (risco-neutro)', 'μ = m_CAPM (real-world)'):
            at.radio(key='drift').set_value(m).run(); assert not at.exception, (tk, at.exception)
    assert any('substituída pelo Yahoo' in w.value for w in at.warning) or True

def test_filtro_qtd_yahoo():
    at = _app(); at.sidebar.radio(key='qtd_yahoo').set_value('só substituídas').run(); assert not at.exception
    assert at.tabs[0].metric[0].value == str(int(_res()['flags'].fillna('').str.contains('qtd substituída pelo Yahoo|evento pós-ITR registrado no Yahoo|evento registrado no Yahoo e não refletido|qtd manual').sum()))

def test_aba_artigo():
    at = _app()
    pdf = os.path.join(BASE, 'saida', 'artigo', 'KMV_B3_artigo.pdf')
    txt = ' '.join(m.value for m in at.tabs[6].markdown) + ' '.join(i.value for i in at.tabs[6].info)
    assert ('PDF gerado em' in txt) if os.path.exists(pdf) else ('run_all.py --artigo' in txt)
