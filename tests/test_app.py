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
    assert len(at.tabs) == 6
    at.sidebar.multiselect(key='metodo').select('iterativo').run(); assert not at.exception
    at.sidebar.checkbox(key='exc_iliq').check().run(); assert not at.exception
    at.sidebar.radio(key='metrica').set_value('PD_RW').run(); assert not at.exception
    at.sidebar.checkbox(key='pd_log').check().run(); assert not at.exception

def test_empresa_azul_e_sem_serie():
    R = _res(); A = R[R.status == 'analisada']
    sem = A[A.metodo != 'iterativo'].iloc[0]
    at = _app()
    for tk in ('AZUL3', sem.ticker):
        r = A[A.ticker == tk].iloc[0]; rot = f"{r.empresa} ({r.ticker})"
        at.selectbox(key='empresa_sel').select(rot).run(); assert not at.exception, at.exception
        for m in ('μ = r (risco-neutro)', 'μ = m_CAPM (real-world)'):
            at.radio(key='drift').set_value(m).run(); assert not at.exception, at.exception
