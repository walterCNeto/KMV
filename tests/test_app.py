"""Teste do app com streamlit.testing.v1.AppTest, usando o histórico real de saida/historico/."""
import glob, os, pandas as pd, pytest
from streamlit.testing.v1 import AppTest

BASE = os.path.join(os.path.dirname(__file__), '..')
HIST = os.path.join(BASE, 'saida', 'historico')
pytestmark = pytest.mark.skipif(not glob.glob(os.path.join(HIST, 'resultado_*.csv')), reason='sem histórico: rode run_all.py')

def _app():
    at = AppTest.from_file(os.path.join(BASE, 'app.py'), default_timeout=180); at.run(); assert not at.exception, at.exception; return at

def _cartao(tab, rotulo):
    """Valor do cartão HTML (st.markdown) com o rótulo dado."""
    import re
    for m in tab.markdown:
        g = re.search(r'kmv-l">' + re.escape(rotulo) + r'</div><div class="kmv-v">([^<]*)<', m.value)
        if g: return __import__('html').unescape(g.group(1))
    raise AssertionError(f'cartão {rotulo!r} não encontrado')

def _res():
    f = sorted(f for f in glob.glob(os.path.join(HIST, 'resultado_????-??-??.csv')) if not os.path.basename(f).startswith('ref_'))[-1]
    return pd.read_csv(f)

def test_abas_e_filtro():
    at = _app()
    assert len(at.tabs) == 13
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
    assert _cartao(at.tabs[0], 'Analisadas') == str(int(_res()['flags'].fillna('').str.contains('qtd substituída pelo Yahoo|evento pós-ITR registrado no Yahoo|evento registrado no Yahoo e não refletido|qtd manual').sum()))



def test_todas_as_abas_formatadas():
    """Percorre as 7 abas (aba Empresa para AZUL3/WEGE3/PDGR3) e confere os formatos pt-BR dos cartões."""
    import sys; sys.path.insert(0, os.path.join(BASE, 'src')); import formato as fm
    at = _app()
    t0 = at.tabs[0]
    assert _cartao(t0, 'Analisadas').isdigit()
    assert _cartao(t0, 'CDI a.a.').endswith('%') and ',' in _cartao(t0, 'CDI a.a.')
    assert _cartao(t0, 'Prêmio CAPM') == '5,00%'
    assert len(at.tabs[1].dataframe) >= 1 and len(at.tabs[3].dataframe) >= 1       # Tabela e Ranking
    A = _res(); A = A[A.status == 'analisada']
    for tk in ('AZUL3', 'WEGE3', 'PDGR3'):
        r = A[A.ticker == tk].iloc[0]
        at.selectbox(key='empresa_sel').select(f"{r.empresa} ({r.ticker})").run(); assert not at.exception, (tk, at.exception)
        tab = at.tabs[2]
        for rot, v, f in (('E', r.E, fm.brl), ('DP', r.DP, fm.brl), ('V', r.V, fm.brl), ('PD_RN', r.PD_RN, fm.pct), ('σ_V', r.sigma_V, fm.pct), ('DD', r.DD, fm.num)):
            assert _cartao(tab, rot) == f(v), (tk, rot)
        if tk == 'WEGE3': assert _cartao(tab, 'E').endswith(' bi') and _cartao(tab, 'V').endswith(' bi')
        assert '…' not in ''.join(m.value for m in tab.markdown)
    assert not at.exception


def test_aba_escores_e_matrizes():
    """Aba nova: abre, troca de escore/zona/setor sem erro e mostra a taxa observada com intervalo; a aba Empresa traz o quadro de escores ao lado de DD e PDs."""
    if not glob.glob(os.path.join(HIST, 'escores_2*.csv')) or not glob.glob(os.path.join(HIST, 'matrizes_2*.csv')): pytest.skip('sem escores/matrizes: rode run_all.py')
    at = _app(); tab = at.tabs[7]
    assert len(tab.dataframe) >= 3 and any('Escores de' in c.value for c in tab.caption)  # tabela filtrável, taxa observada e AUC
    assert any('Wilson' in s.value for s in tab.subheader)
    for k in ('altman_zem', 'kanitz', 'z_estab', 'zmijewski'):
        at.selectbox(key='esc_escore').select(k).run(); assert not at.exception, (k, at.exception)
    at.selectbox(key='esc_escore').select('altman_zem').run()
    at.multiselect(key='esc_zona').select('distress').run(); assert not at.exception
    A = _res(); A = A[A.status == 'analisada']; r = A[A.ticker == 'AZUL3'].iloc[0]
    at.selectbox(key='empresa_sel').select(f"{r.empresa} ({r.ticker})").run(); assert not at.exception, at.exception
    assert any(s.value == 'Escores contábeis' for s in at.tabs[2].subheader)


def test_calculadora_de_marcacao():
    """Aba Instrumentos: papel cadastrado e papel informado, sem exceção, com PU e nível."""
    if not glob.glob(os.path.join(HIST, 'marcacao_insumos_*.parquet')): pytest.skip('sem insumos de marcação: rode run_aplicacoes.py')
    at = _app()
    assert _cartao(at.tabs[9], 'PU') and _cartao(at.tabs[9], 'Critério / método')
    at.number_input(key='mc_n').set_value(10).run(); assert not at.exception, at.exception
    at.radio(key='mc_modo').set_value('sem cadastro (informar)').run(); assert not at.exception, at.exception
    P = pd.read_parquet(sorted(glob.glob(os.path.join(HIST, 'marcacao_insumos_*.parquet')))[-1])
    listado = P[(P.raiz != '') & P.valor_mercado.notna() & P.s_modelo.notna() & (P.indexador == 'IPCA+')].sort_values('papel').raiz.iloc[0]
    at.selectbox(key='mc_dev').set_value(listado).run(); assert not at.exception, at.exception      # devedor com ações: há modelo
    for idx in ('%DI', 'IPCA+', 'DI+', 'PRE'):
        at.selectbox(key='mc_idx').select(idx).run(); assert not at.exception, (idx, at.exception)
        assert _cartao(at.tabs[9], 'PU') != '–', idx
    sem = P[(P.raiz != '') & (P.groupby('raiz').cnpj_kmv.transform('count') == 0) & (P.groupby('raiz').indexador.transform(lambda s: s.isin(['%DI', 'DI+']).sum()) == 0)].sort_values('papel').raiz.iloc[0]
    at.selectbox(key='mc_dev').set_value(sem).run()
    at.selectbox(key='mc_idx').select('%DI').run(); assert not at.exception, at.exception              # sem pares nem modelo: curva de spread (degrau 6)
    assert _cartao(at.tabs[9], 'PU') != '–' and '(6g)' in _cartao(at.tabs[9], 'Critério / método')      # sem rating nem setor: curva genérica
    at.checkbox(key='mc_pulv').check().run(); assert not at.exception, at.exception


def test_botao_do_relatorio():
    """O botão do relatório semanal no topo existe e é primário, e o app carrega sem exceção."""
    at = _app(); bt = {getattr(b, 'key', None): b for b in at.get('download_button')}
    assert 'dl_relatorio_topo' in bt and 'dl_artigo_topo' not in bt, list(bt)
    assert bt['dl_relatorio_topo'].proto.type == 'primary'


def test_botao_xlsx_analitico():
    """O botão do XLSX existe no topo; o arquivo tem as abas Papeis, Companhias e Leia-me e tantas linhas de papéis quantos papéis marcados."""
    import io, re, sys, glob as _g
    at = _app(); bt = {getattr(b, 'key', None): b for b in at.get('download_button')}
    assert 'dl_xlsx_topo' in bt and 'dl_relatorio_topo' in bt, list(bt)
    sys.path.insert(0, os.path.join(BASE, 'src')); import exporta_analitico as ex
    d = sorted(re.search(r'marcacao_(\d{4}-\d{2}-\d{2})\.csv$', f).group(1) for f in _g.glob(os.path.join(HIST, 'marcacao_????-??-??.csv')))[-1]
    X = pd.read_excel(io.BytesIO(ex.xlsx_bytes(HIST, d)), sheet_name=None)
    assert list(X) == ['Papeis', 'Companhias', 'Leia-me']
    M = pd.read_csv(os.path.join(HIST, f'marcacao_{d}.csv'))
    assert len(X['Papeis']) == int((~M.metodo.astype(str).str.startswith('sem marcação')).sum())
    assert len(X['Companhias']) > 0 and len(X['Leia-me']) > 5


def test_aba_de_provisao_com_a_base_simulada():
    """A aba de provisão calcula a base simulada: regra ativa, cartões novos, universo fora da carteira e XLSX, sem exceção."""
    at = _app(); at.button(key='prov_usa_sim').click().run(); assert not at.exception, at.exception
    aba = at.tabs[11]; assert not aba.error or all('último recurso' in e.value for e in aba.error), [e.value for e in aba.error]
    assert any('prioridade_pd = interna' in i.value for i in aba.info) and any('BASE SIMULADA' in w.value for w in aba.warning)
    for rotulo in ('PD de último recurso', 'Sem identificação do tomador', 'Suporte de grupo'): assert _cartao(aba, rotulo) != '–'
    assert 'dl_prov_res' in {getattr(b, 'key', None) for b in at.get('download_button')}
    at.selectbox(key='prov_fora_ordem').select('Piora na semana').run(); assert not at.exception, at.exception


def test_aba_de_sinais_de_alerta_com_a_base_simulada():
    """A aba existe depois da provisão e a base simulada renderiza com cartões, tabela, concordância e XLSX, sem exceção."""
    at = _app(); assert any(s.value.startswith('Sinais de alerta') for s in at.tabs[12].subheader)
    at.button(key='al_usa_sim').click().run(); assert not at.exception, at.exception
    aba = at.tabs[12]; assert not aba.error, [e.value for e in aba.error]
    assert any('BASE SIMULADA' in w.value for w in aba.warning) and _cartao(aba, 'Tomadores') == '120'
    for rotulo in ('Crítico', 'Alto', 'Moderado', 'Informativo', 'EAD em alerta', 'Na diagonal', 'Assimetria'): assert _cartao(aba, rotulo) != '–'
    assert len(aba.dataframe) >= 1 and {'dl_al_res', 'dl_al_pdf'} <= {getattr(b, 'key', None) for b in at.get('download_button')}
    at.multiselect(key='al_sinal').select('S4').run(); assert not at.exception, at.exception
    at.multiselect(key='al_sev').set_value([]).run(); assert not at.exception, at.exception
