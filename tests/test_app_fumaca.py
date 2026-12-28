"""Teste de fumaça do app (o que o Streamlit Cloud roda): rodada de 22/12 comparada com 04/12, busca vazia, com acento e sem resultado, cada aba, e os filtros próprios das abas esvaziados."""
import glob, os, pytest
from streamlit.testing.v1 import AppTest

BASE = os.path.join(os.path.dirname(__file__), '..')
HIST = os.path.join(BASE, 'saida', 'historico')
DATA, COMP = '2026-12-22', '2026-12-04'
ABAS = ['Visão geral', 'Tabela', 'Empresa', 'Ranking', 'Consistência', 'Tratamento de preços e exclusões', 'Eventos de crédito', 'Escores e matrizes', 'Curvas de crédito', 'Instrumentos',
        'Consistência de preços', 'Provisão (4.966)', 'Sinais de alerta']
pytestmark = [pytest.mark.lento, pytest.mark.skipif(not all(os.path.exists(os.path.join(HIST, f'resultado_{d}.csv')) for d in (DATA, COMP)), reason='sem o histórico de 22/12 e 04/12')]

def _ok(at, passo):
    assert not at.exception, (passo, [e.value for e in at.exception])
    for nome, aba in zip(ABAS, at.tabs):
        erros = [e.value for e in aba.error if 'último recurso' not in e.value]
        assert not erros, (passo, nome, erros)

def _app(busca=''):
    at = AppTest.from_file(os.path.join(BASE, 'app.py'), default_timeout=300); at.run()
    at.sidebar.selectbox(key='data').select(DATA).run(); at.sidebar.selectbox(key='comp').select(COMP).run()
    if busca: at.sidebar.text_input(key='busca').input(busca).run()
    _ok(at, f'busca {busca!r}'); assert [t.label for t in at.tabs] == ABAS
    return at

def _infos(aba): return ' | '.join(i.value for i in aba.info)

def _empresas(aba): return ' | '.join(aba.dataframe[0].value.iloc[:, 0].astype(str))

@pytest.mark.parametrize('busca', ['', 'petróleo', 'petroleo', 'PETRÓLEO', 'zzzz'])
def test_busca_em_cada_aba(busca):
    at = _app(busca)
    for i, nome in enumerate(ABAS):
        assert len(at.tabs[i].subheader) + len(at.tabs[i].markdown) + len(at.tabs[i].info) + len(at.tabs[i].dataframe) > 0, (busca, nome)
    geral, tabela, ranking = at.tabs[0], at.tabs[1], at.tabs[3]
    if busca == 'zzzz':
        for aba in (geral, tabela, ranking): assert 'busca «zzzz»' in _infos(aba)
        assert not tabela.dataframe and not ranking.dataframe and not geral.get('plotly_chart')
    else:
        assert tabela.dataframe and ranking.dataframe
        if busca: assert 'PETROBRAS' in _empresas(tabela)

def test_filtros_das_abas_esvaziados():
    at = _app()
    at.text_input(key='ev_emp').input('zzzz').run(); _ok(at, 'eventos'); assert 'Nenhum evento' in _infos(at.tabs[6])
    at.multiselect(key='esc_zona').select('distress').run()
    for setor in at.multiselect(key='esc_setor').options[:6]:      # um setor de cada vez: passa por combinações sem companhia e sem divergência
        at.multiselect(key='esc_setor').set_value([setor]).run(); _ok(at, f'escores {setor}')
    at.selectbox(key='esc_diverg').select('Todas').run(); _ok(at, 'divergências')
    for suporte in at.multiselect(key='gap_suporte').options:
        at.multiselect(key='gap_suporte').set_value([suporte]).run(); at.multiselect(key='gap_grau').set_value(at.multiselect(key='gap_grau').options[:1]).run(); _ok(at, f'curvas {suporte}')
    at.multiselect(key='cc_grau').set_value(at.multiselect(key='cc_grau').options[:1]).run(); at.multiselect(key='cc_setor').set_value(at.multiselect(key='cc_setor').options[:1]).run(); _ok(at, 'rico e barato')
    for livro in at.multiselect(key='in_livro').options:
        for tipo in at.multiselect(key='in_tipo').options:
            at.multiselect(key='in_tipo').set_value([tipo]); at.multiselect(key='in_livro').set_value([livro]).run(); _ok(at, f'instrumentos {tipo} {livro}')
    for k in ('bt_corte', 'bt_amostra', 'pla_corte', 'pla_metodo', 'pla_amostra', 'bh_classe', 'bh_corte', 'bh_amostra'):
        at.selectbox(key=k).select(at.selectbox(key=k).options[-1]).run(); _ok(at, k)

def test_provisao_e_sinais_com_filtro_vazio():
    at = _app('zzzz')
    at.button(key='prov_usa_sim').click().run(); _ok(at, 'provisão simulada')
    at.multiselect(key='prov_est').set_value([]).run(); _ok(at, 'sem estágio'); assert 'estágios escolhidos' in _infos(at.tabs[11])
    at.button(key='al_usa_sim').click().run(); _ok(at, 'sinais simulados')
    at.multiselect(key='al_sev').set_value([]).run(); _ok(at, 'sem severidade'); assert 'Nenhum alerta' in _infos(at.tabs[12])
