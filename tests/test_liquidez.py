"""Liquidez em três estados: normal, preco_defasado e sem cotação (com a última EDF válida congelada); cobertura baixa só marca."""
import os, sys
import numpy as np, pandas as pd, pytest
BASE = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(BASE, 'src')); sys.path.insert(0, os.path.join(BASE, 'tools'))
import cobertura, kmv_nucleo as nuc, qualidade as q
from alertas import layout, sinais

PAR = dict(pregoes_sem_negocio=10, pregoes_sem_cotacao=60, validade_edf_meses=12, janela_liquidez=252, cobertura_min=0.60)
CAL = pd.bdate_range('2025-01-02', periods=260).values

def test_parametros_vem_do_csv():
    assert nuc.le_liquidez() == PAR

def test_tres_estados_nas_fronteiras():
    estado = lambda k: nuc.estado_liquidez(nuc.pregoes_parados(CAL[:len(CAL) - k], CAL), PAR)
    assert [estado(k) for k in (0, 10, 11, 60, 61)] == ['normal', 'normal', 'preco_defasado', 'preco_defasado', 'sem cotação']
    assert nuc.pregoes_parados([], CAL) == len(CAL)

def test_cobertura_abaixo_do_minimo():
    n = int(np.ceil(0.6 * 252))
    assert nuc.sigma_pouco_confiavel(CAL[-(n - 1):], CAL, PAR) and not nuc.sigma_pouco_confiavel(CAL[-n:], CAL, PAR)

# ------------------------------------------------------------------ EDF congelada
def _rodada(tmp, data, linhas):
    pd.DataFrame(linhas).to_csv(tmp / f'resultado_{data}.csv', index=False)

def _linha(cnpj, status, EDF=np.nan, **kw):
    return dict(cnpj=cnpj, empresa=cnpj, setor='Alimentos', status=status, EDF=EDF, flags='', **kw)

A, B, C = '00000001000100', '00000002000100', '00000003000100'

def test_congela_a_edf_mais_recente_e_propaga_a_data(tmp_path):
    _rodada(tmp_path, '2025-01-10', [_linha(C, 'analisada', 0.3)])                                  # mais de 12 meses: não vale
    _rodada(tmp_path, '2026-03-02', [_linha(A, 'analisada', 0.1), _linha(B, 'analisada', 0.2)])
    _rodada(tmp_path, '2026-03-03', [_linha(A, 'analisada', 0.15), _linha(B, 'sem cotação', edf_congelada=True, edf_ultima=0.2, data_edf_ultima='2026-03-02')])
    hoje = pd.DataFrame([_linha(A, 'sem cotação'), _linha(B, 'sem cotação'), _linha(C, 'sem cotação'), _linha('4', 'excluída')])
    R = cobertura.congela(hoje, str(tmp_path), '2026-03-04').set_index('cnpj')
    assert (R.edf_ultima[A], R.data_edf_ultima[A]) == (0.15, '2026-03-03') and (R.edf_ultima[B], R.data_edf_ultima[B]) == (0.2, '2026-03-02')
    assert R.edf_congelada.tolist() == [True, True, False, False] and R['flags'][A] == 'edf_congelada' and pd.isna(R.edf_ultima[C])
    assert cobertura.cobertas(R.reset_index()) == {A, B}

def test_protecao_de_rodada_conta_a_edf_congelada():
    R = pd.DataFrame(dict(cnpj=['1', '2', '3'], status=['analisada', 'sem cotação', 'sem cotação'], edf_congelada=[False, True, False], shares_yahoo=[1.0, None, None], fund_nro_acoes=[1.0, None, None]))
    m, razao, qtd = q.avalia_resultado(R, 2, 0.95, 0.9)
    assert m == [] and razao == 1.0 and qtd == 1.0

def test_alertas_usam_a_edf_congelada_com_a_flag(tmp_path):
    _rodada(tmp_path, '2026-12-17', [_linha(A, 'sem cotação', edf_congelada=True, edf_ultima=0.19, data_edf_ultima='2026-12-16', data_ultimo_negocio='2026-08-24', preco_defasado=False)])
    base = sinais.carrega_base(str(tmp_path))
    T = layout.valida(pd.DataFrame([dict(cnpj=A, rating_interno='B1', pd_interna_12m=0.19, ead_total=1e6)]), base.data)[0]
    x = sinais.avalia(T, base, layout.carrega_params())[0].iloc[0]
    assert x.edf == 0.19 and x.severidade != 'não avaliado' and x.flag_mercado == 'edf_congelada (EDF de 16/12/2026; último negócio 24/08/2026)'

# ------------------------------------------------------------------ dados reais (só onde há work/ e o COTAHIST baixado)
D = '2026-12-17'
tem_dados = all(os.path.exists(os.path.join(BASE, *p)) for p in (('work', 'tickers.csv'), ('data', 'cotahist', 'raw', 'COTAHIST_A2026.ZIP'),
                                                               ('saida', 'historico', f'precos_{D}.parquet')))

@pytest.fixture(scope='module')
def rodadas(tmp_path_factory):
    if not tem_dados: pytest.skip('precisa de work/ e data/cotahist/raw/')
    import compara_fontes_precos as c
    tmp = tmp_path_factory.mktemp('kmv'); py = c.precos_yahoo(D); H = c.le_resultado(D); tk = c.tickers_empresa()
    extra = set(tk.ticker[tk.cnpj.isin(H.cnpj[H.motivo_exclusao == 'sem cotação'])])
    pc = c.precos_cotahist(D, set(py.ticker) | extra)[0]
    return {'yahoo': c.roda_motor(D, py, str(tmp / 'y')), 'cotahist': c.roda_motor(D, pc, str(tmp / 'c'))}, tk

def _empresa(rodadas, fonte, ticker):
    R, tk = rodadas; return R[fonte][R[fonte].cnpj == tk.cnpj[tk.ticker == ticker].iloc[0]].iloc[0]

def test_yahoo_mantem_a_edf_de_oibr3_e_fasa3(rodadas):
    for t in ('OIBR3', 'FASA3'):
        x = _empresa(rodadas, 'yahoo', t)
        assert (x.status == 'analisada' and pd.notna(x.EDF)) or (x.edf_congelada and pd.notna(x.edf_ultima)), t

def test_cotahist_sem_cotacao(rodadas):
    for t in ('NEOE3', 'ZAMP3', 'PTNT4', 'FRIO3'):
        x = _empresa(rodadas, 'cotahist', t)
        assert (x.status, x.motivo_exclusao) == ('sem cotação', 'sem cotação') and pd.isna(x.EDF), t
        assert x.edf_congelada == pd.notna(x.edf_ultima), t

def test_cotahist_emae4_analisada_com_preco_defasado(rodadas):
    x = _empresa(rodadas, 'cotahist', 'EMAE4')
    assert x.status == 'analisada' and x.preco_defasado and x.data_ultimo_negocio == '2026-10-23' and 'preco_defasado' in x['flags'] and pd.notna(x.EDF)
