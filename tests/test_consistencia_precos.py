"""Regressão do motor de preço sobre um dia congelado (11/12/2026; tests/data/): nenhuma mudança no motor passa sem cumprir as metas."""
import os, sys
import numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from aplicacoes import consistencia as cons, curvas as cv, debentures as db, juros, preco, titulos

DADOS = os.path.join(os.path.dirname(__file__), 'data', 'consistencia_2026-12-11')
REF = pd.Timestamp('2026-12-11')
def _le(nome): return open(os.path.join(DADOS, nome), encoding='latin-1').read()
def _serie(nome): return pd.read_csv(os.path.join(DADOS, nome), parse_dates=['data']).set_index('data').valor

@pytest.fixture(scope='module')
def dia():
    pre, ipca_ = juros.le_ettj(_le('ettj.csv'))
    vna = titulos.le_vna(_le('vna.txt'), REF)
    return dict(taxas=db.le_anbima(_le('debentures.txt')), curva=juros.curva_de_params(pre, ipca_, REF), vna=vna, var_ipca=float(vna.indice[vna.titulo == 'NTN-B'].iloc[0]) / 100,
                snd=db.le_snd(_le('snd.txt')), agenda=db.le_agenda(_le('agenda.txt')), cdi=_serie('cdi.csv'), ipca=_serie('ipca.csv'))

@pytest.fixture(scope='module')
def reprecificado(dia): return cons.reprecifica(dia, dia['snd'], dia['agenda'], REF, dia['cdi'], dia['ipca'])

def test_titulos_publicos_pu_identico(dia):
    T = titulos.le_taxas(_le('titulos.txt'))
    R = titulos.confere(T, dia['vna'], dia['curva'])
    assert len(R) >= 10 and set(R.titulo) == set(titulos.TITULOS)
    assert (R.erro_pu.abs() < 5e-7).all() and R.erro_bp.max() <= cons.META_TITULOS      # PU idêntico na 6ª casa

def test_vna_da_lft_e_a_selic_do_dia(dia):
    """VNA da LFT de 14/12 = VNA de 11/12 × (1 + Selic)^(1/252): a fonte publicada é a Selic acumulada."""
    v = dia['vna'].set_index('titulo').vna['LFT']
    assert v * 1.1365 ** (1 / 252) == pytest.approx(20500.706813, abs=2e-5)

@pytest.mark.parametrize('indexador, minimo', [('DI+', 20), ('%DI', 3), ('IPCA+', 20), ('PRE', 20)])
def test_meta_das_debentures(reprecificado, indexador, minimo):
    x = reprecificado[(reprecificado.indexador == indexador) & (reprecificado.evento == '')]
    assert len(x) >= minimo
    e = x.erro_bp.abs()
    assert e.median() <= cons.META_DEB[0] and e.quantile(.9) <= cons.META_DEB[1], x.sort_values('erro_bp').to_string()

def test_juro_corrido_proprio_confere_com_o_pu_par(reprecificado):
    """Sem usar o PU par: a mediana do erro do juro corrido sobre o VNA do SND fica abaixo de 0,1 bp."""
    assert reprecificado.erro_par_bp.abs().median() < 0.1 and (reprecificado.vna_fonte == 'SND').mean() > 0.85

def test_fator_di_arredondado_e_sem_feriado(dia):
    cdi = dia['cdi']; f = preco.fator_di(cdi, pd.Timestamp('2026-10-09'), '2026-10-14')
    tdi = round(1.1365 ** (1 / 252) - 1, 8)
    assert f == pytest.approx(round((1 + tdi) ** 2, 8))      # 09 e 13/10; 12/10 é feriado
    assert preco.fator_di(cons.cdi_com_feriados(cdi), pd.Timestamp('2026-10-09'), '2026-10-14') == f      # mesmo que a série traga o feriado preenchido

def test_antes_e_depois(dia):
    E = cons.escada(dia, dia['snd'], dia['agenda'], REF, dia['cdi'], dia['ipca']); t = E[E.indexador == 'todos'].set_index('passo')
    assert t.p90_bp.iloc[-1] < t.p90_bp.iloc[0] and len(t) == len(cons.PASSOS)

def test_flat_forward_passa_pelos_vertices(dia):
    c = dia['curva']; f = juros.flat_forward(c); T = np.array([126, 252, 504, 1260]) / 252
    assert np.allclose(f.pre(T), c.pre(T)) and np.allclose(f.ipca(T), c.ipca(T))
    meio = np.log1p(f.pre(1.25)) * 1.25; assert meio == pytest.approx((np.log1p(c.pre(1.0)) * 1.0 + np.log1p(c.pre(1.5)) * 1.5) / 2)

def test_semaforos():
    assert cons.semaforo_deb(0.5, 2.0) == 'verde' and cons.semaforo_deb(1.5, 5.0) == 'amarelo' and cons.semaforo_deb(3.0, 2.0) == 'vermelho'
    assert cons.zona(0.9, 0.05) == 'verde' and cons.zona(0.75, 0.05) == 'amarelo' and cons.zona(0.9, 0.2) == 'vermelho'

def test_backtest_por_emissor_e_comparaveis():
    u = pd.DataFrame(dict(raiz=['a', 'a', 'a', 'b', 'c'], grupo='DI', duration_anos=[1.0, 2.0, 3.0, 2.0, 2.0], spread_bps=[100.0, 999.0, 300.0, 150.0, 250.0], setor='x', grau='G3'))
    e = cons.por_emissor(u); c = cons.por_comparaveis(u)
    assert e[1] == pytest.approx(200.0) and np.isnan(e[3])          # o próprio papel fica escondido
    assert c[1] == pytest.approx(200.0) and c[3] == pytest.approx(np.median([100, 999, 300, 250]))

def test_suporte_so_para_quem_nao_tem_kmv():
    E = pd.DataFrame(dict(cnpj=['11.111.111/0001-11', '22.222.222/0001-22'], empresa=['ctl', 'listada'], ticker=['A', 'B'], setor='x', EDF=[0.001, 0.02], V=[300.0, 200.0], DP=100.0,
                          mu=[0.14, 0.14], sigma=[0.25, 0.25], grau=['G2', 'G6'], grau_edf=['G2', 'G6'], em_default=False))
    G = pd.DataFrame(dict(cnpj_emissor=['22222222000122'], cnpj_controlador=['11111111000111'], suporte=['forte'], fonte=['regra (FRE): x'], emissor=['listada']))
    assert cv.efetivos(E, G).suporte.tolist() == ['nenhum', 'nenhum'] and cv.efetivos(E, G, listados=True).suporte.tolist() == ['nenhum', 'forte']
    assert cv.efetivos(E, G.assign(fonte='decisão manual')).suporte.tolist() == ['nenhum', 'forte']      # grupos.csv

@pytest.mark.parametrize('papel, fonte', [('ENMTG8', 'PU par ANBIMA'), ('ITPE13', 'SND')])
def test_casos_que_erravam(reprecificado, papel, fonte):
    """ENMTG8: VNA do SND sem a correção do IPCA; ITPE13: juros da carência a incorporar."""
    x = reprecificado.set_index('papel').loc[papel]
    assert abs(x.erro_bp) <= 1 and x.vna_fonte == fonte
