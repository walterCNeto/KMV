"""Matrizes de PD por escore: contagens conhecidas, intervalo de Wilson, AUC e default em 12 meses."""
import math, os, sys
import numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import matrizes as mz, listagem as lg, escores as es

def _get(M, escore, tipo, linha, coluna, metrica):
    x = M[(M.escore == escore) & (M.tipo_matriz == tipo) & (M.linha == linha) & (M.coluna == coluna) & (M.metrica == metrica)]
    assert len(x) == 1, (escore, tipo, linha, coluna, metrica, len(x)); return x.iloc[0]

def test_wilson():
    lo, hi = mz.wilson(5, 10); assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    lo, hi = mz.wilson(0, 10); assert lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(3.841459 / 13.841459, abs=1e-5)  # z²/(n+z²)
    lo, hi = mz.wilson(10, 10); assert hi == pytest.approx(1.0, abs=1e-12) and lo == pytest.approx(10 / 13.841459, abs=1e-5)
    lo, hi = mz.wilson(50, 100); assert (lo, hi) == (pytest.approx(0.4038, abs=1e-4), pytest.approx(0.5962, abs=1e-4))
    assert all(math.isnan(x) for x in mz.wilson(0, 0))

def test_auc_conhecida():
    assert mz.auc([1, 1, 0, 0], [0.9, 0.4, 0.5, 0.1]) == pytest.approx(0.75)  # 3 dos 4 pares default × não default bem ordenados
    assert mz.auc([1, 0], [1, 1]) == pytest.approx(0.5)  # empate vale 1/2
    assert mz.auc([1, 1, 0, 0], [3, 4, 1, 2]) == pytest.approx(1.0) and mz.auc([1, 1, 0, 0], [1, 2, 3, 4]) == pytest.approx(0.0)
    assert math.isnan(mz.auc([0, 0, 0], [1, 2, 3])) and mz.auc([1, 0, 0], [np.nan, 1, 2]) != mz.auc([1, 0, 0], [3, 1, 2])  # NaN descartado
    assert math.isnan(mz.auc([1, 0, 0], [np.nan, 1, 2]))

def test_default_em_12_meses():
    D = pd.DataFrame(dict(cnpj=['A', 'A', 'B'], data=pd.to_datetime(['2021-03-01', '2019-01-01', '2021-03-02'])))
    y = mz.default_em_12m(['A', 'A', 'B', 'C'], ['2020-03-01', '2020-03-02', '2020-03-01', '2020-03-01'], D)
    assert list(y) == [True, True, False, False]  # 01/03/2021 está dentro de 12 meses de 01/03/2020 (inclusive); 02/03/2021 está fora; default anterior ao balanço não conta
    assert mz.default_em_12m(['A'], ['2021-03-01'], D)[0] == False  # o default na própria data do recebimento não conta (só depois)

def _corte():
    # zona 'distress' do Z″ com 12 companhias: PD_RN em cada faixa 2, 3, 4, 2, 1; zona 'segura' com 3
    pd_rn = [0.0005] * 2 + [0.005] * 3 + [0.03] * 4 + [0.1] * 2 + [0.5]
    C = pd.DataFrame(dict(cnpj=[str(i) for i in range(15)], financeira=False, zona_altman_zll=['distress'] * 12 + ['segura'] * 3, PD_RN=pd_rn + [0.001, 0.002, 0.003]))
    C['PD_RW'] = C.PD_RN * 2; C['DD'] = -C.PD_RN; C['altman_zll'] = -C.PD_RN * 10  # score cai quando a PD sobe: Spearman entre score e DD = +1
    return C

def test_matriz_de_concordancia_com_contagem_conhecida():
    L = mz.Longo(); mz.matriz_concordancia(L, _corte(), 'altman_zll'); M = L.df()
    for faixa, k in zip(['< 0,1%', '0,1–1%', '1–5%', '5–20%', '> 20%'], [2, 3, 4, 2, 1]):
        assert _get(M, 'altman_zll', 'b_concordancia', 'distress', faixa, 'n').valor == k
        assert _get(M, 'altman_zll', 'b_concordancia', 'distress', faixa, 'pct_linha').valor == pytest.approx(k / 12)
    assert _get(M, 'altman_zll', 'b_concordancia', 'distress', '1–5%', 'n').aviso == ''
    assert _get(M, 'altman_zll', 'b_concordancia', 'segura', '< 0,1%', 'n').aviso == 'n<10'
    assert _get(M, 'altman_zll', 'b_concordancia', 'segura', '0,1–1%', 'n').valor == 3 and _get(M, 'altman_zll', 'b_concordancia', 'segura', '0,1–1%', 'n').n_obs == 3
    assert _get(M, 'altman_zll', 'b_spearman', 'altman_zll × DD', '', 'rho').valor == pytest.approx(1.0)

def test_matriz_corte_por_zona():
    C = _corte(); C.loc[C.zona_altman_zll == 'distress', 'PD_RN'] = np.linspace(0.01, 0.12, 12); C['PD_RW'] = C.PD_RN * 2
    L = mz.Longo(); mz.matriz_corte_zona(L, C, 'altman_zll'); M = L.df()
    assert _get(M, 'altman_zll', 'a_corte_zona', 'distress', '', 'n').valor == 12
    assert _get(M, 'altman_zll', 'a_corte_zona', 'distress', 'PD_RN', 'media').valor == pytest.approx(0.065)
    assert _get(M, 'altman_zll', 'a_corte_zona', 'distress', 'PD_RN', 'mediana').valor == pytest.approx(0.065)
    assert _get(M, 'altman_zll', 'a_corte_zona', 'distress', 'PD_RN', 'p25').valor == pytest.approx(np.quantile(np.linspace(0.01, 0.12, 12), .25))
    assert _get(M, 'altman_zll', 'a_corte_zona', 'distress', 'PD_RW', 'media').valor == pytest.approx(0.13)  # PD_RW = 2 × PD_RN
    assert _get(M, 'altman_zll', 'a_corte_zona', 'segura', '', 'n').aviso == 'n<10'

def test_taxa_observada_do_painel_com_wilson():
    # zona distress: 40 balanços, 6 com default em 12 meses; zona segura: 20 balanços, nenhum
    P = pd.DataFrame(dict(zona_altman_zll=['distress'] * 40 + ['segura'] * 20)); y = np.array([True] * 6 + [False] * 34 + [False] * 20)
    L = mz.Longo(); res = mz.matriz_painel(L, P, 'altman_zll', y); M = L.df()
    assert res['distress'] == (40, 6) and res['Total'] == (60, 6)
    assert _get(M, 'altman_zll', 'c_painel_taxa', 'distress', '', 'taxa').valor == pytest.approx(0.15)
    lo, hi = mz.wilson(6, 40)
    assert _get(M, 'altman_zll', 'c_painel_taxa', 'distress', '', 'wilson_inf').valor == pytest.approx(lo) and _get(M, 'altman_zll', 'c_painel_taxa', 'distress', '', 'wilson_sup').valor == pytest.approx(hi)
    assert _get(M, 'altman_zll', 'c_painel_taxa', 'segura', '', 'taxa').valor == 0 and _get(M, 'altman_zll', 'c_painel_taxa', 'segura', '', 'wilson_inf').valor == pytest.approx(0, abs=1e-12)
    assert _get(M, 'altman_zll', 'c_painel_taxa', 'segura', '', 'n_balancos').aviso == ''  # 20 ≥ 10

def test_constroi_painel_so_com_janela_completa_e_listadas():
    zonas = {f'zona_{k}': 'distress' for k in es.SCORES if k not in ('springate', 'zmijewski', 'kanitz', 'z_estab')}
    zonas.update(zona_springate='insolvente', zona_zmijewski='insolvente', zona_kanitz='insolvente', zona_z_estab='< 0')
    valores = {k: 1.0 for k in es.SCORES} | {'z_estab_roa_trim': 1.0}
    P = pd.DataFrame(dict(cnpj=['E1'] * 10 + [f'F{i}' for i in range(20)], dt_receb=['2020-03-01'] * 10 + ['2020-03-01'] * 10 + ['2026-06-01'] * 10, financeira=False, **zonas, **valores))
    P['listada'] = [True] * 10 + [False] * 10 + [True] * 10
    D = pd.DataFrame(dict(cnpj=['E1'], data=pd.to_datetime(['2020-09-01'])))
    C = pd.DataFrame(dict(cnpj=['E1', 'X'], financeira=False, PD_RN=[0.5, 0.01], PD_RW=[0.6, 0.02], DD=[0.1, 2.0], **{c: [v, v] for c, v in {**zonas, **valores}.items()}))
    M = mz.constroi(P, C, D, [True, False], '2026-12-08', P.listada.values)
    r = lambda m: _get(M, 'altman_zll', 'c_painel_taxa', 'distress', '', m).valor
    assert r('n_balancos') == 10 and r('n_defaults') == 10  # fora: não listadas e balanço de 2026-06 (sem janela de 12 meses completa)
    assert _get(M, 'altman_zll', 'd_auc', 'painel', '', 'n_defaults').valor == 10
    assert _get(M, 'PD_RN', 'd_auc', 'corte', '', 'auc').valor == pytest.approx(1.0)  # o caso de referência tem a maior PD_RN

def test_listagem_por_data():
    F = pd.DataFrame(dict(cnpj=['A', 'A', 'B', 'C'], ticker=['AAAA3', 'AAAA3', 'BBBB3', 'CCCC3'], referencia=['2012-05-01', '2016-05-01', '2012-05-01', '2020-05-01'],
                          inicio=['2005-01-01', '2005-01-01', '2008-01-01', '2019-01-01'], fim=[None, '2016-12-31', None, None]))
    I = lg.intervalos(F)
    ok = lg.listada_em(['A', 'A', 'B', 'B', 'C', 'C'], ['2010-01-01', '2017-06-01', '2012-12-01', '2014-01-01', '2018-01-01', '2020-12-31'], I)
    # A: até 31/12/2016; B: sem fim declarado e última FCA em 2012: vale até 1 ano depois; C: começa em 2019
    assert list(ok) == [True, False, True, False, False, True]
    canc = pd.Series({'A': '2009-01-01'}); assert lg.listada_em(['A'], ['2010-01-01'], I, canc)[0] == False
