"""Conferência cruzada com o pacote do curso Löffler & Posch (credrisk): onde o KMV tem implementação própria, o resultado deve bater com o do curso na mesma entrada."""
import os, sys
import numpy as np, pandas as pd, pytest
from scipy.stats import binomtest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import edf, kmv_nucleo as nuc, literatura as lt, matrizes as mz, merton, migracao as mg

DATA = os.path.join(os.path.dirname(__file__), 'data')
T1 = pd.read_csv(os.path.join(DATA, 'loffler_posch_cap2_T1.csv')); T4 = pd.read_csv(os.path.join(DATA, 'loffler_posch_cap2_T4.csv'))

def test_merton_kmv_vs_cap2():
    """Mesma entrada (E de T1, barreira e taxa do último dia como escalares, 260 dias): V final e σ_V. O KMV para com |Δσ| < 1e-6 e parte de outro chute; o curso para em 1e-8: tolerância 1e-6 (diferença real ~1e-9)."""
    L, r, sE = float(T1.L.iloc[-1]), float(T1.r.iloc[-1]), np.std(np.diff(np.log(T4.close.values)), ddof=1) * np.sqrt(260)
    V, sV, _ = merton.kmv_iter(T1.E.values, L, sE, r, 1.0, 260); c = lt.merton_iterativo(T1.E.values, L, r, 1.0, 260)
    assert c.convergiu and abs(c.sigma_V - sV) < 1e-6 and np.max(np.abs(c.V / V - 1)) < 1e-6

def test_dd_pd_kmv_vs_cap2():
    dd, p = merton.dd_pd(75602.0864201, 51652.0, 0.2841557535, 0.0453642521, 1.0)
    dd2, p2 = lt.merton_dd_pd(75602.0864201, 51652.0, 0.0453642521, 0.2841557535, 1.0)
    assert dd2 == pytest.approx(dd, abs=1e-12) and p2 == pytest.approx(p, abs=1e-12)

def test_logistica_edf_vs_cap1():
    """edf.logit (Newton, erro-padrão agrupado com correção do Stata) contra cap. 1 (statsmodels, cluster): coeficientes e erros-padrão."""
    rng = np.random.default_rng(1); n = 3000; g = rng.integers(0, 300, n); dd = rng.normal(4, 3, n) + rng.normal(0, 1, 300)[g]
    y = (rng.random(n) < 1 / (1 + np.exp(2.5 + 0.55 * dd))).astype(float)
    f = edf.logit(dd[:, None], y, g); c = lt.logit(pd.DataFrame(dict(DD=dd, y=y, cnpj=g)), ['DD'], 'y', 'cnpj')
    assert np.allclose(f['coef'], c.params.values, atol=1e-6) and np.allclose(f['se'], c.bse.values, rtol=1e-6)

def test_auc_matrizes_vs_cap8():
    rng = np.random.default_rng(2); y = rng.random(2000) < 0.05; s = rng.normal(size=2000) + 1.2 * y; s = np.round(s, 1)   # com empates
    assert mz.auc(y, s) == pytest.approx(lt.auc(s, y.astype(int)), abs=1e-12)

@pytest.mark.parametrize('k,n', [(0, 10), (3, 50), (10, 10), (7, 400), (1, 1000)])
def test_wilson_matrizes(k, n):
    """O cap. 8 não traz intervalo de Wilson; a referência é o scipy (binomtest.proportion_ci). z = 1,959964 no KMV contra 1,959963985 do scipy: tolerância 1e-6."""
    lo, hi = mz.wilson(k, n); ci = binomtest(k, n).proportion_ci(0.95, method='wilson')
    assert lo == pytest.approx(ci.low, abs=1e-6) and hi == pytest.approx(ci.high, abs=1e-6)

# ------------------------------------------------------------------ adaptadores
def test_adaptadores_smoke():
    assert lt.hazard_de_cds([1, 3, 5], [0.01, 0.012, 0.014], 0.03).hazards[0] > 0
    t = lt.tranches_gaussiana(0.02, 0.3); assert len(t) >= 3 and (t.EL.diff().dropna() < 0).all()
    k, R = lt.irb(np.array([0.01, 0.05])); assert (k > 0).all() and (R > 0).all()
    v = lt.validacao(np.array([.01] * 50 + [.1] * 50), np.array([0] * 49 + [1] + [0] * 45 + [1] * 5), grade=['A'] * 50 + ['B'] * 50); assert v['auc'] > 0.5 and len(v['binomial']) == 2
    s = lt.simular_carteira(pd.DataFrame(dict(status='analisada', DP=[100.0] * 20, EDF=[0.02] * 20)), n_simulacoes=2000); assert s.perda_esperada > 0
    r = lt.correlacao_default(np.array([2, 5, 1, 8, 3]), np.array([100] * 5)); assert 0 < r.PD < 1 and 0 < r.RHO < 1

# ------------------------------------------------------------------ escala mestra e migração
def test_escala_mestra():
    e = mg.carrega_escala(); assert len(e) == 7 and list(mg.rotulos(e))[-1] == 'D'
    g = mg.edf_para_grau([0.0005, 0.001, 0.0019, 0.0999, 0.10, 0.18, np.nan], e)
    assert list(g[:6]) == ['G1', 'G2', 'G2', 'G7', 'G7', 'G7'] and g[6] is None
    assert (e.pd_ref > e.edf_min).all() and (e.pd_ref < e.edf_max).all()

def _painel_sintetico():
    rng = np.random.default_rng(3); linhas = []
    for c in range(60):
        for q in pd.period_range('2011Q1', '2016Q4', freq='Q'):
            linhas.append((f'c{c}', q.end_time.normalize(), 'analisada', 2.0 + 3 * (c % 3) + rng.normal(0, .5), float(c < 6 and q.year >= 2015)))
    P = pd.DataFrame(linhas, columns=['cnpj', 'data', 'status', 'DD', 'default_12m'])
    D = pd.DataFrame(dict(cnpj=[f'c{c}' for c in range(6)], data=pd.Timestamp('2015-08-15'))); return P, D

def test_migracao_sintetica():
    P, D = _painel_sintetico(); cal = dict(modelos=dict(A=dict(modelo='A', coef=[-2.57, -0.545], zem_limites=None)))
    R = mg.migracao(P, D, cal=cal); Pc, Ph = R['P1_cohort'], R['P1_hazard']
    for M in (Pc, Ph): assert np.allclose(M.sum(axis=1), 1) and (M.values >= -1e-12).all() and M.loc['D', 'D'] == pytest.approx(1)
    assert R['info']['entram'] == 6
    graus = mg.rotulos(mg.carrega_escala())[:-1]
    for v in mg.VERSOES:
        pa = R['pd_acum'][R['pd_acum'].versao == v]; C = R['comparacao'][R['comparacao'].versao == v].set_index('grau')
        g7 = pa[pa.grau == 'G7']; assert (C.pd_grau >= mg.PD_PISO).all(); assert (g7.pd_cohort.diff().dropna() >= -1e-12).all() and (g7.pd_hazard.diff().dropna() >= -1e-12).all()
        assert (C.pd_grau.diff().dropna() >= -1e-12).all()
        um = pa[pa.horizonte == 1].set_index('grau').loc[graus]
        assert np.allclose(um.pd_cohort, C.pd_grau.loc[graus]) and np.allclose(um.pd_hazard, C.pd_grau.loc[graus])
    assert np.allclose(np.linalg.matrix_power(Pc.values, 5)[:-1, -1], R['versoes']['pontual']['pd_acum'].query('horizonte == 5').set_index('grau').loc[graus, 'pd_cohort_matriz'])

def test_eventos_censura():
    q = list(pd.period_range('2011Q1', '2012Q4', freq='Q').end_time.normalize())
    linhas = ([('vive', d, 'analisada') for d in q] + [('sai', d, 'analisada') for d in q[:3]] + [('buraco', d, 'excluída' if i in (2, 5) else 'analisada') for i, d in enumerate(q)]
              + [('cai', d, 'analisada') for d in q[:4]] + [('antiga', d, 'analisada') for d in q[:2]] + [('depois', d, 'analisada') for d in q] + [('semgrau', d, 'excluída') for d in q[:3]]
              + [('some', d, 'excluída' if i >= 2 else 'analisada') for i, d in enumerate(q[:4])]
              + [('longe', d, 'excluída' if i >= 1 else 'analisada') for i, d in enumerate(q)])
    P = pd.DataFrame(linhas, columns=['cnpj', 'data', 'status']); A = P[P.status == 'analisada'].assign(grau='G1')
    D = pd.DataFrame(dict(cnpj=['cai', 'antiga', 'depois', 'semgrau', 'fora', 'some', 'longe'],
                          data=pd.to_datetime(['2012-02-10', '2012-12-01', '2013-02-01', '2012-01-01', '2012-01-01', '2012-06-30', '2012-04-01'])))
    O, F, info = mg.eventos(P, A, D); b = O[O.cnpj == 'buraco']
    assert list(b.periodo) == [0, 0, 1, 1, 2, 2] and O[O.cnpj == 'vive'].periodo.max() == 0 and len(O[O.cnpj == 'some']) == 2
    assert list(F.cnpj) == ['cai', 'some'] and list(F.periodo) == [0, 0]   # 'some': 2 trimestres sem estimativa, default no 4º trimestre após a última (entra); 'longe': no 5º (fora)
    assert info == dict(companhias_com_default=7, entram=2, fora_apos_ultima_data=1, fora_mais_de_4_trimestres=2, fora_so_grau_depois_do_default=0,
                        fora_listada_sem_estimativa=1, fora_do_painel=1)
    H = mg.historico(O, F, ['G1', 'D']); assert H.ID.nunique() == O.groupby(['cnpj', 'periodo']).ngroups and list(H[H.ID == 'cai#0'].Estado) == [0, 0, 0, 0, 1]

def test_pd_sem_default():
    p, m = mg.pd_sem_default([0, 0, .003], [992, 720, 1000])
    assert p[0] == 0.0005 and p[1] == pytest.approx(1 - 0.5 ** (1 / 720)) and p[2] == .003 and list(m) == ['piso 0,05%', 'Pluto-Tasche 50%', 'PAV']

def test_pav():
    p, K, N = mg.pav([0, 2, 1, 5, 3], [10, 10, 10, 10, 10])
    assert np.allclose(p, [0, .15, .15, .4, .4]) and list(N) == [10, 20, 20, 20, 20]

def test_suaviza():
    A = pd.DataFrame(dict(cnpj='x', data=pd.to_datetime(['2011-03-31', '2011-06-30', '2012-03-31', '2012-06-30']), EDF=[.1, .3, .5, .7]))
    assert np.allclose(mg.suaviza(A), [.1, .2, .4, .6])

def test_merton_series_cap2():
    """Barreira e taxa diárias, como na planilha. Curso × kmv_iter (260 dias): valores do livro. Curso × kmv_nucleo.resolve: a rotina da B3 anualiza por 252, então a comparação é em 252."""
    c = lt.merton_iterativo(T1.E.values, T1.L.values, T1.r.values, 1.0, 260)
    assert c.sigma_V == pytest.approx(0.2841557535, rel=1e-6) and c.V[-1] == pytest.approx(75602.0864201, rel=1e-6)
    S = pd.Series(T1.E.values, index=pd.bdate_range('2000-01-03', periods=len(T1)))
    sE = np.std(np.diff(np.log(S.values)), ddof=1) * np.sqrt(252); out = {}
    V, sV, _, metodo, Vs, _, fb = nuc.resolve(S, sE, T1.L.values, T1.r.values, None, out, [])
    c = lt.merton_iterativo(S.values, T1.L.values, T1.r.values, 1.0, 252)
    assert metodo == 'iterativo' and not fb and abs(c.sigma_V - sV) < 1e-6 and np.max(np.abs(c.V / Vs - 1)) < 1e-6
