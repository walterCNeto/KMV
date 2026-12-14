"""Curvas de crédito (src/aplicacoes): ancoragem, monotonicidade, Q >= P, spread x hazard (e cap. 10 do curso), conversões de spread e casamento por CNPJ."""
import os, sys
import numpy as np, pandas as pd, pytest
from scipy.linalg import expm
from scipy.stats import norm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from aplicacoes import calibra_spread as cal, curvas as cv, debentures as db, juros
import literatura as lt

R_CC = 0.128
T = cv.VERTICES

def _emissores():
    """Do muito seguro (DD alto) ao V < DP, com deriva positiva e negativa de (μ − σ²/2)."""
    E = pd.DataFrame(dict(cnpj=['11.111.111/0001-11', '22.222.222/0001-22', '33.333.333/0001-33', '44.444.444/0001-44', '55.555.555/0001-55'], empresa=list('ABCDE'), ticker=list('ABCDE'),
                          setor='x', EDF=[0.0006, 0.004, 0.02, 0.09, 0.18], V=[1000, 300, 150, 110, 80], DP=100.0, mu=[0.135, 0.14, 0.15, 0.145, 0.14], sigma=[0.15, 0.25, 0.35, 0.60, 0.30]))
    E['grau'] = ['G1', 'G3', 'G7', 'G9', 'G9']; E['em_default'] = False
    return E

def _grid(): return np.unique(np.concatenate([T, np.linspace(0.02, 12, 300)]))

def test_ancoragem_merton():
    E = _emissores(); z = cv.z_p(E, 1.0)[0][:, 0]
    assert np.allclose(norm.cdf(z), E.EDF, rtol=1e-10)

def test_ancoragem_k_sobre_raiz_de_T():
    """Sem os ajustes de monotonia, CPD_P(T) = N(N⁻¹(CPD_M(T)) + k/√T), com k = N⁻¹(EDF) − N⁻¹(CPD_M(1))."""
    E = _emissores().iloc[[2]]; t = np.array([1.0, 2.0])
    k = norm.ppf(E.EDF.values[0]) - norm.ppf(cv.cpd_merton_bruta(E, 1.0)[0, 0])
    z, _, plato = cv.z_p(E, t)
    assert not plato.any() and np.allclose(z[0], norm.ppf(cv.cpd_merton_bruta(E, t)[0]) + k / np.sqrt(t))

def test_monotonia_e_ordem():
    E = _emissores(); g = _grid(); P = norm.cdf(cv.z_p(E, g)[0])
    assert (np.diff(P, axis=1) >= -1e-12).all()
    assert np.all(np.diff(P[:, g.tolist().index(5.0)][:4]) > 0)      # ordem da EDF mantida no prazo longo

def test_curta_invertida_vira_hazard_constante():
    """a' = −N⁻¹(EDF) − b menor que b (EDF alta e deriva alta): a fórmula passaria, antes de 1 ano, do valor de 1 ano; usa-se 1 − (1 − EDF)^T e CPD(1) continua = EDF."""
    E = _emissores().iloc[[4]].assign(sigma=0.20, mu=0.14); t = np.array([0.25, 0.5, 1.0, 5.0])
    z, curta, _ = cv.z_p(E, t); P = norm.cdf(z[0])
    assert list(curta[0]) == [True, True, False, False] and np.allclose(P[:3], 1 - (1 - 0.18) ** t[:3]) and (np.diff(P) >= -1e-12).all()

def test_ancoragem_migracao():
    G = np.array([[-0.30, 0.25, 0.05, 0.0], [0.10, -0.35, 0.22, 0.03], [0.02, 0.20, -0.37, 0.15], [0, 0, 0, 0]], float)
    alvo = [0.0005, 0.02, 0.10]; Gs = cv.gerador_ancorado(G, alvo)
    assert np.allclose(expm(Gs)[:3, -1], alvo, rtol=1e-6) and (Gs - np.diag(np.diag(Gs)) >= 0).all() and np.allclose(Gs.sum(axis=1), 0)
    M = cv.cpd_migracao(Gs, ['A', 'B', 'C', 'D'], ['A', 'C', 'D'], T)
    assert M[0, list(T).index(1)] == pytest.approx(0.0005, rel=1e-6) and (M[2] == 1).all() and (np.diff(M, axis=1) >= -1e-12).all()

def test_estrutura_q_maior_que_p():
    E = _emissores(); G = np.diag([-0.1] * 9 + [0.0]); G[:9, 9] = 0.1
    rot = [f'G{i}' for i in range(1, 10)] + ['D']
    S = cv.estrutura(E, G, rot, R_CC, 0.8, cv.carrega_lgd())
    assert len(S) == len(E) * len(T) and (S.cpd_q >= S.cpd_p_merton - 1e-12).all()
    assert (S.spread_subordinada >= S.spread_quirografaria).all() and (S.spread_quirografaria >= S.spread_garantia_real).all()
    Q0 = cv.estrutura(E, G, rot, R_CC, 0.0, cv.carrega_lgd()); assert np.allclose(Q0.cpd_q, Q0.cpd_p_merton)

def test_spread_recupera_hazard_e_bate_com_cap10():
    h, lgd, r = 0.02, 0.70, 0.12
    q = -np.expm1(-h * T); s = cv.spread(q, lgd, T)
    assert np.allclose(cv.hazard_do_spread(s, lgd, T), h)
    for t in (1.0, 3.0, 5.0):
        par = lt.spread_cds(t, [t], [h], r, 1 - lgd)
        assert lt.hazard_de_cds([t], [par], r, 1 - lgd).hazards[0] == pytest.approx(h, rel=1e-8)      # cap. 10: spread -> hazard
        assert par == pytest.approx(cv.spread(-np.expm1(-h * t), lgd, t), rel=0.05)                    # fórmula direta ~ CDS par
    assert cv.spread_cds(5.0, T, q, r, lgd) == pytest.approx(lt.spread_cds(5.0, [5.0], [h], r, 1 - lgd), rel=1e-10)

def _curva(): return juros.Curva(lambda t: 0.14, lambda t: 0.07, 'teste')

def test_conversao_spreads():
    c = _curva()
    assert db.spread_credito('DI+', 1.6, 2.0, c) == pytest.approx(0.016)
    assert db.spread_credito('%DI', 100.0, 2.0, c) == pytest.approx(0.0, abs=1e-12)
    d = 1.14 ** (1 / 252) - 1
    assert db.spread_credito('%DI', 110.0, 2.0, c) == pytest.approx((1 + 1.1 * d) ** 252 / 1.14 - 1)
    assert db.spread_credito('IPCA+', 8.0, 2.0, c) == pytest.approx(1.08 / 1.07 - 1)
    assert db.spread_credito('PRE', 15.0, 2.0, c) == pytest.approx(1.15 / 1.14 - 1)
    assert np.isnan(db.spread_credito('outro', 5.0, 2.0, c)) and np.isnan(db.spread_credito('DI+', np.nan, 2.0, c))

def test_leitura_indexador_e_numero():
    assert [db.indexador(x) for x in ('DI + 1,6%', '105,3% do DI', 'IPCA + 6,8%', 'PREFIXADO 13,7%', 'IGP-M')] == ['DI+', '%DI', 'IPCA+', 'PRE', 'outro']
    assert db.numero('1.040,57') == pytest.approx(1040.57) and db.numero('-0,35') == -0.35 and np.isnan(db.numero('--')) and np.isnan(db.numero('N/D'))

def test_svensson_reproduz_anbima():
    pre = (0.13414231379587, 3.3621427350288e-03, -1.66359957206477e-02, 0.047961669290859, 1.0092116749269, 0.232469370827531)
    assert juros.svensson(pre, 1.0) == pytest.approx(0.136629, abs=1e-6) and juros.svensson(pre, 5.0) == pytest.approx(0.144993, abs=1e-6)

def test_casamento_por_raiz_de_cnpj():
    E = _emissores()
    taxas = pd.DataFrame(dict(papel=['AAA11', 'BBB11', 'CCC11'], nome=['a', 'b', 'c'], vencimento='', indice='DI + 2%', indexador='DI+', taxa_indicativa=2.0, duration_anos=2.0))
    snd = pd.DataFrame(dict(papel=['AAA11', 'BBB11'], emissor=['A filial', 'Outra'], cnpj_emissor=['11111111000999', '99999999000199'], especie=['quirografaria', 'garantia_real'], incentivada=[False, True]))
    d = db.monta(taxas, snd, _curva(), E).set_index('papel')
    assert d.cnpj_kmv['AAA11'] == '11.111.111/0001-11' and pd.isna(d.cnpj_kmv['BBB11']) and pd.isna(d.cnpj_kmv['CCC11'])      # CCC11 sem SND: sem CNPJ, não casa
    assert d.spread_mercado['AAA11'] == pytest.approx(0.02) and bool(d.incentivada['BBB11'])

def test_calibragem_recupera_kappa():
    E = _emissores(); lgd = cv.carrega_lgd(); n = 24
    d = pd.DataFrame(dict(cnpj_kmv=E.cnpj.values[np.arange(n) % 3 + 1], duration_anos=np.linspace(0.5, 6, n), especie='quirografaria', incentivada=False, em_default=False))
    d['grau'] = E.set_index('cnpj').grau.loc[d.cnpj_kmv].values
    d['spread_mercado'] = cal.spread_modelo(d, E, R_CC, 0.9, lgd)
    d.loc[0, ['incentivada', 'spread_mercado']] = [True, 1.0]      # incentivada fica fora
    C = cal.estima(d, E, R_CC, lgd)
    assert C['kappa'] == pytest.approx(0.9, abs=1e-5) and C['erro_log'] < 1e-5 and C['n_papeis'] == n - 1
    assert all(v['kappa'] == pytest.approx(0.9, abs=1e-4) for v in C['kappa_por_grau'].values())
