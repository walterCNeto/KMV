"""Curvas de crédito (src/aplicacoes): curva híbrida, Merton ancorada, Q >= P, decomposição do spread, spread x hazard (e cap. 10 do curso), conversões de spread, curva curta e casamento por CNPJ."""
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

ROT = [f'G{i}' for i in range(1, 10)] + ['D']

def _gerador():
    """9 graus com PD de 1 ano crescente, ancorado: G1 e G2 quase sem salto direto ao default."""
    G = np.zeros((10, 10))
    for i in range(9):
        if i: G[i, i - 1] = 0.3
        if i < 8: G[i, i + 1] = 0.3
    G[:9, 9] = [0, 0, 1e-4, 3e-4, 1e-3, 2e-3, 5e-3, 2e-2, 0.1]; np.fill_diagonal(G, -G.sum(axis=1))
    return cv.gerador_ancorado(G, [0.0005, 0.001, 0.003, 0.007, 0.012, 0.018, 0.03, 0.09, 0.12])

def test_hibrida_ancorada_na_edf_e_crescente():
    E = _emissores(); Gs = _gerador(); g = np.unique(np.concatenate([[1.0], np.linspace(1 / 252, 30, 400)]))
    P, fator = cv.hibrida(E, Gs, ROT, g)
    assert np.allclose(P[:, g.tolist().index(1.0)], E.EDF, rtol=1e-10) and (fator > 0).all()
    assert (np.diff(P, axis=1) > 0).all() and (P < 1).all()      # PD marginal positiva em todo prazo

def test_hibrida_tem_o_formato_da_migracao():
    E = _emissores(); Gs = _gerador(); t = np.array([0.5, 3.0, 10.0])
    P, fator = cv.hibrida(E, Gs, ROT, t); M = cv.cpd_migracao(Gs, ROT, E.grau, t)
    assert np.allclose(np.log1p(-P), fator[:, None] * np.log1p(-M))

def test_estrutura_q_maior_que_p():
    E = _emissores(); Gs = _gerador(); lgd = cv.carrega_lgd()
    S = cv.estrutura(E, Gs, ROT, R_CC, 0.8, lgd)
    assert len(S) == len(E) * len(T) and (S.cpd_q >= S.cpd_p_hibrida - 1e-12).all()
    assert (S.spread_subordinada >= S.spread_quirografaria).all() and (S.spread_quirografaria >= S.spread_garantia_real).all()
    assert np.allclose(S.spread_quirografaria, lgd['quirografaria'] * S.hazard_q)
    Q0 = cv.estrutura(E, Gs, ROT, R_CC, 0.0, lgd); assert np.allclose(Q0.cpd_q, Q0.cpd_p_hibrida)

def test_spread_recupera_hazard_e_bate_com_cap10():
    h, lgd, r = 0.02, 0.70, 0.12
    q = -np.expm1(-h * T); s = cv.spread(q, lgd, T)
    assert np.allclose(cv.hazard_do_spread(s, lgd), h)
    for t in (1.0, 3.0, 5.0):
        par = lt.spread_cds(t, [t], [h], r, 1 - lgd)
        assert lt.hazard_de_cds([t], [par], r, 1 - lgd).hazards[0] == pytest.approx(h, rel=1e-8)      # cap. 10: spread -> hazard
        assert par == pytest.approx(lgd * h, rel=0.05)                                                 # parcela de crédito ~ CDS par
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

def test_conversao_com_resposta_conhecida():
    """CDI de 14%: 110% do CDI paga (1 + 1,1·((1,14)^(1/252) − 1))^252 − 1 = 15,503% ao ano; sobre 1,14 são 131,852 bps. IPCA+ 8% com curva real de 7%: 93,458 bps."""
    c = _curva()
    assert 1e4 * db.spread_credito('%DI', 110.0, 2.0, c) == pytest.approx(131.852, abs=1e-3)
    assert 1e4 * db.spread_credito('IPCA+', 8.0, 2.0, c) == pytest.approx(93.45794, abs=1e-4)

def test_curva_curta_no_primeiro_vertice(tmp_path):
    """Abaixo de 126 dias úteis a ETTJ devolve a taxa desse vértice."""
    linha = lambda n, v: n + ';' + ';'.join(str(x).replace('.', ',') for x in v)
    (tmp_path / 'ettj_2026-12-10.csv').write_text(linha('PREFIXADOS', (0.13, 0.003, -0.01, 0.04, 1.0, 0.2)) + '\n' + linha('IPCA', (0.07, -0.07, 0.0, 0.0, 1.5, 0.3)) + '\n', encoding='latin-1')
    c = juros.ettj_anbima('2026-12-10', str(tmp_path))
    assert c.ipca(0.02) == pytest.approx(c.ipca(126 / 252)) and c.pre(0.02) == pytest.approx(c.pre(126 / 252)) and c.ipca(1.0) != pytest.approx(c.ipca(0.5))

def test_override_de_emissor(tmp_path):
    E = _emissores(); o = tmp_path / 'o.csv'; o.write_text('papel,cnpj,motivo\nAAA11,22222222000122,teste\n', encoding='utf-8')
    taxas = pd.DataFrame(dict(papel=['AAA11'], nome='a', vencimento='', indice='DI + 2%', indexador='DI+', taxa_indicativa=2.0, duration_anos=2.0))
    snd = pd.DataFrame(dict(papel=['AAA11'], emissor='A', cnpj_emissor='11111111000111', especie='quirografaria', incentivada=False))
    assert db.monta(taxas, snd, _curva(), E, override=str(o)).cnpj_kmv[0] == '22.222.222/0001-22'
    assert db.monta(taxas, snd, _curva(), E, override=None).cnpj_kmv[0] == '11.111.111/0001-11'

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

def _carteira(E, n=60):
    return pd.DataFrame(dict(papel=[f'P{i}' for i in range(n)], cnpj_kmv=E.cnpj.values[np.arange(n) % 3 + 1], duration_anos=np.linspace(0.3, 8, n), especie='quirografaria',
                             indexador=np.where(np.arange(n) % 2, 'DI+', 'IPCA+'), incentivada=False, em_default=False))

def test_calibragem_recupera_kappa_e_l():
    E = _emissores(); lgd = cv.carrega_lgd(); z = cv.z_hibrida(_gerador(), ROT); d = _carteira(E, 160)      # toda célula indexador × faixa com 5 papéis ou mais
    d['grau'] = E.set_index('cnpj').grau.loc[d.cnpj_kmv].values
    B = cal.Base(d.assign(spread_mercado=0.01), E, R_CC, lgd, z)
    l = np.where(B.grupo == 'DI', 0.004, 0.009) + np.where(B.faixa == '> 5', 0.003, 0.0)
    d['spread_mercado'] = np.expm1(l + B.credito(0.9))
    d.loc[0, ['incentivada', 'spread_mercado']] = [True, 1.0]      # incentivada fica fora
    C = cal.estima(d, E, R_CC, lgd, z, por_grau=False)
    assert C['kappa'] == pytest.approx(0.9, abs=1e-3) and C['erro_log'] < 1e-3 and C['n_papeis'] == len(d) - 1
    celulas = {(x['indexador'], x['faixa']): x['l'] for x in C['l'] if not x['agregado']}
    assert celulas['DI', '1-3'] == pytest.approx(0.004, abs=2e-5) and celulas['IPCA', '> 5'] == pytest.approx(0.012, abs=2e-5)

def test_l_nao_negativo_e_decomposicao_soma():
    E = _emissores(); lgd = cv.carrega_lgd(); z = cv.z_hibrida(_gerador(), ROT); d = _carteira(E)
    d['grau'] = E.set_index('cnpj').grau.loc[d.cnpj_kmv].values
    d['spread_mercado'] = np.linspace(0.0005, 0.05, len(d))[::-1]      # vários abaixo do crédito: ℓ quer ser negativo
    d.loc[d.index % 7 == 0, 'incentivada'] = True
    C = cal.estima(d, E, R_CC, lgd, z, por_grau=False); x = cal.aplica(d, E, R_CC, lgd, z, C)
    assert all(t['l'] >= 0 for t in C['l'] + C['l_incentivada']) and (x.l_bps >= -1e-9).all() and (x.credito_bps >= 0).all()
    assert np.allclose(x.l_bps + x.credito_bps, x.spread_modelo_bps) and np.allclose(x.l_bps + x.credito_bps + x.residuo_bps, 1e4 * d.spread_mercado)
