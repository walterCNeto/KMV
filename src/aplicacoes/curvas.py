"""Estrutura a termo de PD por companhia, em P (duas formas) e em Q, e curva de spread.

Merton ancorada: DD_T = [ln(V/DP) + (μ − σ²/2)T]/(σ√T) (μ = m_CAPM, σ = σ_V), CPD_M(T) = N(−DD_T); k = N⁻¹(EDF) − N⁻¹(CPD_M(1)) e CPD_P(T) = N(N⁻¹(CPD_M(T)) + k/√T).
O deslocamento é k/√T, e não k constante: equivale a trocar ln(V/DP)/σ, chamado a, pela alavancagem implícita na EDF, a' = a − k, e a curva fica N(−(a'/√T + b√T)), com
b = (μ − σ²/2)/σ. Com k constante, empresas seguras (k grande) passavam as arriscadas em PD nos prazos longos.
Monotonia: CPD_P(1) = EDF sempre. Acima de 1 ano vale o máximo acumulado desde 1 ano (flag 'platô'). Abaixo de 1 ano, se a curva do modelo não é monótona até o valor de 1 ano
(a' < 0, ou 0 < a' < b: EDF alta e deriva alta), usa-se hazard constante, 1 − (1 − EDF)^T (flag 'curta invertida').
Migração: grau atual (EDF) e gerador hazard do painel, ajustado linha a linha para que a PD de 1 ano seja pd_grau (ver gerador_ancorado); CPD(T) = exp(T·G)[grau, D].
Q: CPD_Q(T) = N(N⁻¹(CPD_P(T)) + κ·(μ − r)/σ·√T). Hazard médio h(T) = −ln(1 − CPD)/T; spread s(T) = −ln(1 − LGD·CPD_Q(T))/T (contínuo)."""
import os, sys
import numpy as np, pandas as pd
from scipy.linalg import expm
from scipy.optimize import least_squares
from scipy.stats import norm

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
import kmv_painel as kp, literatura as lt, matrizes as mz, migracao as mg

VERTICES = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10], float)
EPS = 1e-12

def carrega_lgd(path=os.path.join(AQUI, 'lgd.csv')):
    d = pd.read_csv(path); assert d.lgd.between(0, 1, inclusive='neither').all()
    return dict(zip(d.especie, d.lgd))

def emissores(R, data_base, eventos=None, escala=None):
    """Companhias analisadas do resultado da data-base, com o necessário para as curvas. eventos: eventos_credito.csv (episódio de default em curso -> grau D)."""
    a = R[(R.status == 'analisada') & R.EDF.notna() & R.V.notna()]
    E = pd.DataFrame(dict(cnpj=a.cnpj.values, empresa=a.empresa.values, ticker=a.ticker.values, setor=a.setor.values, EDF=a.EDF.values.astype(float), V=a.V.values.astype(float),
                          DP=a.DP.values.astype(float), mu=a.m_CAPM.values.astype(float), sigma=a.sigma_V.values.astype(float)))
    E['grau'] = mg.edf_para_grau(E.EDF.values, mg.carrega_escala() if escala is None else escala)
    E['em_default'] = kp.em_episodio(E.cnpj, [data_base] * len(E), kp.episodios_abertos(eventos)) if eventos else False
    E.loc[E.em_default, 'grau'] = 'D'
    return E

def _ab(E):
    """(a, b, a'): a = ln(V/DP)/σ, b = (μ − σ²/2)/σ, a' = a − k."""
    s = E.sigma.values; a = np.log(E.V.values / E.DP.values) / s; b = (E.mu.values - 0.5 * s ** 2) / s
    return a, b, -norm.ppf(np.clip(E.EDF.values, EPS, 1 - EPS)) - b

def z_p(E, T):
    """N⁻¹(CPD_P(T)) da forma Merton ancorada: (z, curta_invertida, plato), arrays companhia × prazo. T: prazos (todos para todas) ou matriz companhia × prazo."""
    _, b, a = _ab(E)
    a, b = a[:, None], b[:, None]; t = np.atleast_1d(np.asarray(T, float)); t = np.broadcast_to(t, (len(E), t.shape[-1]))
    dd = lambda x: a / np.sqrt(x) + b * np.sqrt(x)
    # acima de 1 ano: menor DD em [1, T] (máximo acumulado da CPD); o mínimo interior só existe com a, b > 0, em T* = a/b, onde DD = 2√(ab)
    with np.errstate(divide='ignore', invalid='ignore'): ts = np.where((a > 0) & (b > 0), a / b, np.nan)
    m = np.minimum(dd(t), dd(1.0))
    dentro = (ts > 1) & (ts < t)
    m = np.where(dentro, np.minimum(m, 2 * np.sqrt(np.maximum(a * b, 0))), m)
    longo = t > 1; z = -np.where(longo, m, dd(t))
    plato = longo & (m < dd(t) - 1e-12)
    curta = (t < 1) & ((a < 0) | ((a > 0) & (b > 0) & (a < b)))
    edf = np.clip(E.EDF.values, EPS, 1 - EPS)[:, None]
    z = np.where(curta, norm.ppf(np.clip(-np.expm1(t * np.log1p(-edf)), EPS, 1 - EPS)), z)
    return z, curta, plato

def cpd_merton_bruta(E, T):
    """CPD_M(T) = N(−DD_T), sem ancoragem."""
    a, b, _ = _ab(E); t = np.atleast_1d(np.asarray(T, float))
    return norm.cdf(-(a[:, None] / np.sqrt(t) + b[:, None] * np.sqrt(t)))

def premio_mercado(E, r):
    """(μ − r)/σ, com μ e r contínuos; β_V ≥ 0 no KMV, então é não negativo (truncado em 0 por segurança)."""
    return np.maximum((E.mu.values - r) / E.sigma.values, 0.0)

def cpd_q(z, E, T, r, kappa):
    """CPD neutra ao risco a partir de z = N⁻¹(CPD_P) (companhia × prazo)."""
    k = np.broadcast_to(np.asarray(kappa, float), len(E))
    return norm.cdf(z + (k * premio_mercado(E, r))[:, None] * np.sqrt(np.asarray(T, float)))

def hazard(cpd, T): return -np.log1p(-np.clip(cpd, 0, 1 - EPS)) / T
def spread(q, lgd, T): return -np.log1p(-lgd * np.clip(q, 0, 1)) / T

def hazard_do_spread(s, lgd, T):
    """Inverso direto de `spread`: hazard médio a partir do spread contínuo (nan se o spread implica CPD ≥ 1)."""
    q = -np.expm1(-np.asarray(s, float) * T) / lgd
    return np.where(q < 1, -np.log1p(-np.minimum(q, 1 - EPS)) / T, np.nan)

def gerador_ancorado(G, pd_grau):
    """Gerador com exp(G*)[i, D] = pd_grau[i]. Em cada linha não absorvente, um fator para as migrações (velocidade, mesmos destinos) e outro para a intensidade direta de default,
    escolhidos como a menor alteração (soma dos logaritmos ao quadrado) que acerta a PD de 1 ano: só a velocidade não basta (a PD alcançável de um grau é limitada)."""
    G = np.asarray(G, float); alvo = np.asarray(pd_grau, float); n = len(alvo)
    mig = G[:n].copy(); mig[np.arange(n), np.arange(n)] = 0; qd = mig[:, -1].copy(); mig[:, -1] = 0
    def M(x):
        L = mig * np.exp(x[:n])[:, None]; L[:, -1] = qd * np.exp(x[n:])
        L[np.arange(n), np.arange(n)] = -L.sum(axis=1)
        return np.vstack([L, G[n:]])
    res = lambda x: np.concatenate([1e4 * (np.log(np.maximum(expm(M(x))[:n, -1], 1e-300)) - np.log(alvo)), x])
    s = least_squares(res, np.zeros(2 * n), bounds=(-12, 12), xtol=1e-14, ftol=1e-14, gtol=1e-12)
    Gs = M(s.x); erro = np.abs(expm(Gs)[:n, -1] / alvo - 1).max()
    if erro > 1e-6: raise ValueError(f'gerador não ancorou na PD do grau (erro relativo {erro:.2g})')
    return Gs

def cpd_migracao(Gs, rot, graus, T):
    """CPD por companhia (linhas) e prazo, pelo grau; grau D -> 1."""
    T = np.atleast_1d(np.asarray(T, float)); col = np.clip(np.column_stack([expm(Gs * t)[:, -1] for t in T]), 0, 1); col[-1] = 1
    idx = {g: i for i, g in enumerate(rot)}
    return col[[idx[g] for g in graus]]

def gerador_do_painel(base):
    """Gerador hazard (EDF pontual, com censura) do kmv_painel, ancorado na PD por grau da escala mestra: (G*, rótulos)."""
    hist = os.path.join(base, 'saida', 'historico'); escala = mg.carrega_escala(); rot = mg.rotulos(escala)
    R = mg.migracao(pd.read_parquet(os.path.join(hist, 'kmv_painel.parquet')), mz.defaults_eventos(os.path.join(hist, 'eventos_credito.csv')), escala=escala)
    return gerador_ancorado(R['Q'].values, escala.pd_grau.values), rot

def estrutura(E, Gs, rot, r, kappa, lgd, T=VERTICES):
    """Formato longo (uma linha por companhia × prazo). kappa: escalar ou array por companhia."""
    T = np.asarray(T, float); z, curta, plato = z_p(E, T); n, m = len(E), len(T); rep = lambda c: np.repeat(E[c].values, m)
    D = pd.DataFrame(dict(cnpj=rep('cnpj'), empresa=rep('empresa'), ticker=rep('ticker'), grau=rep('grau'), T=np.tile(T, n), cpd_merton_bruta=cpd_merton_bruta(E, T).ravel(),
                          cpd_p_merton=norm.cdf(z).ravel(), cpd_p_migracao=cpd_migracao(Gs, rot, E.grau, T).ravel(), cpd_q=cpd_q(z, E, T, r, kappa).ravel()))
    D['hazard_p'] = hazard(D.cpd_p_merton, D['T']); D['hazard_q'] = hazard(D.cpd_q, D['T'])
    for esp, l in lgd.items(): D[f'spread_{esp}'] = spread(D.cpd_q, l, D['T'])
    f = np.where(curta, 'curta invertida: hazard constante', np.where(plato, 'platô: máximo acumulado', ''))
    D['flags'] = ['; '.join(x for x in (a, 'episódio de default em curso' if d else '') if x) for a, d in zip(f.ravel(), rep('em_default'))]
    return D

def spread_cds(prazo, vertices, q, r, lgd):
    """Spread par de CDS (cap. 10) da curva de hazard por trechos implícita nas CPD q dos vértices: conferência da fórmula direta."""
    v = np.asarray(vertices, float); S = 1 - np.clip(q, 0, 1 - EPS)
    h = np.maximum(-np.diff(np.log(np.concatenate([[1.0], S]))) / np.diff(np.concatenate([[0.0], v])), 0)
    return lt.spread_cds(prazo, v, h, r, 1 - lgd)

def comparacao(D, rot, prazos=(1, 3, 5, 10)):
    """Mediana de CPD_P por grau e prazo, forma Merton × migração (sem o grau D)."""
    g = D[D['T'].isin(prazos) & (D.grau != 'D')].groupby(['grau', 'T'])
    C = pd.DataFrame(dict(n=g.size(), merton=g.cpd_p_merton.median(), migracao=g.cpd_p_migracao.median())).reset_index()
    C['_o'] = C.grau.map({x: i for i, x in enumerate(rot)})
    return C.sort_values(['_o', 'T']).drop(columns='_o').reset_index(drop=True)
