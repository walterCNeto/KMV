"""Estrutura a termo de PD por companhia, em P e em Q, e a parcela de crédito do spread.

Curva de produção em P (híbrida): o formato vem da matriz de migração (hazard do grau atual, já ancorada em pd_grau) e o nível vem do emissor: CPD(T) = 1 − exp(−∫ fator·h_grau) =
1 − (1 − CPD_mig(T))^fator, com fator = ln(1 − EDF)/ln(1 − pd_grau). Assim CPD(1) = EDF, a curva é monótona e a PD marginal é positiva em todo prazo.

Diagnóstico, forma Merton ancorada: DD_T = [ln(V/DP) + (μ − σ²/2)T]/(σ√T) (μ = m_CAPM, σ = σ_V), CPD_M(T) = N(−DD_T); CPD(T) = N(N⁻¹(CPD_M(T)) + k/√T), k = N⁻¹(EDF) − N⁻¹(CPD_M(1)),
isto é, N(−(a'/√T + b√T)) com a' = a − k (a = ln(V/DP)/σ, b = (μ − σ²/2)/σ). Razão do platô: o ponto de default é fixo e a deriva do ativo é positiva, então a distância ao default
cresce com √T e a PD de "ativo abaixo da dívida em T" para de subir depois de poucos anos (PD marginal nula). Por isso ela não é a curva de produção. Abaixo de 1 ano, se a fórmula
não é monótona até o valor de 1 ano (a' < 0 ou 0 < a' < b), usa hazard constante (flag 'curta invertida'); acima, o máximo acumulado (flag 'platô').

Migração pura: CPD(T) = exp(T·G*)[grau, D], com o gerador ajustado linha a linha à pd_grau (gerador_ancorado).
Q: CPD_Q(T) = N(N⁻¹(CPD_híbrida(T)) + κ·(μ − r)/σ·√T). Hazard médio h(T) = −ln(1 − CPD)/T; parcela de crédito do spread = LGD·h_Q(T) (contínua)."""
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
    E['grau_edf'] = E.grau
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
def spread(q, lgd, T):
    """Parcela de crédito do spread (contínua): LGD × hazard médio neutro ao risco."""
    return lgd * hazard(q, T)

def hazard_do_spread(s, lgd):
    """Inverso de `spread`: hazard implícito na parcela de crédito."""
    return np.asarray(s, float) / lgd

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

def hibrida(E, Gs, rot, T):
    """(CPD, fator): curva híbrida, companhia × prazo. T: prazos (os mesmos para todas) ou matriz companhia × prazo. Grau: o da EDF (grau_edf; para quem está em default, a curva
    híbrida segue a EDF e o episódio fica na flag)."""
    T = np.atleast_1d(np.asarray(T, float)); T = np.broadcast_to(T, (len(E), T.shape[-1])); idx = {g: i for i, g in enumerate(rot)}
    g = np.array([idx[x] for x in (E['grau_edf'] if 'grau_edf' in E else E['grau'])])
    u, inv = np.unique(T, return_inverse=True)
    col = np.array([expm(Gs * t)[:, -1] for t in u])                                    # prazo × grau
    mig = np.clip(col[inv.reshape(T.shape), g[:, None]], 0, 1 - EPS)
    pd1 = expm(Gs)[:, -1]
    fator = np.log1p(-np.clip(E.EDF.values, EPS, 1 - EPS)) / np.log1p(-pd1[g])
    return -np.expm1(fator[:, None] * np.log1p(-mig)), fator

def z_hibrida(Gs, rot):
    """Função (E, T) -> N⁻¹(CPD híbrida)."""
    return lambda E, T: norm.ppf(np.clip(hibrida(E, Gs, rot, T)[0], 1e-300, 1 - EPS))

def z_merton(E, T): return z_p(E, T)[0]

def estrutura(E, Gs, rot, r, kappa, lgd, T=VERTICES):
    """Formato longo (uma linha por companhia × prazo). kappa: escalar ou array por companhia. spread_<espécie> = parcela de crédito (sem ℓ)."""
    T = np.asarray(T, float); zm, curta, plato = z_p(E, T); H, fator = hibrida(E, Gs, rot, T); n, m = len(E), len(T); rep = lambda c: np.repeat(E[c].values, m)
    q = cpd_q(norm.ppf(np.clip(H, 1e-300, 1 - EPS)), E, T, r, kappa)
    D = pd.DataFrame(dict(cnpj=rep('cnpj'), empresa=rep('empresa'), ticker=rep('ticker'), grau=rep('grau'), T=np.tile(T, n), fator=np.repeat(fator, m), cpd_p_hibrida=H.ravel(),
                          cpd_p_migracao=cpd_migracao(Gs, rot, E.grau, T).ravel(), cpd_p_merton=norm.cdf(zm).ravel(), cpd_merton_bruta=cpd_merton_bruta(E, T).ravel(), cpd_q=q.ravel()))
    D['hazard_p'] = hazard(D.cpd_p_hibrida, D['T']); D['hazard_q'] = hazard(D.cpd_q, D['T'])
    for esp, l in lgd.items(): D[f'spread_{esp}'] = spread(D.cpd_q, l, D['T'])
    f = np.where(curta, 'Merton: curta invertida', np.where(plato, 'Merton: platô', ''))
    D['flags'] = ['; '.join(x for x in (a, 'episódio de default em curso' if d else '') if x) for a, d in zip(f.ravel(), rep('em_default'))]
    return D

def spread_cds(prazo, vertices, q, r, lgd):
    """Spread par de CDS (cap. 10) da curva de hazard por trechos implícita nas CPD q dos vértices: conferência da fórmula direta."""
    v = np.asarray(vertices, float); S = 1 - np.clip(q, 0, 1 - EPS)
    h = np.maximum(-np.diff(np.log(np.concatenate([[1.0], S]))) / np.diff(np.concatenate([[0.0], v])), 0)
    return lt.spread_cds(prazo, v, h, r, 1 - lgd)

def comparacao(D, rot, prazos=(1, 3, 5, 10)):
    """Mediana de CPD_P por grau e prazo: híbrida × migração × Merton (sem o grau D)."""
    g = D[D['T'].isin(prazos) & (D.grau != 'D')].groupby(['grau', 'T'])
    C = pd.DataFrame(dict(n=g.size(), hibrida=g.cpd_p_hibrida.median(), migracao=g.cpd_p_migracao.median(), merton=g.cpd_p_merton.median())).reset_index()
    C['_o'] = C.grau.map({x: i for i, x in enumerate(rot)})
    return C.sort_values(['_o', 'T']).drop(columns='_o').reset_index(drop=True)
