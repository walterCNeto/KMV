"""Decomposição e calibragem do spread das debêntures: s_mercado = ℓ(indexador, faixa de duration) + LGD·hazard_Q, em taxa contínua, ln(1 + spread efetivo).

Q implícita (forma principal): N⁻¹(CQDF(T)) = α + β·N⁻¹(CPD_P,efetiva(T)), α e β livres (β < 1: o mercado comprime a escala da EDF), estimados junto com ℓ ≥ 0, minimizando
Σ [ln(ℓ + LGD·h_Q) − ln s]². Outras formas, para comparação: 'kappa' (α = 0, β = 1, deslocamento κ·prêmio·√T), 'alpha' (β = 1, α livre) e 'p' (Q = P).
Para cada (α, β), ℓ de cada célula é o ótimo da própria célula; célula com menos de 5 papéis usa o ℓ de todo o indexador. Estimação: papéis não incentivados, emissor no KMV (ou
com suporte forte) e fora de default, spread positivo. Incentivadas (Lei 12.431) têm ℓ próprio, estimado depois com o mesmo Q."""
import numpy as np, pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import spearmanr
from aplicacoes import curvas as cv

KAPPA_MAX = 20.0
ALPHA_LIM, BETA_LIM = (-8.0, 4.0), (-1.0, 3.0)      # só para a busca; estimativa no limite é sinalizada
N_MIN = 5
FAIXAS = ((1.0, '< 1'), (3.0, '1-3'), (5.0, '3-5'), (np.inf, '> 5'))
GRUPOS = {'DI+': 'DI', '%DI': 'DI', 'IPCA+': 'IPCA', 'PRE': 'PRE'}
GRADE_L = np.concatenate([[0.0], np.logspace(-5, np.log10(0.3), 600)])

def faixa(T): return np.array([next(n for lim, n in FAIXAS if t < lim) for t in np.atleast_1d(np.asarray(T, float))])

def amostra(d):
    """Papéis com emissor no KMV e tudo o que o modelo precisa (inclui incentivadas e emissores em default, marcados)."""
    return d.cnpj_kmv.notna() & d.spread_mercado.notna() & d.especie.notna() & (d.duration_anos > 0) & d.indexador.isin(list(GRUPOS))

def elegivel(d): return amostra(d) & (d.spread_mercado > 0) & ~d.em_default
def na_estimacao(d): return elegivel(d) & ~d.incentivada

class Base:
    """N⁻¹(CPD_P) na duration de cada papel (z_func: forma híbrida ou Merton), calculado uma vez."""
    def __init__(self, d, E, r, lgd, z_func):
        self.d = d; self.E = E.set_index('cnpj').loc[d.cnpj_kmv].reset_index(); self.r = r; self.T = d.duration_anos.values.astype(float)
        self.z = z_func(self.E, self.T[:, None])[:, 0]; self.lgd = d.especie.map(lgd).values.astype(float)
        self.grupo = d.indexador.map(GRUPOS).values; self.faixa = faixa(self.T)
    def credito(self, alpha=0.0, beta=1.0, kappa=0.0):
        """LGD·hazard_Q (contínuo)."""
        q = cv.cpd_q(self.z[:, None], self.E, self.T[:, None], self.r, kappa, alpha, beta)[:, 0]
        return cv.spread(q, self.lgd, self.T)
    def y(self): return np.log(np.log1p(self.d.spread_mercado.values.astype(float)))

def _res(l, c, y): return np.log(np.maximum(l + c, 1e-8)) - y

def ajusta_l(c, y):
    """ℓ ≥ 0 que minimiza Σ (ln(ℓ + c) − y)²: (ℓ, soma dos quadrados)."""
    s = np.sum(_res(GRADE_L[:, None], c, y) ** 2, axis=1); i = int(np.argmin(s))
    f = lambda l: float(np.sum(_res(l, c, y) ** 2))
    o = minimize_scalar(f, bounds=(GRADE_L[max(i - 1, 0)], GRADE_L[min(i + 1, len(GRADE_L) - 1)]), method='bounded', options=dict(xatol=1e-10))
    return (float(o.x), float(o.fun)) if o.fun < s[i] else (float(GRADE_L[i]), float(s[i]))

def tabela_l(B, c):
    """[dict(indexador, faixa, l, n, agregado)]: ℓ por célula dado o crédito c; faixa 'todas' é o ℓ do indexador, usado nas células pequenas."""
    y = B.y(); T = []
    for g in sorted(set(B.grupo)):
        mg_ = B.grupo == g; lg = ajusta_l(c[mg_], y[mg_])[0]
        T.append(dict(indexador=g, faixa='todas', l=lg, n=int(mg_.sum()), agregado=False))
        for _, f in FAIXAS:
            m = mg_ & (B.faixa == f); n = int(m.sum())
            if n: T.append(dict(indexador=g, faixa=f, l=ajusta_l(c[m], y[m])[0] if n >= N_MIN else lg, n=n, agregado=n < N_MIN))
    return T

def l_dos_papeis(tab, grupo, fx):
    """ℓ de cada (grupo, faixa): a célula; sem ela, o indexador; sem o indexador, 0."""
    m = {(x['indexador'], x['faixa']): x['l'] for x in tab}
    return np.array([m.get((g, f), m.get((g, 'todas'), 0.0)) for g, f in zip(grupo, fx)])

def _sse(B, com_l, **q):
    c, y = B.credito(**q), B.y()
    l = l_dos_papeis(tabela_l(B, c), B.grupo, B.faixa) if com_l else 0.0
    return float(np.sum(_res(l, c, y) ** 2))

def _minimiza(f, lo, hi, n=201):
    grade = np.linspace(lo, hi, n); v = [f(k) for k in grade]; i = int(np.argmin(v))
    o = minimize_scalar(f, bounds=(grade[max(i - 1, 0)], grade[min(i + 1, n - 1)]), method='bounded', options=dict(xatol=1e-6))
    return float(o.x) if o.fun <= v[i] else float(grade[i])

def _ajusta_q(B, forma, com_l):
    """(α, β, κ) da forma pedida."""
    if forma == 'p': return 0.0, 1.0, 0.0
    if forma == 'kappa': return 0.0, 1.0, _minimiza(lambda k: _sse(B, com_l, kappa=k), 0.0, KAPPA_MAX)
    if forma == 'alpha': return _minimiza(lambda a: _sse(B, com_l, alpha=a), *ALPHA_LIM), 1.0, 0.0
    lim = np.array([ALPHA_LIM, BETA_LIM])
    f = lambda p: _sse(B, com_l, alpha=p[0], beta=p[1]) if (p >= lim[:, 0]).all() and (p <= lim[:, 1]).all() else 1e12
    grade = [np.array([a, b]) for a in np.linspace(-5, 1, 13) for b in np.linspace(-0.25, 1.5, 8)]
    melhor = None
    for p0 in sorted(grade, key=f)[:3]:      # três partidas: o vale em (α, β) é alongado
        o = minimize(f, p0, method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-10, maxiter=2000, initial_simplex=[p0, p0 + [0.3, 0], p0 + [0, 0.15]]))
        if melhor is None or o.fun < melhor.fun: melhor = o
    return float(melhor.x[0]), float(melhor.x[1]), 0.0

def estima(d, E, r, lgd, z_func, forma='q', com_l=True):
    """dict: forma, alpha, beta, kappa, l (tabela), l_incentivada, erro_log (RMSE em log do spread contínuo, na amostra), no_limite."""
    x = d[na_estimacao(d)]
    if len(x) == 0: raise ValueError('nenhum papel elegível para a calibragem')
    B = Base(x, E, r, lgd, z_func); alpha, beta, kappa = _ajusta_q(B, forma, com_l); q = dict(alpha=alpha, beta=beta, kappa=kappa)
    no_lim = lambda v, l: bool(min(abs(v - l[0]), abs(v - l[1])) < 1e-3)
    C = dict(forma=forma, n_papeis=len(x), n_emissores=int(x.cnpj_kmv.nunique()), **q, erro_log=float(np.sqrt(_sse(B, com_l, **q) / len(x))), l=tabela_l(B, B.credito(**q)) if com_l else [],
             l_incentivada=[], no_limite=(forma == 'kappa' and no_lim(kappa, (0.0, KAPPA_MAX))) or (forma in ('q', 'alpha') and (no_lim(alpha, ALPHA_LIM) or (forma == 'q' and no_lim(beta, BETA_LIM)))))
    inc = d[elegivel(d) & d.incentivada]
    if com_l and len(inc):
        Bi = Base(inc, E, r, lgd, z_func); C['l_incentivada'] = tabela_l(Bi, Bi.credito(**q))
    return C

def aplica(d, E, r, lgd, z_func, C):
    """Acrescenta a d (nos papéis de `amostra`), em bps efetivos ao ano: credito_bps (Q), credito_p_bps (P), l_bps (modelo − crédito, para a soma fechar), spread_modelo_bps (Q),
    spread_modelo_p_bps (mesmo ℓ, hazard de P), gap_pq_bps = modelo Q − modelo P, residuo_bps; q1_menor_p1: Q(1 ano) < P(1 ano) no emissor."""
    d = d.copy(); m = amostra(d); x = d[m]
    B = Base(x, E, r, lgd, z_func); c = B.credito(C['alpha'], C['beta'], C['kappa']); cp = B.credito()
    l = np.where(x.incentivada.values, l_dos_papeis(C['l_incentivada'], B.grupo, B.faixa), l_dos_papeis(C['l'], B.grupo, B.faixa))
    for col in ('spread_mercado_bps', 'credito_bps', 'credito_p_bps', 'l_bps', 'spread_modelo_bps', 'spread_modelo_p_bps', 'gap_pq_bps', 'residuo_bps', 'hazard_q_implicito'): d[col] = np.nan
    d['spread_mercado_bps'] = d.spread_mercado * 1e4
    d.loc[m, 'credito_bps'] = np.expm1(c) * 1e4
    d.loc[m, 'credito_p_bps'] = np.expm1(cp) * 1e4
    d.loc[m, 'spread_modelo_bps'] = np.expm1(l + c) * 1e4
    d.loc[m, 'spread_modelo_p_bps'] = np.expm1(l + cp) * 1e4
    d.loc[m, 'l_bps'] = d.spread_modelo_bps[m] - d.credito_bps[m]
    d['gap_pq_bps'] = d.spread_modelo_bps - d.spread_modelo_p_bps
    d['residuo_bps'] = d.spread_mercado_bps - d.spread_modelo_bps
    um = np.ones((len(x), 1)); z1 = z_func(B.E, um)
    d['q1_menor_p1'] = False
    d.loc[m, 'q1_menor_p1'] = cv.cpd_q(z1, B.E, um, r, C['kappa'], C['alpha'], C['beta'])[:, 0] < cv.cpd_q(z1, B.E, um, r)[:, 0]
    with np.errstate(invalid='ignore'): d.loc[m, 'hazard_q_implicito'] = cv.hazard_do_spread(np.maximum(np.log1p(x.spread_mercado.values) - l, 0), B.lgd)
    return d

def metricas(d):
    """RMSE em log e em bps, erro absoluto médio, Spearman geral, entre emissores (spread médio por emissor) e dentro do emissor (desvios da média, emissores com ≥ 2 papéis)."""
    x = d.dropna(subset=['spread_modelo_bps', 'spread_mercado_bps']); x = x[x.spread_mercado_bps > 0]
    rho = lambda a, b: float(spearmanr(a, b)[0]) if len(a) >= 3 else float('nan')
    g = x.groupby('cnpj_kmv')[['spread_mercado_bps', 'spread_modelo_bps']]; media = g.mean()
    dev = (x[['spread_mercado_bps', 'spread_modelo_bps']] - g.transform('mean'))[x.groupby('cnpj_kmv').cnpj_kmv.transform('size') >= 2]
    e = x.spread_mercado_bps - x.spread_modelo_bps
    return dict(n=len(x), emissores=len(media), rmse_log=float(np.sqrt(np.mean((np.log(np.maximum(x.spread_modelo_bps, 1e-4)) - np.log(x.spread_mercado_bps)) ** 2))),
                rmse_bps=float(np.sqrt(np.mean(e ** 2))), erro_abs_medio_bps=float(e.abs().mean()), spearman=rho(x.spread_mercado_bps, x.spread_modelo_bps),
                spearman_entre=rho(media.spread_mercado_bps, media.spread_modelo_bps), spearman_dentro=rho(dev.spread_mercado_bps, dev.spread_modelo_bps))
