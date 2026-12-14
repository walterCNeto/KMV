"""Decomposição e calibragem do spread das debêntures: s_mercado = ℓ(indexador, faixa de duration) + LGD·hazard_Q, em taxa contínua, ln(1 + spread efetivo).

κ (preço de mercado do risco, comum a todos) e ℓ ≥ 0 (parcela que o default não explica: liquidez e demais prêmios) são estimados juntos, minimizando Σ [ln(ℓ + LGD·h_Q(κ)) − ln s]².
Para cada κ, ℓ de cada célula (indexador × faixa) é o ótimo da própria célula; célula com menos de 5 papéis usa o ℓ de todo o indexador. Estimação: papéis não incentivados, emissor
no KMV e fora de default, spread positivo. Incentivadas (Lei 12.431) têm ℓ próprio, estimado depois com o κ das demais."""
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from aplicacoes import curvas as cv

KAPPA_MAX = 20.0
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
    def credito(self, kappa):
        """LGD·hazard_Q (contínuo); kappa escalar ou um por papel."""
        q = cv.cpd_q(self.z[:, None], self.E, self.T[:, None], self.r, kappa)[:, 0]
        return cv.spread(q, self.lgd, self.T)
    def y(self): return np.log(np.log1p(self.d.spread_mercado.values.astype(float)))

def _res(l, c, y): return np.log(np.maximum(l + c, 1e-8)) - y

def ajusta_l(c, y):
    """ℓ ≥ 0 que minimiza Σ (ln(ℓ + c) − y)²: (ℓ, soma dos quadrados)."""
    s = np.sum(_res(GRADE_L[:, None], c, y) ** 2, axis=1); i = int(np.argmin(s))
    f = lambda l: float(np.sum(_res(l, c, y) ** 2))
    o = minimize_scalar(f, bounds=(GRADE_L[max(i - 1, 0)], GRADE_L[min(i + 1, len(GRADE_L) - 1)]), method='bounded', options=dict(xatol=1e-10))
    return (float(o.x), float(o.fun)) if o.fun < s[i] else (float(GRADE_L[i]), float(s[i]))

def tabela_l(B, kappa):
    """[dict(indexador, faixa, l, n, agregado)]: ℓ por célula dado κ; faixa 'todas' é o ℓ do indexador, usado nas células pequenas."""
    c, y = B.credito(kappa), B.y(); T = []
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

def _sse(B, k, com_l):
    c, y = B.credito(k), B.y()
    l = l_dos_papeis(tabela_l(B, k), B.grupo, B.faixa) if com_l else 0.0
    return float(np.sum(_res(l, c, y) ** 2))

def _minimiza(f, n=201, lo=0.0):
    grade = np.linspace(lo, KAPPA_MAX, n); v = [f(k) for k in grade]; i = int(np.argmin(v))
    o = minimize_scalar(f, bounds=(grade[max(i - 1, 0)], grade[min(i + 1, n - 1)]), method='bounded', options=dict(xatol=1e-6))
    return float(o.x) if o.fun <= v[i] else float(grade[i])

def estima(d, E, r, lgd, z_func, com_l=True, por_grau=True):
    """dict: kappa, l (tabela), l_incentivada, erro_log (RMSE em log do spread contínuo, na amostra), kappa_por_grau (com o ℓ global fixo)."""
    x = d[na_estimacao(d)]
    if len(x) == 0: raise ValueError('nenhum papel elegível para a calibragem')
    B = Base(x, E, r, lgd, z_func); k = _minimiza(lambda v: _sse(B, v, com_l))
    tab = tabela_l(B, k) if com_l else []
    C = dict(n_papeis=len(x), n_emissores=int(x.cnpj_kmv.nunique()), kappa=k, erro_log=float(np.sqrt(_sse(B, k, com_l) / len(x))), l=tab, l_incentivada=[],
             kappa_no_limite=bool(k >= KAPPA_MAX - 1e-6 or k <= 1e-6), kappa_por_grau={})
    inc = d[elegivel(d) & d.incentivada]
    if com_l and len(inc): C['l_incentivada'] = tabela_l(Base(inc, E, r, lgd, z_func), k)
    if por_grau:
        l = l_dos_papeis(tab, B.grupo, B.faixa) if com_l else np.zeros(len(x))
        for g in sorted(x.grau.unique()):
            m = (x.grau == g).values; proprio = bool(m.sum() >= N_MIN)
            kg = _minimiza(lambda v: float(np.sum(_res(l, B.credito(v), B.y())[m] ** 2))) if proprio else k
            C['kappa_por_grau'][g] = dict(kappa=kg, n_papeis=int(m.sum()), proprio=proprio, erro_log=float(np.sqrt(np.mean(_res(l, B.credito(kg), B.y())[m] ** 2))))
    return C

def sem_restricao(d, E, r, lgd, z_func, kappa):
    """Sensibilidade às restrições de sinal: (κ livre em [−20, 20], com ℓ ≥ 0; tabela da mediana de s − crédito(κ), em bps contínuos, por incentivada × indexador)."""
    B = Base(d[na_estimacao(d)], E, r, lgd, z_func)
    k = _minimiza(lambda v: _sse(B, v, True), n=401, lo=-KAPPA_MAX)
    X = Base(d[elegivel(d)], E, r, lgd, z_func)
    T = pd.DataFrame(dict(incentivada=X.d.incentivada.values.astype(bool), indexador=X.grupo, l_bps=1e4 * (np.exp(X.y()) - X.credito(kappa))))
    g = T.groupby(['incentivada', 'indexador']).l_bps
    return k, pd.DataFrame(dict(n=g.size(), mediana_bps=g.median(), frac_negativa=g.apply(lambda v: float((v < 0).mean())))).reset_index()

def aplica(d, E, r, lgd, z_func, C):
    """Acrescenta a d (nos papéis de `amostra`) credito_bps, l_bps, spread_modelo_bps e residuo_bps (efetivos ao ano; l_bps = modelo − crédito, para a soma fechar)."""
    d = d.copy(); m = amostra(d); x = d[m]
    B = Base(x, E, r, lgd, z_func); c = B.credito(C['kappa'])
    l = np.where(x.incentivada.values, l_dos_papeis(C['l_incentivada'], B.grupo, B.faixa), l_dos_papeis(C['l'], B.grupo, B.faixa))
    for col in ('spread_mercado_bps', 'credito_bps', 'l_bps', 'spread_modelo_bps', 'residuo_bps', 'hazard_q_implicito'): d[col] = np.nan
    d['spread_mercado_bps'] = d.spread_mercado * 1e4
    d.loc[m, 'credito_bps'] = np.expm1(c) * 1e4
    d.loc[m, 'spread_modelo_bps'] = np.expm1(l + c) * 1e4
    d.loc[m, 'l_bps'] = d.spread_modelo_bps[m] - d.credito_bps[m]
    d['residuo_bps'] = d.spread_mercado_bps - d.spread_modelo_bps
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
