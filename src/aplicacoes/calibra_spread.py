"""Decomposição e calibragem do spread das debêntures: s_mercado = ℓ(indexador, faixa de duration) + LGD·hazard_Q, em taxa contínua, ln(1 + spread efetivo).

PD implícita de mercado, convenção LGD (forma principal; antes 'Q implícita'): N⁻¹(CQDF(T)) = α + β·N⁻¹(CPD_P,efetiva(T)), α e β livres (β < 1: o mercado comprime a escala da EDF), estimados junto com ℓ ≥ 0, minimizando
Σ [ln(ℓ + LGD·h_Q) − ln s]². Outras formas, para comparação: 'kappa' (α = 0, β = 1, deslocamento κ·prêmio·√T), 'alpha' (β = 1, α livre) e 'p' (Q = P).
Para cada (α, β), ℓ de cada célula é o ótimo da própria célula; célula com menos de 5 papéis usa o ℓ de todo o indexador. Estimação: papéis não incentivados, emissor no KMV (ou
com suporte forte) e fora de default, spread positivo. Incentivadas (Lei 12.431) têm ℓ próprio, estimado depois com o mesmo Q.
α e β têm governança própria (spread_qp_vigente.json, trocado só por recalibragem.py): no modo 'congelado' (padrão) a rodada diária reestima só ℓ; no modo 'diario', os três."""
import json, os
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

def multiplicador(cnpj, porte):
    """exp(γ·(ln E − média)) do emissor; 1 sem porte (emissor sem valor de mercado próprio). porte: dict(gamma, media, lnE: {cnpj: ln E})."""
    if not porte: return np.ones(len(cnpj))
    x = np.array([porte['lnE'].get(c, porte['media']) for c in cnpj], float) - porte['media']
    return np.exp(porte['gamma'] * x)

VIGENTE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'spread_qp_vigente.json')
MODOS_QP = ('congelado', 'diario')

def le_vigente(path=VIGENTE):
    """(α, β) congelados, com data e origem. Só `recalibragem.py promove` troca o arquivo."""
    J = json.load(open(path, encoding='utf-8'))
    if not all(np.isfinite(J[k]) for k in ('alpha', 'beta')): raise ValueError(f'{path}: α ou β inválido')
    return J

def q_fixo(modo, path=VIGENTE):
    """(α, β) a manter fixos na estimação diária; None no modo 'diario' (α e β reestimados junto com ℓ)."""
    if modo not in MODOS_QP: raise ValueError(f'modo_qp deve ser um de {MODOS_QP}: {modo!r}')
    if modo == 'diario': return None
    J = le_vigente(path); return float(J['alpha']), float(J['beta'])

def bases_dos_dias(dias, E, r, lgd, z_func, porte=None):
    """{data: (papéis da estimação, Base)} a partir de {data: saída de debentures.monta}; dia sem papel elegível fica fora."""
    out = {}
    for d, x in dias.items():
        x = x[na_estimacao(x)]
        if len(x): out[d] = (x, Base(x, E, r, lgd, z_func, porte))
    return out

def sse_pooled(bases, alpha, beta):
    """Soma dos quadrados do erro do log, todos os dias, com α e β comuns e ℓ reestimado em cada dia (como na rodada diária)."""
    return sum(_sse(B, True, alpha=alpha, beta=beta) for _, B in bases.values())

def estima_pooled(bases, inicio):
    """(α, β) que minimizam sse_pooled, partindo de `inicio` (lista de pares); a melhor partida é refinada por Nelder-Mead."""
    lim = np.array([ALPHA_LIM, BETA_LIM])
    f = lambda p: sse_pooled(bases, p[0], p[1]) if (p >= lim[:, 0]).all() and (p <= lim[:, 1]).all() else 1e12
    p0 = min((np.asarray(p, float) for p in inicio), key=f)
    o = minimize(f, p0, method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-7, maxiter=600, initial_simplex=[p0, p0 + [0.3, 0], p0 + [0, 0.15]]))
    return float(o.x[0]), float(o.x[1])

def no_limite_qp(alpha, beta):
    return bool(min(abs(alpha - ALPHA_LIM[0]), abs(alpha - ALPHA_LIM[1]), abs(beta - BETA_LIM[0]), abs(beta - BETA_LIM[1])) < 1e-3)

def calibra_rodada(d, E, r, lgd, z_func, modo='congelado', valor_mercado=None, path=VIGENTE):
    """(calibragem de produção, porte) de uma rodada. No modo 'congelado' α e β são os vigentes e só ℓ (e o γ do porte, parte do ℓ) é reestimado.
    valor_mercado: {cnpj: E}; informe só quando o fator de porte for mantido."""
    fixo = q_fixo(modo, path)
    C, porte = (estima(d, E, r, lgd, z_func, fixo=fixo), None) if valor_mercado is None else estima_porte(d, E, r, lgd, z_func, valor_mercado, fixo=fixo)
    C['modo_qp'] = modo
    if fixo is not None:
        V = le_vigente(path); C['spread_qp'] = dict(data_estimacao=V['data_estimacao'], origem=V['origem'])
    return C, porte

def estima_porte(d, E, r, lgd, z_func, valor_mercado, voltas=3, fixo=None):
    """(calibragem, porte): γ do porte do emissor no ℓ, alternando (α, β, ℓ) e γ. valor_mercado: {cnpj: E} das companhias com ações."""
    lnE = {c: float(np.log(v)) for c, v in valor_mercado.items() if v > 0}
    x = d[na_estimacao(d)]; media = float(np.mean([lnE[c] for c in x.cnpj_kmv if c in lnE]))
    porte = dict(gamma=0.0, media=media, lnE=lnE)
    for _ in range(voltas):
        C = estima(d, E, r, lgd, z_func, porte=porte, fixo=fixo)
        q = dict(alpha=C['alpha'], beta=C['beta'], kappa=C['kappa'])
        porte['gamma'] = _minimiza(lambda g: _sse(Base(x, E, r, lgd, z_func, dict(porte, gamma=g)), True, **q), -1.5, 1.5, 61)
    return estima(d, E, r, lgd, z_func, porte=porte, fixo=fixo), porte

class Base:
    """N⁻¹(CPD_P) na duration de cada papel (z_func: forma híbrida ou Merton), calculado uma vez."""
    def __init__(self, d, E, r, lgd, z_func, porte=None):
        self.d = d; self.E = E.set_index('cnpj').loc[d.cnpj_kmv].reset_index(); self.r = r; self.T = d.duration_anos.values.astype(float)
        self.z = z_func(self.E, self.T[:, None])[:, 0]; self.lgd = d.especie.map(lgd).values.astype(float)
        self.grupo = d.indexador.map(GRUPOS).values; self.faixa = faixa(self.T)
        self.m = multiplicador(d.cnpj_kmv, porte)
    def credito(self, alpha=0.0, beta=1.0, kappa=0.0):
        """LGD·hazard_Q (contínuo)."""
        q = cv.cpd_q(self.z[:, None], self.E, self.T[:, None], self.r, kappa, alpha, beta)[:, 0]
        return cv.spread(q, self.lgd, self.T)
    def y(self): return np.log(np.log1p(self.d.spread_mercado.values.astype(float)))

def _res(l, c, y): return np.log(np.maximum(l + c, 1e-8)) - y

def ajusta_l(c, y, m=1.0):
    """ℓ ≥ 0 que minimiza Σ (ln(ℓ·m + c) − y)²: (ℓ, soma dos quadrados). m: multiplicador de porte de cada papel."""
    m = np.broadcast_to(m, np.shape(c))
    s = np.sum(_res(GRADE_L[:, None] * m, c, y) ** 2, axis=1); i = int(np.argmin(s))
    f = lambda l: float(np.sum(_res(l * m, c, y) ** 2))
    o = minimize_scalar(f, bounds=(GRADE_L[max(i - 1, 0)], GRADE_L[min(i + 1, len(GRADE_L) - 1)]), method='bounded', options=dict(xatol=1e-10))
    return (float(o.x), float(o.fun)) if o.fun < s[i] else (float(GRADE_L[i]), float(s[i]))

def tabela_l(B, c):
    """[dict(indexador, faixa, l, n, agregado)]: ℓ por célula dado o crédito c; faixa 'todas' é o ℓ do indexador, usado nas células pequenas."""
    y = B.y(); T = []
    for g in sorted(set(B.grupo)):
        mg_ = B.grupo == g; lg = ajusta_l(c[mg_], y[mg_], B.m[mg_])[0]
        T.append(dict(indexador=g, faixa='todas', l=lg, n=int(mg_.sum()), agregado=False))
        for _, f in FAIXAS:
            m = mg_ & (B.faixa == f); n = int(m.sum())
            if n: T.append(dict(indexador=g, faixa=f, l=ajusta_l(c[m], y[m], B.m[m])[0] if n >= N_MIN else lg, n=n, agregado=n < N_MIN))
    return T

def l_dos_papeis(tab, grupo, fx):
    """ℓ de cada (grupo, faixa): a célula; sem ela, o indexador; sem o indexador, 0."""
    m = {(x['indexador'], x['faixa']): x['l'] for x in tab}
    return np.array([m.get((g, f), m.get((g, 'todas'), 0.0)) for g, f in zip(grupo, fx)])

def _sse(B, com_l, **q):
    c, y = B.credito(**q), B.y()
    l = l_dos_papeis(tabela_l(B, c), B.grupo, B.faixa) * B.m if com_l else 0.0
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

def estima(d, E, r, lgd, z_func, forma='q', com_l=True, porte=None, fixo=None):
    """dict: forma, alpha, beta, kappa, l (tabela), l_incentivada, erro_log (RMSE em log do spread contínuo, na amostra), no_limite."""
    x = d[na_estimacao(d)]
    if len(x) == 0: raise ValueError('nenhum papel elegível para a calibragem')
    if fixo is not None and forma != 'q': raise ValueError('α e β fixos só se aplicam à forma q')
    B = Base(x, E, r, lgd, z_func, porte); alpha, beta, kappa = _ajusta_q(B, forma, com_l) if fixo is None else (*fixo, 0.0); q = dict(alpha=alpha, beta=beta, kappa=kappa)
    no_lim = lambda v, l: bool(min(abs(v - l[0]), abs(v - l[1])) < 1e-3)
    C = dict(forma=forma, n_papeis=len(x), n_emissores=int(x.cnpj_kmv.nunique()), **q, erro_log=float(np.sqrt(_sse(B, com_l, **q) / len(x))), l=tabela_l(B, B.credito(**q)) if com_l else [],
             l_incentivada=[], no_limite=(forma == 'kappa' and no_lim(kappa, (0.0, KAPPA_MAX))) or (forma in ('q', 'alpha') and (no_lim(alpha, ALPHA_LIM) or (forma == 'q' and no_lim(beta, BETA_LIM)))))
    inc = d[elegivel(d) & d.incentivada]
    if com_l and len(inc):
        Bi = Base(inc, E, r, lgd, z_func, porte); C['l_incentivada'] = tabela_l(Bi, Bi.credito(**q))
    return C

def aplica(d, E, r, lgd, z_func, C, porte=None):
    """Acrescenta a d (nos papéis de `amostra`), em bps efetivos ao ano: credito_bps (Q), credito_p_bps (P), l_bps (modelo − crédito, para a soma fechar), spread_modelo_bps (Q),
    spread_modelo_p_bps (mesmo ℓ, hazard de P), gap_pq_bps = modelo Q − modelo P, residuo_bps."""
    d = d.copy(); m = amostra(d); x = d[m]
    B = Base(x, E, r, lgd, z_func, porte); c = B.credito(C['alpha'], C['beta'], C['kappa']); cp = B.credito()
    l = np.where(x.incentivada.values, l_dos_papeis(C['l_incentivada'], B.grupo, B.faixa), l_dos_papeis(C['l'], B.grupo, B.faixa)) * B.m
    for col in ('spread_mercado_bps', 'credito_bps', 'credito_p_bps', 'l_bps', 'spread_modelo_bps', 'spread_modelo_p_bps', 'gap_pq_bps', 'residuo_bps', 'hazard_q_implicito'): d[col] = np.nan
    d['spread_mercado_bps'] = d.spread_mercado * 1e4
    d.loc[m, 'credito_bps'] = np.expm1(c) * 1e4
    d.loc[m, 'credito_p_bps'] = np.expm1(cp) * 1e4
    d.loc[m, 'spread_modelo_bps'] = np.expm1(l + c) * 1e4
    d.loc[m, 'spread_modelo_p_bps'] = np.expm1(l + cp) * 1e4
    d.loc[m, 'l_bps'] = d.spread_modelo_bps[m] - d.credito_bps[m]
    d['gap_pq_bps'] = d.spread_modelo_bps - d.spread_modelo_p_bps
    d['residuo_bps'] = d.spread_mercado_bps - d.spread_modelo_bps
    with np.errstate(invalid='ignore'): d.loc[m, 'hazard_q_implicito'] = cv.hazard_do_spread(np.maximum(np.log1p(x.spread_mercado.values) - l, 0), B.lgd)
    return d

def sinal_emissor(d, curvas1):
    """Sinal por emissor: resíduo médio mercado − modelo (bps) e gap entre a PD implícita de mercado e a P do modelo em 1 ano. curvas1: (cnpj, cpd_p_efetiva, cpd_q) em T = 1."""
    x = d[na_estimacao(d) & d.residuo_bps.notna()]
    g = x.groupby('cnpj_kmv').agg(papeis=('papel', 'size'), residuo_medio_bps=('residuo_bps', 'mean')).reset_index()
    g = g.merge(curvas1[['cnpj', 'ticker', 'empresa', 'grau', 'cpd_p_efetiva', 'cpd_q']].rename(columns={'cnpj': 'cnpj_kmv'}), on='cnpj_kmv', how='left')
    g['pd1_p_pct'] = 100 * g.cpd_p_efetiva; g['pd1_implicita_pct'] = 100 * g.cpd_q; g['gap_pd_pp'] = g.pd1_implicita_pct - g.pd1_p_pct
    return g.drop(columns=['cpd_p_efetiva', 'cpd_q']).sort_values('residuo_medio_bps', ascending=False).reset_index(drop=True)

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
