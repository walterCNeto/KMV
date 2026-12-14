"""Calibragem de κ (preço de mercado do risco) ao spread das debêntures: minimiza Σ [ln s_modelo(κ) − ln s_mercado]², com s_modelo na duration do papel, LGD da espécie e forma Merton
ancorada. κ global e, como variante, por grau da escala mestra. Fora da estimação: incentivadas (Lei 12.431, spread comprimido pela isenção), emissor em episódio de default, sem
emissor no KMV, sem spread positivo, duration ou espécie."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from aplicacoes import curvas as cv

KAPPA_MAX = 20.0
N_MIN_GRAU = 5

def amostra(d):
    """Papéis com emissor no KMV e tudo o que o modelo precisa (inclui incentivadas e emissores em default, marcados)."""
    return d.cnpj_kmv.notna() & d.spread_mercado.notna() & d.especie.notna() & (d.duration_anos > 0)

def na_estimacao(d): return amostra(d) & (d.spread_mercado > 0) & ~d.incentivada & ~d.em_default

class _Base:
    """z_P na duration e prêmio de mercado de cada papel (todos com emissor em E), calculados uma vez."""
    def __init__(self, d, E, r, lgd):
        self.E = E.set_index('cnpj').loc[d.cnpj_kmv].reset_index(); self.r = r; self.T = d.duration_anos.values.astype(float)
        self.z = cv.z_p(self.E, self.T[:, None])[0]; self.lgd = d.especie.map(lgd).values.astype(float)
        self.d = d
    def spread(self, kappa):
        """Spread efetivo anual do modelo; kappa escalar ou um por papel."""
        q = cv.cpd_q(self.z, self.E, self.T[:, None], self.r, kappa)[:, 0]
        return np.expm1(cv.spread(q, self.lgd, self.T))
    def residuo_log(self, k, m):
        y = self.d.spread_mercado.values[m].astype(float)      # só os papéis de m (spread positivo, por construção)
        return np.log(np.maximum(self.spread(k)[m], 1e-8)) - np.log(y)      # piso de 0,0001 bp: evita ln 0
    def ajusta(self, m):
        f = lambda k: float(np.sum(self.residuo_log(k, m) ** 2))
        grade = np.linspace(0, KAPPA_MAX, 201); v = [f(k) for k in grade]; i = int(np.argmin(v))
        s = minimize_scalar(f, bounds=(grade[max(i - 1, 0)], grade[min(i + 1, 200)]), method='bounded', options=dict(xatol=1e-8))
        k = float(s.x) if s.fun <= v[i] else float(grade[i])
        return k, float(np.sqrt(f(k) / m.sum()))

def spread_modelo(d, E, r, kappa, lgd): return _Base(d, E, r, lgd).spread(kappa)

def estima(d, E, r, lgd):
    """dict com κ global, erro (raiz do erro quadrático médio em log-spread) e a variante por grau (graus com menos de 5 papéis usam o global)."""
    x = d[na_estimacao(d)]
    if len(x) == 0: raise ValueError('nenhum papel elegível para a calibragem')
    B = _Base(x, E, r, lgd); tudo = np.ones(len(x), bool)
    k, erro = B.ajusta(tudo)
    por_grau, soma = {}, 0.0
    for g in sorted(x.grau.unique()):
        m = (x.grau == g).values; proprio = bool(m.sum() >= N_MIN_GRAU)
        kg = B.ajusta(m)[0] if proprio else k; res = B.residuo_log(kg, m); soma += float(np.sum(res ** 2))
        por_grau[g] = dict(kappa=kg, erro_log=float(np.sqrt(np.mean(res ** 2))), n_papeis=int(m.sum()), n_emissores=int(x[m].cnpj_kmv.nunique()), proprio=proprio)
    return dict(n_papeis=len(x), n_emissores=int(x.cnpj_kmv.nunique()), kappa=k, erro_log=erro, erro_log_por_grau=float(np.sqrt(soma / len(x))), kappa_por_grau=por_grau,
                kappa_no_limite=bool(k >= KAPPA_MAX - 1e-6 or k <= 1e-6))

def estatisticas(d):
    """Spearman e erro médio absoluto (bps) entre spread de modelo e de mercado."""
    x = d.dropna(subset=['spread_modelo_bps', 'spread_mercado_bps'])
    nan = float('nan'); tem = len(x) > 0
    return dict(n=len(x), emissores=int(x.cnpj_kmv.nunique()), spearman=float(spearmanr(x.spread_modelo_bps, x.spread_mercado_bps)[0]) if len(x) >= 3 else nan,
                erro_abs_medio_bps=float(x.residuo_bps.abs().mean()) if tem else nan, erro_abs_mediano_bps=float(x.residuo_bps.abs().median()) if tem else nan,
                residuo_mediano_bps=float(x.residuo_bps.median()) if tem else nan)
