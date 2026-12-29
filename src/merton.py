"""Funções do modelo de Merton/KMV. Barreira (D), taxa contínua r, horizonte T e fator de anualização são argumentos
(padrões da B3 definidos em kmv.py: barreira DP = PC + 0,5·PNC, T = 1, anualização 252)."""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq, fsolve

def bs_call(V, D, s, r, T=1.0):
    d1 = (np.log(V / D) + (r + 0.5 * s * s) * T) / (s * np.sqrt(T)); d2 = d1 - s * np.sqrt(T)
    return V * norm.cdf(d1) - D * np.exp(-r * T) * norm.cdf(d2), d1

def inv_V(E, D, s, r, T=1.0):
    return brentq(lambda V: bs_call(V, D, s, r, T)[0] - E, max(E, 1e-6), E + D * 2 + 1, xtol=1e-6)

def inv_V_vec(E, D, s, r, T=1.0, n=80):
    """Bisseção vetorizada: call(V) é monótona em V; V ∈ [E, E + D]."""
    lo, hi = E.copy(), E + D + 1.0
    for _ in range(n):
        mid = 0.5 * (lo + hi); c = bs_call(mid, D, s, r, T)[0]
        lo = np.where(c < E, mid, lo); hi = np.where(c < E, hi, mid)
    return 0.5 * (lo + hi)

def kmv_iter(Es, D, sE, r, T=1.0, ann=252, maxit=200, tol=1e-6, vol=None):
    """vol: estimador da volatilidade diária de Δln V (None = desvio-padrão amostral, o da rodada vigente). Com outro estimador o passo é amortecido depois de 20 iterações (a mediana não é suave)."""
    sV = sE * Es[-1] / (Es[-1] + np.ravel(D)[-1])
    for it in range(maxit):
        V = inv_V_vec(Es, D, sV, r, T)
        dv = np.diff(np.log(V)); sn = (np.std(dv, ddof=1) if vol is None else vol(dv)) * np.sqrt(ann)
        if not np.isfinite(sn) or sn <= 0: raise ValueError('sigmaV inválido')
        if abs(sn - sV) < tol: return V, sn, it + 1
        sV = sn if vol is None or it < 20 else 0.5 * (sV + sn)
    raise ValueError('não convergiu')

def kmv_2eq(E, D, sE, r, T=1.0):
    def F(x):
        V, s = np.exp(x[0]), np.exp(x[1]); c, d1 = bs_call(V, D, s, r, T)
        return [c / E - 1, norm.cdf(d1) * s * V / (sE * E) - 1]
    x, info, ok, msg = fsolve(F, [np.log(E + D), np.log(sE * E / (E + D))], full_output=True)
    if ok != 1: raise ValueError(msg)
    return np.exp(x[0]), np.exp(x[1])

def dd_pd(V, D, sV, m, T=1.0):
    """Distância ao default e PD: DD = (ln(V/D) + (m - σ_V²/2)·T)/(σ_V√T); PD = N(-DD). m = drift contínuo (r no risco-neutro)."""
    dd = (np.log(V / D) + (m - 0.5 * sV ** 2) * T) / (sV * np.sqrt(T))
    return dd, norm.cdf(-dd)
