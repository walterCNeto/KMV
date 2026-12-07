"""Validação contra Löffler & Posch, cap. 2 (dados em tests/data). Barreira = L diário, r diário (série), T = 1, anualização 260."""
import os, sys, numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import merton
from scipy.stats import norm

DATA = os.path.join(os.path.dirname(__file__), 'data')
T1 = pd.read_csv(os.path.join(DATA, 'loffler_posch_cap2_T1.csv')); T4 = pd.read_csv(os.path.join(DATA, 'loffler_posch_cap2_T4.csv'))
ANN, RT = 260, 1e-4
SE = np.std(np.diff(np.log(T4.close.values)), ddof=1) * np.sqrt(ANN)

def _iter():
    return merton.kmv_iter(T1.E.values, T1.L.values, SE, T1.r.values, 1.0, ANN)

def test_sigma_E_T4():
    assert SE == pytest.approx(0.4565247761, rel=RT)

def test_iterativo_T1():
    V, sV, _ = _iter()
    assert sV == pytest.approx(0.2841557535, rel=RT) and V[-1] == pytest.approx(75602.0864201, rel=RT)

def test_dd_pd_real_world_T3():
    V, sV, _ = _iter()
    dd, pd_ = merton.dd_pd(V[-1], T1.L.values[-1], sV, 0.0453642521, 1.0)
    assert dd == pytest.approx(1.3582233165, rel=RT) and pd_ == pytest.approx(0.0871964171, rel=RT)
    assert pd_ == pytest.approx(norm.cdf(-dd))

def test_2_equacoes_T5():
    V, sV = merton.kmv_2eq(26237.48, 51652.0, SE, T1.r.values[-1], 1.0)
    assert V == pytest.approx(76146.1216, rel=RT) and sV == pytest.approx(0.1577662202, rel=RT)

def test_iteracao_recupera_parametros_simulados():
    rng = np.random.default_rng(0); n, sV, D = 260, 0.25, 60.0
    V = 100 * np.exp(np.cumsum(rng.normal(0.0, sV / np.sqrt(ANN), n)))
    Es = np.array([merton.bs_call(v, D, sV, 0.06)[0] for v in V])
    assert merton.kmv_iter(Es, D, 0.5, 0.06, ann=ANN)[1] == pytest.approx(sV, abs=0.03)
