"""Validação do Merton (Löffler & Posch, cap. 2). Os dados diários do exemplo não estão no repo; com os valores finais informados
(E_T = 62.715,57; L = 34.797; r = 0,060; σ_E = 0,457; m = 0,0454) o sistema de 2 equações NÃO reproduz V = 76.146,122 / σ_V = 0,158
(dá V ≈ 95.485 / σ_V ≈ 0,300), e DD = 1,358 não sai de V_T = 75.602,086, σ_V = 0,284 e L = 34.797. Esses testes ficam como xfail
até haver os dados/parâmetros originais; os demais validam as funções com barreira, r e anualização como argumentos."""
import os, sys, numpy as np, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import merton
from scipy.stats import norm

E, L, R, SE, M = 62715.57, 34797.0, 0.060, 0.457, 0.0454

def test_pd_do_livro():
    assert norm.cdf(-1.358) == pytest.approx(0.087, abs=1e-3)

def test_2eq_consistente_com_barreira_e_r_como_argumentos():
    V, s = merton.kmv_2eq(E, L, SE, R, T=1.0)
    c, d1 = merton.bs_call(V, L, s, R)
    assert c == pytest.approx(E, rel=1e-6)
    assert norm.cdf(d1) * s * V / E == pytest.approx(SE, rel=1e-6)

def test_iteracao_recupera_parametros_simulados():
    rng = np.random.default_rng(0); n, ann, r = 260, 260, 0.06 / 260 * 260
    sV = 0.25; V = 100 * np.exp(np.cumsum(rng.normal(0.0, sV / np.sqrt(ann), n))); D = 60.0
    Es = np.array([merton.bs_call(v, D, sV, r)[0] for v in V])
    _, s_est, _ = merton.kmv_iter(Es, D, 0.5, r, ann=ann)
    assert s_est == pytest.approx(sV, abs=0.03)

def test_dd_pd_formula():
    dd, pd_ = merton.dd_pd(75602.086, L, 0.284, M)
    assert dd == pytest.approx((np.log(75602.086 / L) + M - 0.284 ** 2 / 2) / 0.284, abs=1e-12) and pd_ == pytest.approx(norm.cdf(-dd))

@pytest.mark.xfail(reason='dados do exemplo do livro indisponíveis; valores informados são inconsistentes entre si', strict=True)
def test_livro_2eq():
    V, s = merton.kmv_2eq(E, L, SE, R)
    assert V == pytest.approx(76146.122, abs=1e-3) and s == pytest.approx(0.158, abs=1e-3)

@pytest.mark.xfail(reason='DD = 1,358 exige a barreira original do exemplo', strict=True)
def test_livro_dd_pd():
    dd, p = merton.dd_pd(75602.086, L, 0.284, M)
    assert dd == pytest.approx(1.358, abs=1e-3) and p == pytest.approx(0.087, abs=1e-3)
