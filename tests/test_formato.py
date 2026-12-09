"""Testes de src/formato.py (formatação pt-BR do app)."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from formato import brl, pct, num, razao, auto, exato, tipo_coluna, formatadores, MENOS

def test_brl_escalas():
    assert brl(12.35e9) == 'R$ 12,35 bi'
    assert brl(845.2e6) == 'R$ 845,20 mi'
    assert brl(12345.67) == 'R$ 12.345,67'
    assert brl(0) == 'R$ 0,00'
    assert brl(1e9) == 'R$ 1,00 bi' and brl(1e6) == 'R$ 1,00 mi'

def test_brl_borda_999():
    assert brl(999_999_999) == 'R$ 1,00 bi'          # arredonda para a escala de cima
    assert brl(999_994_999) == 'R$ 999,99 mi'
    assert brl(999_999.999) == 'R$ 1,00 mi'
    assert brl(999_999.99) == 'R$ 999.999,99'
    assert brl(1_000_000_000) == 'R$ 1,00 bi'

def test_brl_negativo_e_nan():
    assert brl(-2.5e9) == f'R$ {MENOS}2,50 bi'
    assert brl(-1500.5) == f'R$ {MENOS}1.500,50'
    for v in (np.nan, None, np.inf, pd.NA): assert brl(v) == '–'

def test_pct():
    assert pct(0.424) == '42,40%'
    assert pct(0) == '0,00%'
    assert pct(1e-6) == '< 0,01%'
    assert pct(0.99999) == '> 99,99%'
    assert pct(1.0) == '> 99,99%'
    assert pct(0.0001) == '0,01%' and pct(0.9999) == '99,99%'
    assert pct(2.5304) == '253,04%'
    assert pct(-0.052) == f'{MENOS}5,20%'
    assert pct(3.4e-18) == '< 0,01%'
    assert pct(np.nan) == '–' and pct(None) == '–'

def test_num():
    assert num(1.0312) == '1,03'
    assert num(0) == '0,00'
    assert num(-2.969) == f'{MENOS}2,97'
    assert num(-0.0001) == '0,00'                    # sem "−0,00"
    assert num(1234567.891, 1) == '1.234.567,9'
    assert num(8.619, 3) == '8,619'
    assert num(np.nan) == '–'
    assert razao(1.0312) == '1,03x' and razao(np.nan) == '–'

def test_classificacao():
    for c in ('E', 'DP', 'V', 'PC', 'PNC', 'E_yahoo'): assert tipo_coluna(c) == 'brl'
    for c in ('PD_RN', 'PD_RW', 'sigma_E', 'sigma_E_bruta', 'sigma_E_robusta', 'sigma_V', 'sigma_V_iter', 'mu_CAPM', 'm_CAPM', 'CDI', 'r', 'pct_pregoes', 'prêmio'):
        assert tipo_coluna(c) == 'pct', c
    for c in ('DD', 'DD_RW', 'beta_V', 'razao_yahoo_cvm', 'pvpa_cvm', 'pvpa_yahoo'): assert tipo_coluna(c) == 'num', c
    assert tipo_coluna('alavancagem_DP_V') == 'razao'
    assert tipo_coluna('empresa') is None and tipo_coluna('flags') is None
    assert set(formatadores(['E', 'empresa', 'DD'])) == {'E', 'DD'}

def test_styler_ordenacao_numerica():
    df = pd.DataFrame({'E': [9e8, 2e9, 5e6], 'PD_RN': [0.5, 1e-9, 0.99999]})
    st = df.style.format(formatadores(df.columns))
    assert df.sort_values('E').E.tolist() == [5e6, 9e8, 2e9]          # os dados continuam numéricos
    import html; h = html.unescape(st.to_html())
    assert 'R$ 2,00 bi' in h and '> 99,99%' in h and '< 0,01%' in h

def test_auto_e_exato():
    assert auto(11.0) == '11' and auto(1234.5) == '1.234,50' and auto(np.nan) == '–'
    assert exato(4231045123.456, 'brl') == 'R$ 4.231.045.123,46'
    assert exato(0.4239819, 'pct') == '42,398190%'
    assert exato(8.618999, 'num') == '8,618999' and exato(np.nan, 'pct') == '–'


def test_escores_com_3_casas_e_taxas_em_pct():
    from formato import esc3
    assert esc3(2.39645) == '2,396' and esc3(-1234.5678) == f'{MENOS}1.234,568' and esc3(None) == '–'
    assert tipo_coluna('altman_zll') == 'esc' and tipo_coluna('z_estab_roa_trim') == 'esc' and tipo_coluna('taxa') == 'pct' and tipo_coluna('wilson_sup') == 'pct'
    assert pct(0.0166) == '1,66%'
