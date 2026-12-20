"""Formatação pt-BR (milhar com ponto, decimal com vírgula) para a exibição no app. Não altera os dados: só texto.
Relatório semanal e planilha não usam este módulo (ficam com 3 casas)."""
import math, re
import numpy as np

MENOS = '−'   # sinal de menos tipográfico
VAZIO = '–'


def _nulo(x):
    try: return x is None or not math.isfinite(float(x))
    except (TypeError, ValueError): return True


def _br(s):
    """'1,234.50' (en-US) -> '1.234,50' (pt-BR)."""
    return s.replace(',', '\0').replace('.', ',').replace('\0', '.')


def _fmt(x, c):
    """Número com c casas, milhar com ponto e decimal com vírgula; negativos com sinal de menos. -0,00 vira 0,00."""
    s = _br(f'{abs(x):,.{c}f}')
    return (MENOS if x < 0 and re.search('[1-9]', s) else '') + s


def num(x, c=2):
    """num(1.0312) -> '1,03'."""
    return VAZIO if _nulo(x) else _fmt(float(x), c)


def brl(x):
    """Escolhe a escala sozinho: >= 1e9 -> 'R$ 12,35 bi'; >= 1e6 -> 'R$ 845,20 mi'; senão 'R$ 12.345,67'.
    A escala considera o valor já arredondado: 999.999.999 vira 'R$ 1,00 bi' (e não 'R$ 1.000,00 mi')."""
    if _nulo(x): return VAZIO
    x = float(x); a = abs(x)
    if round(a / 1e6, 2) >= 1000: return f'R$ {_fmt(x / 1e9, 2)} bi'
    if round(a, 2) >= 1e6: return f'R$ {_fmt(x / 1e6, 2)} mi'
    return f'R$ {_fmt(x, 2)}'


def pct(p):
    """Fração -> '42,40%'. 0 < p < 0,0001 -> '< 0,01%'; p > 0,9999 -> '> 99,99%'."""
    if _nulo(p): return VAZIO
    p = float(p)
    if 0 < p < 0.0001: return '< 0,01%'
    if 0.9999 < p <= 1: return '> 99,99%'      # acima de 1 não é probabilidade (ex.: σ_E = 253%): formata normalmente
    return _fmt(100 * p, 2) + '%'


def pd_igual(rotulo, p):
    """'PD = 42,40%'; nos extremos ('< 0,01%', '> 99,99%') sem o '=': 'PD < 0,01%'."""
    s = pct(p)
    return f'{rotulo} {s}' if s[:1] in '<>' else f'{rotulo} = {s}'


def razao(x, c=2):
    """Razão com 'x': 1,03x."""
    return VAZIO if _nulo(x) else num(x, c) + 'x'


# ------------------------------------------------------------------ classificação das colunas
MONETARIAS = {'E', 'DP', 'V', 'PC', 'PNC', 'E_yahoo'}
# escores contábeis (src/escores.py): valores com 3 casas; taxas e intervalos das matrizes (src/matrizes.py) em %
ESCORES = {'altman_z', 'altman_zl', 'altman_zll', 'altman_zem', 'springate', 'zmijewski', 'kanitz', 'z_estab', 'z_estab_roa_trim', 'auc', 'rho'}
_PCT_MZ = {'taxa', 'wilson_inf', 'wilson_sup', 'pct_linha', 'taxa_observada_P', 'PD_RN_media_Q', 'PD_RN_media', 'PD_RN_mediana', 'PD_RN_p25', 'PD_RN_p75',
           'PD_RW_media', 'PD_RW_mediana', 'PD_RW_p25', 'PD_RW_p75', 'IC 95% (Wilson)'}
_PCT = re.compile(r'^(PD_RN.*|PD_RW.*|EDF|EDF_DD_Z|edf_ultima|PD_comparação|ΔPD_.*|sigma_E.*|sigma_V.*|mu_.*|m_CAPM|CDI|r|pct_pregoes|prêmio|premio|percentil|antes|variação)$')
_NUM = re.compile(r'^(DD|DD_RW|DD.*mediana|beta_V|razao_yahoo_cvm|pvpa_.*|fator_qtd_yahoo|P/VPA.*)$')


def tipo_coluna(nome):
    """'brl' | 'pct' | 'razao' (DP/V) | 'esc' (escore, 3 casas) | 'num' | None para a coluna de resultado `nome` (nome técnico, sem rótulo)."""
    if nome in MONETARIAS: return 'brl'
    if nome in ESCORES: return 'esc'
    if nome in _PCT_MZ: return 'pct'
    if nome == 'alavancagem_DP_V': return 'razao'
    if _PCT.match(nome): return 'pct'
    if _NUM.match(nome): return 'num'
    return None


def esc3(x):
    """Escore contábil com 3 casas: 2,396 (pt-BR)."""
    return num(x, 3)


FUNCOES = {'brl': brl, 'pct': pct, 'razao': razao, 'num': num, 'esc': esc3}


def formatadores(colunas):
    """Dicionário {coluna: função} para pandas Styler.format, só com as colunas classificadas."""
    return {c: FUNCOES[t] for c in colunas if (t := tipo_coluna(c))}


# rótulos de cabeçalho com a unidade (a coluna formatada já traz R$ mi/bi ou %)
ROTULOS = {'EDF': 'EDF (%)', 'edf_ultima': 'EDF congelada (%)', 'data_edf_ultima': 'Data da EDF congelada', 'data_ultimo_negocio': 'Último negócio', 'EDF_DD_Z': 'EDF com Z″-EM (%)', 'sigma_E': 'σ_E (%)', 'sigma_V': 'σ_V (%)', 'PD_RN': 'PD_RN (%)', 'PD_RW': 'PD_RW (%)', 'alavancagem_DP_V': 'DP/V', 'beta_V': 'β_V',
           'PD_comparação': 'PD comparação (%)', 'ΔPD_RN': 'ΔPD_RN (%)', 'ΔPD_RW': 'ΔPD_RW (%)', 'fator_qtd_yahoo': 'Fator qtd Yahoo/CVM',
           'razao_yahoo_cvm': 'Razão Yahoo/CVM', 'pvpa_cvm': 'P/VPA (CVM)', 'pvpa_yahoo': 'P/VPA (Yahoo)', 'percentil': 'Percentil (%)',
           'antes': 'Antes (%)', 'variação': 'Variação (%)', 'qtd_yahoo': 'Qtd substituída (Yahoo)', 'PD_RN_mediana': 'PD_RN mediana (%)',
           'PD_RW_mediana': 'PD_RW mediana (%)', 'DD_mediana': 'DD mediana', 'DD_RW_mediana': 'DD_RW mediana'}


def auto(x):
    """Coluna float sem classificação: inteiros sem casas, o resto com 2."""
    if _nulo(x): return VAZIO
    return num(x, 0 if float(x) == round(float(x)) else 2)


def exato(x, tipo):
    """Valor exato para tooltip: 'brl' -> 'R$ 4.231.045.123,45'; 'pct' -> '42,398190%'; demais -> 6 casas."""
    if _nulo(x): return VAZIO
    if tipo == 'brl': return 'R$ ' + num(x, 2)
    if tipo == 'pct': return num(100 * float(x), 6) + '%'
    return num(x, 6)
