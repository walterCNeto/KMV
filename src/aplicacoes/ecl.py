"""ECL da Res. CMN 4.966 para o banking book. Carteira de empréstimos PJ em layout fixo (layout_carteira.md): a sintética fica no repo; a real fica fora do git, no caminho da variável
de ambiente KMV_CARTEIRA. Estágio 3: default em curso ou contrato marcado como problemático; 2: piora de PIORA_GRAUS ou mais graus da escala mestra desde a originação, ou EDF ≥
EDF_ESTAGIO2; 1: demais. ECL = Σ PD marginal (P) × LGD × EAD amortizada × desconto pela taxa efetiva; 12 meses no estágio 1, vida inteira no 2; LGD × EAD no 3.
Forward-looking: cenários que deslocam a PD em probit, N(N⁻¹(PD(t)) + δ), ponderados pelos pesos (a ligação macro formal, credrisk cap. 4, fica para depois)."""
import os
import numpy as np, pandas as pd
from scipy.stats import norm

AQUI = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(AQUI))
SINTETICA = os.path.join(AQUI, 'carteira_sintetica.csv')
PIORA_GRAUS = 2
EDF_ESTAGIO2 = 0.06
CENARIOS = {'base': (0.0, 0.60), 'otimista': (-0.25, 0.20), 'adverso': (0.40, 0.20)}      # (δ em probit, peso)
COLUNAS = ['contrato', 'cnpj', 'saldo', 'taxa', 'indexador', 'sistema', 'periodicidade_meses', 'vencimento', 'garantia', 'data_originacao', 'grau_originacao']
OPCIONAIS = ['edf_originacao', 'problematico']
INDEXADORES, SISTEMAS = ('CDI', 'IPCA', 'PRE'), ('bullet', 'sac', 'price')
ESPECIES = ('quirografaria', 'garantia_real', 'flutuante', 'subordinada')
GRAUS = tuple(pd.read_csv(os.path.join(os.path.dirname(AQUI), 'escala_mestra.csv')).grau)     # ratings da escala mestra

def valida(C, data=None):
    """Confere o layout; devolve a carteira tipada ou levanta ValueError com todos os problemas."""
    falta = [c for c in COLUNAS if c not in C]
    if falta: raise ValueError(f'carteira: faltam colunas {falta}')
    C = C.copy(); E = []
    for c in ('saldo', 'taxa', 'periodicidade_meses'): C[c] = pd.to_numeric(C[c], errors='coerce')
    for c in ('vencimento', 'data_originacao'): C[c] = pd.to_datetime(C[c], format='%Y-%m-%d', errors='coerce')
    C['cnpj'] = C.cnpj.fillna('').astype(str).str.replace(r'\D', '', regex=True)
    regras = {'contrato repetido ou vazio': C.contrato.isna() | C.contrato.duplicated(), 'cnpj sem 14 dígitos': C.cnpj.str.len() != 14, 'saldo não positivo': ~(C.saldo > 0),
              'taxa fora de [-10, 100] % a.a.': ~C.taxa.between(-10, 100), f'indexador fora de {INDEXADORES}': ~C.indexador.isin(INDEXADORES), f'sistema fora de {SISTEMAS}': ~C.sistema.isin(SISTEMAS),
              'periodicidade_meses não positiva': ~(C.periodicidade_meses >= 1), 'vencimento inválido': C.vencimento.isna(), f'garantia fora de {ESPECIES}': ~C.garantia.isin(ESPECIES),
              'data_originacao inválida': C.data_originacao.isna(), f'grau_originacao fora de {GRAUS[0]}..{GRAUS[-1]}': ~C.grau_originacao.isin(GRAUS)}
    if data is not None: regras['vencido na data-base'] = C.vencimento <= pd.Timestamp(data)
    for nome, m in regras.items():
        if m.any(): E.append(f'{nome}: linhas {list(np.flatnonzero(m.values)[:5] + 2)} ({int(m.sum())})')
    if E: raise ValueError('carteira: ' + '; '.join(E))
    C['problematico'] = pd.to_numeric(C['problematico'], errors='coerce').fillna(0).astype(int) if 'problematico' in C else 0
    return C

def carrega(data=None, caminho=None):
    """(carteira validada, é sintética). Caminho: argumento, KMV_CARTEIRA ou a sintética do repo. Carteira real dentro da pasta do repo é recusada (iria para o git)."""
    f = caminho or os.environ.get('KMV_CARTEIRA') or SINTETICA
    sint = os.path.abspath(f) == os.path.abspath(SINTETICA)
    if not sint and os.path.abspath(f).lower().startswith(os.path.abspath(REPO).lower() + os.sep): raise ValueError('a carteira real deve ficar fora da pasta do repositório (KMV_CARTEIRA)')
    return valida(pd.read_csv(f, dtype=str), data), sint

def instrumento(x, data):
    """Contrato -> instrumento de preco.py. Datas: do vencimento para trás, a cada periodicidade_meses; amortização do saldo por sistema (price: prestação constante na taxa do contrato,
    que no CDI e no IPCA é o spread)."""
    data = pd.Timestamp(data); per = int(x.periodicidade_meses)
    meses = (x.vencimento.year - data.year) * 12 + (x.vencimento.month - data.month)
    datas = [d for d in (x.vencimento - pd.DateOffset(months=per * k) for k in range(meses // per, -1, -1)) if d > data]
    n = len(datas); i = (1 + x.taxa / 100) ** (per / 12) - 1
    if x.sistema == 'bullet': a = np.r_[np.zeros(n - 1), x.saldo]
    elif x.sistema == 'sac' or abs(i) < 1e-12: a = np.full(n, x.saldo / n)
    else:
        pmt = x.saldo * i / (1 - (1 + i) ** -n); a = (pmt - x.saldo * i) * (1 + i) ** np.arange(n)
    antes = x.saldo - np.r_[0, np.cumsum(a)[:-1]]
    E = pd.DataFrame(dict(data=datas, juros=True, amort=np.clip(a / antes, 0, 1), base='VNA', vencimento=[False] * (n - 1) + [True]))
    idx = {'CDI': 'DI+', 'IPCA': 'IPCA+', 'PRE': 'PRE'}[x.indexador]
    return dict(indexador=idx, saldo=float(x.saldo), acumulado=1.0, p=1.0, c=x.taxa / 100, vne=float(x.saldo), eventos=E)

def estagio(grau, grau_originacao, edf, em_default=False, problematico=False, piora=PIORA_GRAUS, edf_min=EDF_ESTAGIO2):
    if em_default or problematico or grau == 'D': return 3
    if isinstance(grau_originacao, str) and GRAUS.index(grau) - GRAUS.index(grau_originacao) >= piora: return 2
    return 2 if edf >= edf_min else 1

def desloca(p, delta):
    return norm.cdf(norm.ppf(np.clip(p, 1e-12, 1 - 1e-12)) + delta)

def ecl_fluxo(t, saldo_antes, df, pd_acum, lgd, horizonte=np.inf):
    """Σ [PD(t_i) − PD(t_{i−1})] × LGD × EAD_i × DF_i até o horizonte (anos). t: datas dos pagamentos; df: função t -> fator; pd_acum: função t -> PD acumulada."""
    t = np.asarray(t, float); ead = np.asarray(saldo_antes, float)
    ini = np.r_[0.0, t[:-1]]; m = ini < horizonte; fim = np.minimum(t, horizonte)[m]
    ac = lambda x: np.where(x > 0, pd_acum(np.maximum(x, 1e-9)), 0.0)
    return float(np.sum((ac(fim) - ac(ini[m])) * lgd * ead[m] * df(fim)))

def ecl(t, saldo_antes, df, pd_acum, lgd, est, ead0, cenarios=CENARIOS):
    """{cenário: ECL, 'ponderada': Σ peso × ECL, 'ecl_12m', 'ecl_vida'} (as duas últimas no cenário ponderado)."""
    out = {}; h12 = lifet = 0.0
    for nome, (delta, peso) in cenarios.items():
        p = lambda x, d=delta: desloca(pd_acum(x), d)
        if est == 3: a = b = lgd * ead0
        else: a, b = ecl_fluxo(t, saldo_antes, df, p, lgd, 1.0), ecl_fluxo(t, saldo_antes, df, p, lgd)
        out[nome] = a if est == 1 else b; h12 += peso * a; lifet += peso * b
    out['ponderada'] = sum(peso * out[n] for n, (_, peso) in cenarios.items()); out['ecl_12m'] = h12; out['ecl_vida'] = lifet
    return out

def gera_sintetica(E, data, n=200, semente=4966):
    """Base sintética com CNPJs do KMV (E: cnpj, grau). Só para teste e demonstração: nenhum contrato é real."""
    rng = np.random.default_rng(semente); data = pd.Timestamp(data); E = E[E.cnpj.notna()].reset_index(drop=True)
    i = rng.choice(len(E), n, replace=True); g = [GRAUS.index(x) if x in GRAUS else len(GRAUS) - 1 for x in E.grau.values[i]]
    orig = [GRAUS[int(np.clip(k - rng.choice([-1, 0, 0, 0, 1, 2, 3, 4], p=[.1, .25, .2, .15, .12, .08, .06, .04]), 0, len(GRAUS) - 1))] for k in g]
    idx = rng.choice(INDEXADORES, n, p=[.7, .2, .1])
    taxa = np.where(idx == 'PRE', rng.uniform(13, 19, n), np.where(idx == 'IPCA', rng.uniform(6, 10, n), rng.uniform(1, 5, n)))
    prazo = rng.integers(6, 85, n); idade = rng.integers(3, 48, n)
    return pd.DataFrame(dict(contrato=[f'SINT{k:04d}' for k in range(1, n + 1)], cnpj=E.cnpj.values[i], saldo=np.round(np.exp(rng.normal(np.log(8e6), 1.0, n)), -3), taxa=np.round(taxa, 2),
                             indexador=idx, sistema=rng.choice(SISTEMAS, n, p=[.3, .4, .3]), periodicidade_meses=rng.choice([1, 3, 6], n, p=[.6, .25, .15]),
                             vencimento=[f'{data + pd.DateOffset(months=int(m)):%Y-%m-%d}' for m in prazo], garantia=rng.choice(ESPECIES, n, p=[.55, .3, .1, .05]),
                             data_originacao=[f'{data - pd.DateOffset(months=int(m)):%Y-%m-%d}' for m in idade], grau_originacao=orig))
