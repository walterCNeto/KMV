"""Ponte com o pacote do curso Löffler & Posch (`credrisk`, repo walterCNeto/Posch). Adaptadores finos: convertem as estruturas do KMV (resultado_, series_, kmv_painel,
eventos_credito) nos argumentos das funções do curso e devolvem o que elas devolvem. Sem lógica nova: toda conta vem do curso. API usada por capítulo em docs/mapa_literatura.md."""
import numpy as np, pandas as pd

from credrisk.scoring import logit as _c1
from credrisk.structural import merton as _c2
from credrisk.transition import matrizes as _c3
from credrisk.correlation import vasicek as _c6
from credrisk.portfolio import montecarlo as _c7
from credrisk.validation import rating as _c8
from credrisk.pricing import cds as _c10
from credrisk.structured import cdo as _c11
from credrisk.regcap import irb as _c12

# ------------------------------------------------------------------ cap. 1: logit
def logit(dados, preditores, alvo='y', cluster=None):
    """Cap. 1 `scoring.logit.ajustar`: logit com erro-padrão agrupado opcional (cluster = coluna, p.ex. 'cnpj'). dados: DataFrame com alvo 0/1 e preditores."""
    return _c1.ajustar(dados, list(preditores), alvo=alvo, cluster=cluster)

# ------------------------------------------------------------------ cap. 2: Merton
def merton_iterativo(E, L, r, T=1.0, dias_ano=260, tolerancia=1e-8):
    """Cap. 2 `structural.merton.estimar_iterativo`. E: série do valor de mercado do capital (ex.: coluna E_t de series_<data>.parquet de uma companhia); L, r: escalares ou séries
    com um valor por dia, como na planilha do livro."""
    serie = lambda x: float(x) if np.ndim(x) == 0 else np.asarray(x, float)
    return _c2.estimar_iterativo(np.asarray(E, float), serie(L), serie(r), T, dias_ano, tolerancia=tolerancia)

def merton_dd_pd(V, L, mu, sigma_V, T=1.0):
    """Cap. 2 `distancia_ao_default` e `pd_merton`: (DD, PD = N(−DD)); mu = deriva física (ou r, para a PD neutra ao risco)."""
    return _c2.distancia_ao_default(V, L, mu, sigma_V, T), _c2.pd_merton(V, L, mu, sigma_V, T)

# ------------------------------------------------------------------ cap. 3: transição
def matriz_cohort(historico, rotulos, anos, passo=1.0, censura=True):
    """Cap. 3 `transition.matrizes.matriz_cohort`. historico: colunas ID, Data (anos), Estado (índice em `rotulos`, o último é o default absorvente). Com censura, depois da última
    linha da companhia o estado é desconhecido e ela sai do denominador."""
    return _c3.matriz_cohort(historico, anos=anos, passo=passo, estados=rotulos, censura=censura)

def gerador(historico, rotulos, anos, censura=True):
    """Cap. 3 `transition.matrizes.gerador_duracao`: gerador Q = N_ij / T_i, com default absorvente; com censura, a exposição termina na última linha."""
    return _c3.gerador_duracao(historico, anos=anos, estados=rotulos, censura=censura)

def matriz_do_gerador(Q, rotulos, t=1.0):
    """Cap. 3 `matriz_do_gerador`: P(t) = exp(Q·t)."""
    return _c3.matriz_do_gerador(Q, t, estados=rotulos)

def pd_acumulada_gerador(Q, rotulos, horizontes):
    """Cap. 3 `pd_por_horizonte`: PD acumulada por estado e horizonte, pela exponencial do gerador."""
    return _c3.pd_por_horizonte(Q, list(horizontes), estados=rotulos)

# ------------------------------------------------------------------ cap. 6: correlação de default
def correlacao_default(defaults, n_obrigados):
    """Cap. 6 `correlation.vasicek.estimar_ml`: (PD, rho) de máxima verossimilhança a partir de defaults e nº de devedores por período (ex.: por ano do kmv_painel)."""
    return _c6.estimar_ml(np.asarray(defaults, float), np.asarray(n_obrigados, float))

def correlacao_momentos(taxas):
    """Cap. 6 `estimar_momentos`: (PD, rho) por momentos de uma série de taxas de default."""
    return _c6.estimar_momentos(np.asarray(taxas, float))

# ------------------------------------------------------------------ cap. 7: simulação de carteira
def simular_carteira(resultado, ead='DP', pd_col='EDF', lgd=0.6, rho=0.2, n_simulacoes=50000, semente=42):
    """Cap. 7 `portfolio.montecarlo.simular_perdas`. resultado: resultado_<data>.csv (status analisada com `pd_col`); EAD = coluna `ead`; LGD e rho constantes (parâmetros)."""
    a = resultado[(resultado.status == 'analisada') & resultado[pd_col].notna() & resultado[ead].notna()]
    cart = pd.DataFrame(dict(EAD=a[ead].astype(float).values, PD=a[pd_col].astype(float).values, LGD=float(lgd), RHO=float(rho)))
    return _c7.simular_perdas(cart, n_simulacoes=n_simulacoes, semente=semente)

# ------------------------------------------------------------------ cap. 8: validação
def auc(escore, alvo): return _c8.auc(escore, alvo)

def validacao(pd_prevista, alvo, grade=None, escore=None):
    """Cap. 8: dict com AUC e AR (CAP), Brier, Hosmer-Lemeshow e, se `grade` vier, o teste binomial por grade (DataFrame). escore: padrão = pd_prevista (maior = mais arriscado)."""
    p = np.asarray(pd_prevista, float); y = np.asarray(alvo, float); e = p if escore is None else np.asarray(escore, float)
    S = dict(auc=_c8.auc(e, y), ar=_c8.razao_de_acuracia(e, y), brier=_c8.brier(p, y), hl=_c8.hosmer_lemeshow(p, y), cap=_c8.curva_cap(e, y))
    if grade is not None:
        d = pd.DataFrame(dict(Grade=np.asarray(grade), Default=y, PD_atribuida=p)); S['binomial'] = _c8.teste_binomial_por_grade(d)
    return S

# ------------------------------------------------------------------ cap. 10: CDS
def hazard_de_cds(prazos, spreads, taxa, recuperacao=0.40, por_ano=4):
    """Cap. 10 `pricing.cds.bootstrap_hazards`: curva de hazard a partir de spreads de CDS (decimais)."""
    return _c10.bootstrap_hazards(np.asarray(prazos, float), np.asarray(spreads, float), taxa, recuperacao, por_ano)

def spread_cds(prazo, vertices, hazards, taxa, recuperacao=0.40, por_ano=4):
    """Cap. 10 `pricing.cds.spread_justo`: spread par do CDS para uma curva de hazard por trechos (taxa de desconto contínua)."""
    return _c10.spread_justo(float(prazo), np.asarray(hazards, float), np.asarray(vertices, float), taxa, recuperacao, por_ano)

# ------------------------------------------------------------------ cap. 11: tranche
def tranches_gaussiana(pd_inc, rho, lgd=0.6, estrutura=None):
    """Cap. 11 `structured.cdo.tabela_tranches`: perda esperada por tranche na cópula gaussiana de um fator (LHP)."""
    return _c11.tabela_tranches(pd_inc, rho, lgd, estrutura)

# ------------------------------------------------------------------ cap. 12: IRB
def irb(pd_i, lgd=0.45, classe='corporate', maturidade=2.5):
    """Cap. 12 `regcap.irb.requerimento_capital` (K por unidade de EAD) e `correlacao_prescrita`: (K, R)."""
    return _c12.requerimento_capital(pd_i, lgd, classe, maturidade), _c12.correlacao_prescrita(pd_i, classe)
