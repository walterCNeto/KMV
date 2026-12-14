"""Diagnóstico do resíduo (mercado − modelo) dentro do emissor, para emissores com 3 papéis ou mais: dispersão e regressão dos desvios da média do emissor em duration, indexador,
espécie, amortização e resgate antecipado (erros-padrão agrupados por emissor)."""
import numpy as np, pandas as pd
import statsmodels.api as sm

def amostra_intra(d, n_min=3):
    x = d[d.na_estimacao & d.residuo_bps.notna()]
    return x[x.groupby('cnpj_kmv').papel.transform('size') >= n_min].copy()

def dispersao(d, papeis=None):
    """Raiz do desvio quadrático médio do resíduo em torno da média do emissor (bps). papeis: restringe à mesma lista (comparação antes × depois)."""
    x = amostra_intra(d)
    if papeis is not None: x = x[x.papel.isin(papeis)]
    dev = x.residuo_bps - x.groupby('cnpj_kmv').residuo_bps.transform('mean')
    return dict(n=len(x), emissores=int(x.cnpj_kmv.nunique()), dispersao_bps=float(np.sqrt(np.mean(dev ** 2))), mediana_abs_bps=float(dev.abs().median()))

def regressao(d):
    """Coeficientes (bps) do resíduo sobre as características, com efeito fixo de emissor. DataFrame(variavel, coef, erro_padrao, t)."""
    x = amostra_intra(d)
    V = pd.DataFrame({'duration (anos)': x.duration_anos, 'IPCA+': (x.indexador == 'IPCA+').astype(float), 'prefixada': (x.indexador == 'PRE').astype(float),
                      'garantia real': (x.especie == 'garantia_real').astype(float), 'flutuante': (x.especie == 'flutuante').astype(float),
                      'amortiza': (x.amortizacao == 'amortiza').astype(float), 'resgate antecipado': x.resgate_antecipado.astype(float)}, index=x.index)
    w = lambda s: s - s.groupby(x.cnpj_kmv).transform('mean')
    W = V.apply(w); W = W.loc[:, W.std() > 1e-8]      # só o que varia dentro de algum emissor
    fit = sm.OLS(w(x.residuo_bps), W).fit(cov_type='cluster', cov_kwds=dict(groups=pd.factorize(x.cnpj_kmv)[0]))
    return pd.DataFrame(dict(variavel=W.columns, coef=fit.params.values, erro_padrao=fit.bse.values, t=fit.tvalues.values))
