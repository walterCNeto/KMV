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

FATORES = ('log volume da emissão', 'log valor de mercado do emissor')

def liquidez(dias, snd, E_mercado, t_min=2.0, fracao=0.8):
    """Fator de liquidez/porte no ℓ: regressão, por dia do histórico, do resíduo em log (ln mercado − ln modelo) no volume emitido e no valor de mercado do emissor (dummy quando não há),
    com erro-padrão agrupado por emissor. dias: {data: saída de calibra_spread.aplica}. E_mercado: Series cnpj -> E. Um fator só entra se |t| >= t_min em `fracao` dos dias e o sinal for o
    mesmo em todos. Devolve (coeficientes por dia, resumo por fator)."""
    vol = snd.drop_duplicates('papel').set_index('papel').volume_emissao
    linhas = []
    for dia, x in sorted(dias.items()):
        u = x[x.na_estimacao & (x.spread_modelo_bps > 0) & (x.spread_mercado_bps > 0)]
        v = np.log(u.papel.map(vol).where(lambda s: s > 0).astype(float)); e = np.log(u.cnpj_kmv.map(E_mercado).where(lambda s: s > 0).astype(float))
        X = pd.DataFrame({FATORES[0]: (v - v.mean()).fillna(0), FATORES[1]: (e - e.mean()).fillna(0), 'sem valor de mercado': e.isna().astype(float),
                          'IPCA': (u.indexador == 'IPCA+').astype(float)}, index=u.index)
        X = sm.add_constant(X.loc[:, X.std() > 1e-8])
        fit = sm.OLS(np.log(u.spread_mercado_bps) - np.log(u.spread_modelo_bps), X).fit(cov_type='cluster', cov_kwds=dict(groups=pd.factorize(u.cnpj_kmv)[0]))
        linhas += [dict(data=f'{pd.Timestamp(dia):%Y-%m-%d}', fator=k, coef=fit.params[k], t=fit.tvalues[k], n=len(u), r2=fit.rsquared) for k in FATORES if k in X]
    D = pd.DataFrame(linhas)
    R = D.groupby('fator').agg(dias=('t', 'size'), coef_medio=('coef', 'mean'), coef_min=('coef', 'min'), coef_max=('coef', 'max'), t_medio=('t', 'mean'),
                               dias_significativos=('t', lambda t: int((t.abs() >= t_min).sum()))).reset_index()
    R['mantido'] = (R.dias_significativos >= fracao * R.dias) & (np.sign(R.coef_min) == np.sign(R.coef_max))
    return D, R
