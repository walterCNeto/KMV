"""Validação do painel trimestral do KMV (saida/historico/kmv_painel.parquet): cobertura, AUC contra o default em 12 meses ao lado dos escores contábeis do E2 na mesma amostra,
taxa observada por faixa de PD_RN com intervalo de Wilson e razão Q/P, trajetória de casos conhecidos e consistência com a rodada diária. Saídas em saida/historico/kmv_painel_*.csv e .txt."""
import glob, os, re, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matrizes as mz, escores as es

ESC_COMUNS = ['altman_zl', 'altman_zll', 'altman_zem', 'springate', 'zmijewski', 'kanitz']   # escores contábeis que não dependem de preço de mercado
CASOS = {'Americanas': 'AMER', 'Oi': 'OIBR', 'Light': 'LIGT', 'Gol': 'GOLL', 'Azul': 'AZUL'}  # raiz do ticker
NOMES = {'altman_zl': "Altman Z'", 'altman_zll': "Altman Z''", 'altman_zem': "Altman Z''-EM", 'springate': 'Springate', 'zmijewski': 'Zmijewski', 'kanitz': 'Kanitz', 'altman_z': 'Altman Z'}

def cobertura(P):
    """Por data: companhias na amostra (listadas, não financeiras, fora de episódio), com KMV estimado, % e defaults em 12 meses."""
    g = P.groupby('data')
    C = pd.DataFrame({'companhias': g.size(), 'com_kmv': g.apply(lambda x: int((x.status == 'analisada').sum())),
                      'defaults_12m': g.apply(lambda x: int((x.default_12m == 1).sum())), 'rotuladas': g.apply(lambda x: int(x.default_12m.notna().sum()))})
    C['pct_kmv'] = C.com_kmv / C.companhias
    return C.reset_index()

def junta_escores(A, E):
    """Anexa a A (linhas analisadas) os escores do E2 do balanço vigente em t (cnpj × data_balanco = dt_refer)."""
    cols = ['cnpj', 'data_balanco'] + [c for c in ESC_COMUNS + ['altman_z'] if c in E]
    return A.merge(E[cols].drop_duplicates(['cnpj', 'data_balanco']), left_on=['cnpj', 'dt_refer'], right_on=['cnpj', 'data_balanco'], how='left')

def auc_painel(A):
    """AUC de DD, PD_RN, PD_RW e dos escores contra o default em 12 meses: na amostra própria de cada medida e na interseção companhia × data (todas as medidas disponíveis).
    A: linhas analisadas com default_12m conhecido e as colunas de escores. Retorna DataFrame (medida, n, defaults, auc_propria, n_inter, auc_inter)."""
    med = {'DD': -A.DD, 'PD_RN': A.PD_RN, 'PD_RW': A.PD_RW}
    for k in ESC_COMUNS + ['altman_z']:
        if k in A: med[NOMES[k]] = A[k] * mz.RISCO[k]
    med = pd.DataFrame(med); y = A.default_12m.astype(bool)
    comum = med.drop(columns=[NOMES['altman_z']], errors='ignore').notna().all(axis=1)       # o Altman Z original só existe com preço na data (amostra bem menor)
    L = []
    for nome in med:
        ok = med[nome].notna(); inter = ok & comum if nome != NOMES['altman_z'] else ok & med[['DD', 'PD_RN']].notna().all(axis=1)
        L.append(dict(medida=nome, n=int(ok.sum()), defaults=int(y[ok].sum()), auc_propria=mz.auc(y[ok], med[nome][ok]), n_inter=int(inter.sum()), defaults_inter=int(y[inter].sum()),
                      auc_inter=mz.auc(y[inter], med[nome][inter])))
    return pd.DataFrame(L)

def taxa_por_faixa(A):
    """Taxa de default observada (P) por faixa de PD_RN com Wilson, PD_RN média da faixa (Q) e razão Q/P."""
    f = A.PD_RN.map(mz._faixa); L = []
    for _, _, nome in mz.FAIXAS_PD:
        g = A[f == nome]; n = len(g); k = int(g.default_12m.sum()); lo, hi = mz.wilson(k, n); p = k / n if n else np.nan; q = g.PD_RN.mean() if n else np.nan
        L.append(dict(faixa=nome, n=n, defaults=k, taxa_P=p, wilson_inf=lo, wilson_sup=hi, PD_RN_media_Q=q, razao_Q_sobre_P=q / p if p and p > 0 else np.nan, aviso=f'n<{mz.N_MIN}' if n < mz.N_MIN else ''))
    return pd.DataFrame(L)

def trajetoria(P, I, ini='2021-03-31', fim='2023-12-31'):
    """DD e PD_RN trimestrais dos casos conhecidos (tabela larga: data × caso × variável). I: intervalos (cnpj, ticker)."""
    P = P[(P.data >= ini) & (P.data <= fim)]; L = []
    for nome, raiz in CASOS.items():
        cn = set(I.cnpj[I.ticker.str[:4] == raiz])
        for r in P[P.cnpj.isin(cn)].itertuples(): L.append(dict(data=r.data, caso=nome, DD=r.DD, PD_RN=r.PD_RN, status=r.status, motivo=r.motivo))
    return pd.DataFrame(L)

def consistencia(P, hist, data=None):
    """Compara o painel da última data com a rodada diária mais próxima (resultado_<data>.csv): mediana da diferença de DD e de |DD|."""
    data = pd.Timestamp(data or P.data.max())
    fs = {pd.Timestamp(re.search(r'(\d{4}-\d{2}-\d{2})', f).group(1)): f for f in glob.glob(os.path.join(hist, 'resultado_????-??-??.csv'))}
    if not fs: return None
    dd = min(fs, key=lambda d: abs((d - data).days)); R = pd.read_csv(fs[dd], dtype={'cnpj': str}); R = R[R.status == 'analisada'].drop_duplicates('cnpj')
    X = P[(P.data == data) & (P.status == 'analisada')].merge(R[['cnpj', 'DD', 'PD_RN', 'E']], on='cnpj', suffixes=('', '_diario'))
    d = X.DD - X.DD_diario
    return dict(data_painel=data.date(), rodada_diaria=dd.date(), n=len(X), mediana_dif_DD=float(d.median()), mediana_abs_dif_DD=float(d.abs().median()), p25=float(d.quantile(.25)), p75=float(d.quantile(.75)),
                spearman=float(X.DD.corr(X.DD_diario, method='spearman')), mediana_razao_E=float((X.E / X.E_diario).median()) if 'E_diario' in X else float('nan'))

def consistencia_controlada(base, P, hist, data=None, ctx=None):
    """Comparação controlada com a rodada diária mais próxima: refaz o KMV do painel na data com o balanço (DP) e a quantidade de ações da rodada diária (mesmos insumos), com os preços do Yahoo
    até a data do painel e o CDI da data. Isola o que vem da fonte (balanço point-in-time, FRE, preços) do que vem de o mercado ter andado entre a data do painel e a da rodada.
    Retorna dict: n; mediana (e |.|) da diferença de DD controlado − painel (efeito das fontes) e controlado − diária (efeito do tempo); idem sem companhias com evento de quantidade na janela."""
    import kmv_painel as kp
    data = pd.Timestamp(data or P.data.max())
    fs = {pd.Timestamp(re.search(r'(\d{4}-\d{2}-\d{2})', f).group(1)): f for f in glob.glob(os.path.join(hist, 'resultado_????-??-??.csv'))}
    if not fs: return None
    dd = min(fs, key=lambda d: abs((d - data).days)); R = pd.read_csv(fs[dd], dtype={'cnpj': str}); R = R[(R.status == 'analisada') & R.DD.notna()].drop_duplicates('cnpj').set_index('cnpj')
    X = P[(P.data == data) & (P.status == 'analisada')].set_index('cnpj'); com = sorted(set(X.index) & set(R.index))
    ctx = ctx or kp.carrega(base, [data], log=lambda *a: None)
    L = []
    for c in com:
        if c not in ctx.B: continue
        r = R.loc[c]; o = kp.processa_empresa(ctx, c, fixa=dict(DP=float(r.DP), qon=float(r.qt_on) if pd.notna(r.qt_on) else 0.0, qpn=float(r.qt_pn) if pd.notna(r.qt_pn) else 0.0))
        o = o[o.data == data]
        if len(o) and o.status.iloc[0] == 'analisada':
            L.append(dict(cnpj=c, DD_ctrl=float(o.DD.iloc[0]), DD_painel=float(X.loc[c, 'DD']), DD_diaria=float(r.DD), n_eventos=float(r.n_eventos) if pd.notna(r.n_eventos) else 0.0))
    D = pd.DataFrame(L)
    if D.empty: return None
    res = dict(data_painel=data.date(), rodada_diaria=dd.date(), n=len(D))
    for nome, m in (('', D), ('_sem_eventos', D[D.n_eventos == 0])):
        a, b = m.DD_ctrl - m.DD_painel, m.DD_ctrl - m.DD_diaria
        res.update({f'n{nome}': len(m), f'mediana_ctrl_menos_painel{nome}': float(a.median()), f'mediana_abs_ctrl_menos_painel{nome}': float(a.abs().median()),
                    f'mediana_ctrl_menos_diaria{nome}': float(b.median()), f'mediana_abs_ctrl_menos_diaria{nome}': float(b.abs().median())})
    return res

def relatorio(base, P, data_base, n_ep=None):
    """Roda todas as validações, grava os CSV e o texto e devolve o texto."""
    hist = os.path.join(base, 'saida', 'historico')
    E = pd.read_parquet(os.path.join(hist, 'escores_painel.parquet'))
    C = cobertura(P); C.to_csv(os.path.join(hist, 'kmv_painel_cobertura.csv'), index=False)
    A = junta_escores(P[(P.status == 'analisada') & P.default_12m.notna()], E)
    U = auc_painel(A); U.to_csv(os.path.join(hist, 'kmv_painel_auc.csv'), index=False)
    F = taxa_por_faixa(A); F.to_csv(os.path.join(hist, 'kmv_painel_faixas.csv'), index=False)
    cn = pd.read_csv(os.path.join(base, 'work', 'tickers.csv'), dtype=str, usecols=['cnpj', 'ticker'])
    TJ = trajetoria(P, cn); TJ.to_csv(os.path.join(hist, 'kmv_painel_trajetoria.csv'), index=False)
    K = consistencia(P, hist)
    try: KC = consistencia_controlada(base, P, hist)
    except Exception as ex: KC = None; print('AVISO: comparação controlada não calculada:', repr(ex)[:100])
    f = lambda x, n=3: '–' if pd.isna(x) else f'{x:.{n}f}'
    pc = lambda x: '–' if pd.isna(x) else f'{100 * x:.2f}%'
    T = [f'Painel trimestral do KMV: {P.data.min().date()} a {P.data.max().date()}; rótulo de default em 12 meses para datas até {(pd.Timestamp(data_base) - pd.DateOffset(months=12)).date()} (data-base {data_base}).', '',
         f'Cobertura: {len(P)} observações companhia × data (fora de episódio), {int((P.status == "analisada").sum())} com KMV estimado ({pc((P.status == "analisada").mean())}); '
         f'{int((P.default_12m == 1).sum())} observações com default em 12 meses ({P.loc[P.default_12m == 1, "cnpj"].nunique()} companhias).']
    if n_ep is not None: T.append(f'Observações retiradas por episódio de default em curso: {int(n_ep.sum())}.')
    T += ['', 'Cobertura por ano (média dos 4 trimestres):']
    Ca = C.assign(ano=C.data.dt.year).groupby('ano').agg(companhias=('companhias', 'mean'), com_kmv=('com_kmv', 'mean'), defaults_12m=('defaults_12m', 'sum'))
    Ca['pct'] = Ca.com_kmv / Ca.companhias
    T += [f'  {a}: {r.companhias:.0f} companhias, {r.com_kmv:.0f} com KMV ({pc(r.pct)}), {int(r.defaults_12m)} defaults em 12 meses' for a, r in Ca.iterrows()]
    T += ['', 'Motivos de exclusão (todas as datas):'] + [f'  {m}: {n}' for m, n in P[P.status == 'excluída'].motivo.value_counts().items()]
    T += ['', 'AUC contra default em 12 meses (própria = amostra de cada medida; interseção = linhas com todas as medidas):', f'  {"medida":<16}{"n":>8}{"defaults":>9}{"AUC":>8}   {"n inter.":>9}{"defaults":>9}{"AUC inter.":>11}']
    T += [f'  {r.medida:<16}{r.n:>8}{r.defaults:>9}{f(r.auc_propria):>8}   {r.n_inter:>9}{r.defaults_inter:>9}{f(r.auc_inter):>11}' for r in U.itertuples()]
    T += ['', 'Taxa observada de default em 12 meses por faixa de PD_RN (P), com Wilson 95%; Q = PD_RN média da faixa:',
          f'  {"faixa":<9}{"n":>7}{"defaults":>9}{"P":>9}{"Wilson 95%":>20}{"Q":>9}{"Q/P":>8}']
    T += [f'  {r.faixa:<9}{r.n:>7}{r.defaults:>9}{pc(r.taxa_P):>9}{(pc(r.wilson_inf) + " a " + pc(r.wilson_sup)):>20}{pc(r.PD_RN_media_Q):>9}{f(r.razao_Q_sobre_P, 2):>8}{"  †" if r.aviso else ""}' for r in F.itertuples()]
    if len(TJ):
        T += ['', 'Trajetória trimestral, 2021–2023 (DD / PD_RN):']
        TJ = TJ.assign(v=lambda x: [(f'{d:.2f} / {100 * p:.1f}%' if pd.notna(d) else 'sem KMV (' + str(m) + ')') for d, p, m in zip(x.DD, x.PD_RN, x.motivo)])
        W = TJ.pivot_table(index='data', columns='caso', values='v', aggfunc='first').reindex(columns=list(CASOS)).fillna('fora da amostra')
        T += ['  ' + W.reset_index().assign(data=lambda x: x.data.dt.strftime('%Y-%m-%d')).to_string(index=False).replace('\n', '\n  '),
              '  (fora da amostra = sem ação listada na data ou episódio de default em curso; sem KMV = excluída, com o motivo)']
    if K:
        T += ['', f'Consistência: painel de {K["data_painel"]} contra a rodada diária de {K["rodada_diaria"]} ({K["n"]} companhias em comum): mediana da diferença de DD (painel − diária) {f(K["mediana_dif_DD"])}, '
                  f'mediana do módulo {f(K["mediana_abs_dif_DD"])}, intervalo interquartil [{f(K["p25"])}; {f(K["p75"])}], Spearman entre os DD {f(K["spearman"])}.']
    if KC:
        T += ['', f'Comparação controlada (mesmo balanço e mesma quantidade da rodada diária de {KC["rodada_diaria"]}, preços e CDI do painel em {KC["data_painel"]}; {KC["n"]} companhias): '
                  f'mediana da diferença de DD controlado − painel {f(KC["mediana_ctrl_menos_painel"])} (módulo {f(KC["mediana_abs_ctrl_menos_painel"])}), efeito das fontes do painel (balanço point-in-time, FRE, preços); '
                  f'controlado − diária {f(KC["mediana_ctrl_menos_diaria"])} (módulo {f(KC["mediana_abs_ctrl_menos_diaria"])}), efeito de o mercado ter andado até a rodada. '
                  f'Sem as {KC["n"] - KC["n_sem_eventos"]} companhias com evento de quantidade na janela da rodada diária ({KC["n_sem_eventos"]} restantes): controlado − painel {f(KC["mediana_ctrl_menos_painel_sem_eventos"])} '
                  f'(módulo {f(KC["mediana_abs_ctrl_menos_painel_sem_eventos"])}), controlado − diária {f(KC["mediana_ctrl_menos_diaria_sem_eventos"])} (módulo {f(KC["mediana_abs_ctrl_menos_diaria_sem_eventos"])}).']
    txt = '\n'.join(T)
    open(os.path.join(hist, 'kmv_painel_validacao.txt'), 'w', encoding='utf-8').write(txt + '\n')
    return txt
