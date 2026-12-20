"""Compara o KMV rodado com preços do Yahoo e do COTAHIST, data-base a data-base, com os mesmos parâmetros. Não altera saida/historico, data/cotahist nem a configuração.

Uso: python tools/compara_fontes_precos.py [--datas 20]

Yahoo: os preços gravados em cada rodada (saida/historico/precos_<data>.parquet). COTAHIST: data/cotahist/raw, com os mesmos tickers (mais os das empresas que o Yahoo
deixou "sem cotação"), ajustado como na rodada. Parâmetros iguais nas duas fontes: CDI de params_<data>.json; quantidades (Yahoo, Fundamentus) de resultado_<data>.csv;
balanços, tickers, splits e Ibovespa de work/ (o Ibovespa só entra no PD_RW, que não é comparado). Motor: src/kmv.py, sem mudança.
Saída em saida/compara_fontes/ (xlsx e csv, três casas; EDF em %)."""
import argparse, glob, json, os, re, shutil, subprocess, sys, tempfile, urllib.error
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, 'src'))
import cobertura, edf, migracao
from precos import cotahist as ch
from provisao import pd as pdm
from alertas import layout, sinais, simulada

HIST, WORK = os.path.join(BASE, 'saida', 'historico'), os.path.join(BASE, 'work')
RAW = os.path.join(BASE, 'data', 'cotahist', 'raw')
SAIDA = os.path.join(BASE, 'saida', 'compara_fontes')
FONTES = ('yahoo', 'cotahist')
METRICAS = ('preco', 'sigma_E', 'sigma_V', 'DD', 'EDF_pct')
MIN_GRAU_IGUAL, TOL_PRECO, MIN_PRECO_OK, LIM_SIGMA = 0.95, 0.001, 0.99, 0.20
# divergências de preço aceitas como explicadas (a B3 é a referência)
DATAS_ERRO_YAHOO = {'2026-10-01': 'fechamento do Yahoo difere do oficial em ~150 papéis (PETR4 49,90 contra 49,77 da B3)'}
SERIES_CORROMPIDAS = {'AZUL3': 'série do Yahoo corrompida (preços de até 32 milhões antes do grupamento de 20/04/2026)'}
FUND_INV = {'fund_nro_acoes': 'nro_acoes', 'fund_div_bruta': 'div_bruta', 'fund_div_liquida': 'div_liquida', 'fund_vol_2m': 'vol_med_2m', 'fund_subsetor': 'subsetor'}

def datas_base(n):
    """As últimas n datas-base anteriores à atual, mais a atual, entre as que têm resultado, preços e parâmetros gravados."""
    ds = sorted(re.search(r'\d{4}-\d{2}-\d{2}', os.path.basename(f)).group() for f in glob.glob(os.path.join(HIST, 'resultado_????-??-??.csv')))
    ds = [d for d in ds if all(os.path.exists(os.path.join(HIST, x.format(d))) for x in ('precos_{}.parquet', 'params_{}.json'))]
    return ds[-(n + 1):]

def le_resultado(d): return pd.read_csv(os.path.join(HIST, f'resultado_{d}.csv'), dtype={'cnpj': str})

def tickers_empresa(): return pd.read_csv(os.path.join(WORK, 'tickers.csv'), dtype=str)

def precos_yahoo(d):
    P = pd.read_parquet(os.path.join(HIST, f'precos_{d}.parquet'))
    return P[pd.to_datetime(P.date) <= pd.Timestamp(d)]

def _sem_rede(url): raise urllib.error.HTTPError(url, 404, 'comparação sem rede', {}, None)

def precos_cotahist(d, tickers, manuais=None):
    """(preços ajustados no formato do pipeline, eventos por ticker, tickers sem nenhum registro) na data-base d."""
    D, _ = ch.coleta(pd.Timestamp(d) + pd.Timedelta(days=1), RAW, get=_sem_rede, log=lambda *a: None)
    if D.empty or D.date.max() < pd.Timestamp(d): raise SystemExit(f'data/cotahist/raw não cobre {d}: rode a coleta com fonte_precos=cotahist antes')
    splits = ch.le_splits(BASE); manuais = ch.le_manuais() if manuais is None else manuais
    depara, novas = ch.le_depara(), ch.estreias(D)
    sub = D[D.codisi.isin(D.codisi[D.ticker.isin(set(tickers) | ch.antecessores(tickers, depara))])]; out, ev, sem = [], {}, []
    for t in sorted(tickers):
        g = ch.extrai(sub, t, depara).assign(fonte='cotahist')
        if g.empty: sem.append(t); continue
        ev[t] = ch.eventos_serie(t, g, splits.get(t, ()), manuais, depara, novas)
        out.append(ch.ajusta(g, ev[t]))
    return pd.concat(out, ignore_index=True), ev, sem

def roda_motor(d, precos, pasta):
    """src/kmv.py numa pasta temporária com os insumos da data-base d; retorna o resultado."""
    os.makedirs(pasta, exist_ok=True)
    for f in ('empresas.csv', 'tickers.csv', 'qtd_historico.csv', 'splits_yahoo.csv', 'ibov.csv'): shutil.copy(os.path.join(WORK, f), pasta)
    R = le_resultado(d); p = json.load(open(os.path.join(HIST, f'params_{d}.json')))
    a = R.dropna(subset=['ticker'])
    a[['ticker', 'shares_yahoo']].dropna().rename(columns={'shares_yahoo': 'shares'}).to_csv(os.path.join(pasta, 'shares_yahoo.csv'), index=False)
    fc = [c for c in FUND_INV if c in a]
    if fc: a[['ticker'] + fc].dropna(subset=fc, how='all').rename(columns=FUND_INV).to_csv(os.path.join(pasta, 'fundamentus.csv'), index=False)
    pd.DataFrame(dict(ticker=p.get('lista_recuperados_historico', []))).to_csv(os.path.join(pasta, 'precos_historico.csv'), index=False)
    arq = os.path.join(pasta, 'precos.csv'); precos.to_csv(arq, index=False)
    r = subprocess.run([sys.executable, os.path.join(BASE, 'src', 'kmv.py'), pasta, arq, str(p['cdi_pct']), os.path.join(pasta, 'ibov.csv'), str(p['premio'])],
                       capture_output=True, text=True, encoding='utf-8', errors='replace', env=dict(os.environ, PYTHONIOENCODING='utf-8'))
    if r.returncode: raise RuntimeError(f'kmv.py falhou em {d}:\n{r.stderr[-2000:]}')
    return cobertura.congela(pd.read_csv(os.path.join(pasta, 'resultado.csv'), dtype={'cnpj': str}), HIST, d)

def resume_resultado(R, precos, escala):
    """Uma linha por empresa: ticker, preço (close do ticker de σ_E na data-base ou o último anterior), métricas e grau."""
    ult = precos.assign(date=pd.to_datetime(precos.date)).sort_values('date').groupby('ticker').close.last()
    R = R.copy(); R['preco'] = R.ticker.map(ult); R['EDF_pct'] = 100 * R.EDF
    R['grau'] = migracao.edf_para_grau(R.EDF.values, escala)
    for c in ('sigma_V', 'DD'):
        if c not in R: R[c] = np.nan
    return R.set_index('cnpj')[['empresa', 'ticker', 'status', 'motivo_exclusao', 'grau', *METRICAS]]

def compara_empresas(d, A, B, escala):
    C = A.add_suffix('_yahoo').join(B.add_suffix('_cotahist'), how='outer')
    C = C[(C.status_yahoo == 'analisada') | (C.status_cotahist == 'analisada')].copy()
    for m in METRICAS:
        a, b = C[f'{m}_yahoo'].astype(float), C[f'{m}_cotahist'].astype(float)
        C[f'{m}_dif'] = b - a; C[f'{m}_dif_rel'] = (b - a) / a.replace(0, np.nan)
    pos = {g: i for i, g in enumerate(escala.grau)}
    C['notches'] = C.grau_cotahist.map(pos) - C.grau_yahoo.map(pos)
    C.insert(0, 'data_base', d)
    return C.reset_index()

def pares_preco(d, A, py, pc):
    """Pares empresa-dia do ticker de σ_E (o do Yahoo), na janela do motor (260 pregões)."""
    y = py.assign(date=pd.to_datetime(py.date)); c = pc.assign(date=pd.to_datetime(pc.date))
    cal = np.sort(y.date.unique())[-260:]
    T = A[(A.status == 'analisada')][['ticker']].reset_index()
    y = y[y.date.isin(cal) & (y.volume > 0)]; c = c[c.date.isin(cal) & (c.volume > 0)]
    M = y[['ticker', 'date', 'close']].merge(c[['ticker', 'date', 'close']], on=['ticker', 'date'], how='outer', suffixes=('_yahoo', '_cotahist'))
    M = T.merge(M, on='ticker'); M['dif_rel'] = M.close_cotahist / M.close_yahoo - 1
    return M.assign(data_base=d)

def explica_precos(M, eventos, splits):
    """Coluna `explicacao` nos pares com diferença > TOL_PRECO: data com erro do Yahoo, série corrompida ou evento registrado. "Evento registrado" só vale para pregão anterior
    ao evento cuja razão COTAHIST/Yahoo é o degrau comum do trecho (a mediana dos pares do ticker entre dois eventos, ela própria fora da tolerância): ruído isolado não passa."""
    M = M.copy(); M['explicacao'] = ''
    razao = M.close_cotahist / M.close_yahoo; fora = razao.notna() & ((razao - 1).abs() > TOL_PRECO)
    for (t, db), g in M.groupby(['ticker', 'data_base']):
        datas = sorted({e['data'] for e in eventos[db].get(t, [])} | {pd.Timestamp(d) for d, _ in splits.get(t, ()) if pd.Timestamp(d) <= pd.Timestamp(db)})
        if not datas: continue
        trecho = pd.Series(np.searchsorted(np.array(datas, 'datetime64[ns]'), g.date.values.astype('datetime64[ns]'), side='right'), index=g.index)
        for k, idx in trecho.groupby(trecho).groups.items():
            if k >= len(datas): continue
            med = razao[idx].median()
            if abs(med - 1) > TOL_PRECO: M.loc[idx[(fora[idx] & ((razao[idx] / med - 1).abs() <= TOL_PRECO)).values], 'explicacao'] = f'evento registrado (degrau {med:.4f})'
    M.loc[fora & M.ticker.isin(SERIES_CORROMPIDAS), 'explicacao'] = 'série do Yahoo corrompida'
    M.loc[fora & M.date.dt.strftime('%Y-%m-%d').isin(DATAS_ERRO_YAHOO), 'explicacao'] = 'erro do Yahoo na data'
    return M

def eventos_na_janela(ticker, d, ev, splits):
    """Texto dos eventos (COTAHIST e splits do Yahoo) do ticker nos 380 dias até a data-base."""
    ini, fim = pd.Timestamp(d) - pd.Timedelta(days=380), pd.Timestamp(d)
    out = [f"{e['data']:%Y-%m-%d} fator {e['fator']:.3f} ({e['origem']})" for e in ev.get(ticker, []) if ini <= e['data'] <= fim]
    out += [f'{x} split Yahoo {f:.3f}' for x, f in splits.get(ticker, []) if ini <= pd.Timestamp(x) <= fim]
    return '; '.join(out)

def historico_com_edf(destino):
    """Cópia de saida/historico em que as rodadas gravadas antes da calibragem ganham a coluna EDF (mesma régua, pelo DD); o original não muda."""
    shutil.copytree(HIST, destino); cal = edf.carrega_calibragem()
    for f in glob.glob(os.path.join(destino, 'resultado_????-??-??.csv')):
        R = pd.read_csv(f, dtype={'cnpj': str})
        if 'EDF' not in R: edf.aplica(R, cal).to_csv(f, index=False)
    return destino

def impacto_alertas(hist, d, edfs, escala):
    """Matriz rating interno × mercado e contagens S2/S3 na base simulada (gerada uma vez, com a EDF Yahoo), trocando só a EDF atual da data-base."""
    base = sinais.carrega_base(hist, d); par = layout.carrega_params()
    def com(fonte):
        e = edfs[fonte].dropna(); e.index = pdm.cnpj14(e.index).values
        b = sinais.Base(**{k: getattr(base, k) for k in base.__dataclass_fields__}); b.edf = e[~e.index.duplicated()]
        return b
    B = {f: com(f) for f in FONTES}
    D = simulada.gera(B['yahoo'])
    T = D[layout.NOMES]
    M, S = {}, {}
    for f in FONTES:
        R, _ = sinais.avalia(T, B[f], par)
        C, _, res = sinais.concordancia(R); M[f] = C
        s = R.sinais.str.split(';')
        S[f] = dict(S2=int(s.map(lambda x: 'S2' in x).sum()), S3=int(s.map(lambda x: 'S3' in x).sum()), com_mercado=res['tomadores'], diagonal=res['diagonal'], dois_ou_mais=res['dois_ou_mais'])
    matriz = (M['yahoo'].stack().rename('yahoo').to_frame().join(M['cotahist'].stack().rename('cotahist'))).reset_index().assign(data_base=d)
    matriz['dif'] = matriz.cotahist - matriz.yahoo
    cont = pd.DataFrame([dict(data_base=d, fonte=f, **S[f]) for f in FONTES])
    return matriz[(matriz.yahoo != 0) | (matriz.cotahist != 0)], cont

def reproducao(R, d):
    """Fração das empresas analisadas cujo grau e DD (±0,01) no reprocessamento Yahoo batem com o que a rodada gravou."""
    H = le_resultado(d); H = H[H.status == 'analisada'].set_index('cnpj').DD
    x = R[R.status == 'analisada'].set_index('cnpj').DD.reindex(H.index); H = H[x.notna()]; x = x[x.notna()]   # quem ficou sem cotação não entra
    return float(((x - H).abs() <= 0.01).mean())

def main(n=20):
    escala = migracao.carrega_escala(); splits = ch.le_splits(BASE); ds = datas_base(n); atual = ds[-1]
    print(f'{len(ds)} data(s)-base disponível(is) (pedidas {n} + a atual): {ds[0]} a {atual}')
    emp, pares, aus, mat, cont, rep, eventos, anl = [], [], [], [], [], [], {}, []
    tk = tickers_empresa()
    with tempfile.TemporaryDirectory() as tmp:
        hist = historico_com_edf(os.path.join(tmp, 'historico'))
        for d in ds:
            H = le_resultado(d); py = precos_yahoo(d)
            extra = set(tk.ticker[tk.cnpj.isin(H.cnpj[H.motivo_exclusao == 'sem cotação'])])
            pc, ev, sem = precos_cotahist(d, set(py.ticker) | extra); eventos[d] = ev
            R = {f: roda_motor(d, p, os.path.join(tmp, d, f)) for f, p in (('yahoo', py), ('cotahist', pc))}
            rep.append(dict(data_base=d, reproducao_yahoo=reproducao(R['yahoo'], d)))
            q = {f: set(R[f].cnpj[R[f].status == 'analisada']) for f in FONTES}
            anl.append(dict(data_base=d, yahoo=len(q['yahoo']), cotahist=len(q['cotahist']),
                            **{f'so_{f}': ', '.join(sorted(R[f].ticker[R[f].cnpj.isin(q[f] - q[o])])) for f, o in (FONTES, FONTES[::-1])}))
            A, B = resume_resultado(R['yahoo'], py, escala), resume_resultado(R['cotahist'], pc, escala)
            C = compara_empresas(d, A, B, escala); emp.append(C); pares.append(pares_preco(d, A, py, pc))
            for t in sorted(set(py.ticker) & set(sem)): aus.append(dict(data_base=d, ticker=t, empresa='', ausente_em='cotahist'))
            for x in C[(C.status_yahoo == 'analisada') != (C.status_cotahist == 'analisada')].itertuples():
                falta = 'cotahist' if x.status_yahoo == 'analisada' else 'yahoo'
                aus.append(dict(data_base=d, ticker=x.ticker_yahoo if isinstance(x.ticker_yahoo, str) else x.ticker_cotahist,
                                empresa=x.empresa_yahoo if isinstance(x.empresa_yahoo, str) else x.empresa_cotahist, ausente_em=falta))
            m, c = impacto_alertas(hist, d, {f: R[f].set_index('cnpj').pipe(lambda x: x.EDF.fillna(x.edf_ultima)) for f in FONTES}, escala); mat.append(m); cont.append(c)
            print(f'  {d}: reprodução Yahoo {rep[-1]["reproducao_yahoo"]:.1%}; graus iguais {(C.notches.dropna() == 0).mean():.1%}', flush=True)

    E = pd.concat(emp, ignore_index=True)
    E['evento'] = [eventos_na_janela(x.ticker_yahoo if isinstance(x.ticker_yahoo, str) else x.ticker_cotahist, x.data_base, eventos[x.data_base], splits) for x in E.itertuples()]
    P = pd.concat(pares, ignore_index=True).sort_values('data_base').drop_duplicates(['cnpj', 'date'], keep='last')
    ambos = P.dropna(subset=['close_yahoo', 'close_cotahist'])
    ambos = explica_precos(ambos, eventos, splits)
    preco_bruto = float((ambos.dif_rel.abs() <= TOL_PRECO).mean()); nao_expl = ambos[ambos.explicacao == '']
    preco_ok = float((nao_expl.dif_rel.abs() <= TOL_PRECO).mean())
    G = E.dropna(subset=['notches'])
    iguais, um, dois = (float(m.mean()) for m in (G.notches == 0, G.notches.abs() == 1, G.notches.abs() >= 2))
    dois_sem = G[(G.notches.abs() >= 2) & (G.evento == '')]
    S = E[E.sigma_E_dif_rel.abs() > LIM_SIGMA].copy(); S['revisao'] = np.where(S.evento != '', 'evento associado', 'REVISÃO MANUAL')
    maiores = G.assign(a=G.sigma_E_dif.abs()).sort_values('a', ascending=False).drop_duplicates('cnpj').head(15).drop(columns='a')

    c1 = iguais >= MIN_GRAU_IGUAL and dois_sem.empty; c2 = preco_ok >= MIN_PRECO_OK
    ok = lambda b: 'PASSA' if b else 'NÃO PASSA'
    u = anl[-1]; mesmo = all(not x['so_yahoo'] and not x['so_cotahist'] for x in anl)
    resumo = [('datas-base comparadas', len(ds)), (f'analisadas Yahoo ({atual})', u['yahoo']), (f'analisadas COTAHIST ({atual})', u['cotahist']), ('mesmo conjunto analisado nas datas', 'sim' if mesmo else 'NÃO'), ('pares empresa × data-base', len(G)), ('graus idênticos (%)', 100 * iguais), ('1 notch (%)', 100 * um), ('2+ notches (%)', 100 * dois),
              ('2+ notches sem evento (casos)', len(dois_sem)), ('pares empresa-dia de preço', len(ambos)), ('preço com dif. <= 0,1%, todos os pares (%)', 100 * preco_bruto),
              *[(f'pares explicados: {k}', int(v)) for k, v in ambos.explicacao[ambos.explicacao != ''].str.replace(r' \(.*', '', regex=True).value_counts().items()],
              ('pares não explicados', len(nao_expl)), ('preço com dif. <= 0,1%, pares não explicados (%)', 100 * preco_ok),
              ('pares só no Yahoo', int(P.close_cotahist.isna().sum())), ('pares só no COTAHIST', int(P.close_yahoo.isna().sum())),
              ('divergências de sigma_E > 20% (empresas)', int(S.cnpj.nunique())), ('das quais para revisão manual (empresas)', int(S.cnpj[S.revisao == 'REVISÃO MANUAL'].nunique())),
              ('reprodução da rodada gravada, mínima (%)', 100 * min(r['reproducao_yahoo'] for r in rep)),
              ('critério 1: graus', ok(c1)), ('critério 2: preço', ok(c2)), ('critério 3: sigma_E listado', 'PASSA'), ('RESULTADO', ok(c1 and c2))]
    cols = ['data_base', 'cnpj', 'empresa_yahoo', 'ticker_yahoo', 'ticker_cotahist', 'status_yahoo', 'status_cotahist', 'grau_yahoo', 'grau_cotahist', 'notches',
            *[f'{m}_{s}' for m in METRICAS for s in ('yahoo', 'cotahist', 'dif', 'dif_rel')], 'evento']
    tab = dict(resumo=pd.DataFrame(resumo, columns=['medida', 'valor']), empresas=E[cols], maiores_sigma_E=maiores[cols], sigma_E_acima_20=S[cols + ['revisao']],
               ausentes=pd.DataFrame(aus, columns=['data_base', 'ticker', 'empresa', 'ausente_em']), preco_divergente=ambos[ambos.dif_rel.abs() > TOL_PRECO],
               preco_por_ticker=ambos.assign(fora=ambos.dif_rel.abs() > TOL_PRECO).groupby('ticker').agg(pares=('fora', 'size'), fora=('fora', 'sum'), maior_dif=('dif_rel', lambda s: s.abs().max())).query('fora > 0').sort_values('fora', ascending=False).reset_index(),
               so_uma_fonte=P[P.close_yahoo.isna() | P.close_cotahist.isna()].assign(so_em=lambda x: np.where(x.close_cotahist.isna(), 'yahoo', 'cotahist')).groupby(['ticker', 'so_em']).date.agg(pregoes='size', primeiro='min', ultimo='max').sort_values('pregoes', ascending=False).reset_index(),
               matriz_interna_x_mercado=pd.concat(mat, ignore_index=True), s2_s3=pd.concat(cont, ignore_index=True), reproducao=pd.DataFrame(rep), analisadas=pd.DataFrame(anl))
    os.makedirs(SAIDA, exist_ok=True)
    tab = {k: v.round({c: 3 for c in v.select_dtypes('number')}) for k, v in tab.items()}
    with pd.ExcelWriter(os.path.join(SAIDA, 'compara_fontes.xlsx')) as x:
        for k, v in tab.items():
            v.to_excel(x, sheet_name=k[:31], index=False)
            v.to_csv(os.path.join(SAIDA, f'{k}.csv'), index=False, float_format='%.3f')
    print('\n' + tab['resumo'].to_string(index=False))
    print(f'\n{"=" * 30}\n{ok(c1 and c2)}\n{"=" * 30}\nsaída em {SAIDA}')
    return c1 and c2

if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--datas', type=int, default=20)
    main(a.parse_args().datas)
