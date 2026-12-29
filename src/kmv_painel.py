"""Painel histórico trimestral do Merton/KMV (fim de cada trimestre, mar/2010 a set/2026), separado da rodada diária.
Para cada data t e companhia não financeira com ação listada em t: balanço point-in-time (último ITR/DFP com DT_RECEB <= t, DP = PC + 0,5·PNC), quantidade de ações vigente em t,
preços diários do Yahoo (cache em raw/precos_hist/, um parquet por ticker), janela de 260 pregões até t e a mesma rotina do KMV da rodada diária (src/kmv_nucleo.py).
Saída: saida/historico/kmv_painel.parquet (uma linha por companhia × data, com default em 12 meses). Uso: python run_painel.py (ver run_painel.py)."""
import glob, io, json, os, sys, time, urllib.request, zipfile
import numpy as np, pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import balancos, cvm_zip, kmv_nucleo as nuc, listagem, matrizes, merton
import estresse, passivo_operacional as po, versao_edf
import fontes
import escores as es

INICIO_PRECOS = '2009-01-01'          # o primeiro trimestre (mar/2010) precisa de 260 pregões anteriores
PRIMEIRO_T, ULTIMO_T = '2010-03-31', '2026-09-30'
MIN_PREGOES = 60                      # abaixo disso a janela é curta demais para σ_E (histórico curto)
IDADE_QTD_MAX = 548                   # dias: quantidade mais velha que isso recebe a marca 'qtd defasada'
PREMIO = 0.05                         # prêmio de risco de mercado (CAPM), como na rodada diária
URL_FRE = 'https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/FRE/DADOS/fre_cia_aberta_{ano}.zip'
URL_SGS = 'https://api.bcb.gov.br/dados/serie/bcdata.sgs.4389/dados?formato=json&dataInicial={a}&dataFinal={b}'
JANELA_EPISODIO = 365                 # dias (a mesma regra de src/eventos_credito.py)

def datas_trimestrais(ini=PRIMEIRO_T, fim=ULTIMO_T):
    """Fins de trimestre (mar, jun, set, dez) de ini a fim."""
    ini, fim = pd.Timestamp(ini), pd.Timestamp(fim)
    return [pd.Timestamp(a, m, 1) + pd.offsets.MonthEnd(0) for a in range(ini.year, fim.year + 1) for m in (3, 6, 9, 12) if ini <= pd.Timestamp(a, m, 1) + pd.offsets.MonthEnd(0) <= fim]

# ------------------------------------------------------------------ preços do Yahoo (cache por ticker)
def _salva(df, path): df.to_parquet(path, index=False)

def _parse(d, x):
    """DataFrame (date, close, adjclose, volume, split) do ticker x (com .SA) no download em lote; None se vazio. close = fechamento sem ajuste de proventos (ajustado a splits)."""
    if d is None or d.empty or x not in d.columns.get_level_values(0): return None
    q = d[x].dropna(subset=['Close']).reset_index()
    if q.empty: return None
    split = q['Stock Splits'].fillna(0.0) if 'Stock Splits' in q else pd.Series(0.0, index=q.index)
    return pd.DataFrame(dict(date=pd.to_datetime(q['Date']).dt.tz_localize(None).dt.normalize(), close=q['Close'].astype(float), adjclose=q['Adj Close'].astype(float),
                             volume=q['Volume'].fillna(0).astype(float), split=split.astype(float)))

def baixa_precos_hist(tickers, pasta, fim, atualiza=False, download=None, lote=25, pausa=1.0, log=print):
    """Baixa o histórico diário de cada ticker (sem .SA) desde 2009 para pasta/<ticker>.parquet. Retomável: ticker já baixado é pulado (sem preço no Yahoo vira pasta/<ticker>.vazio).
    atualiza=True incrementa os existentes a partir do último pregão (se aparecer split novo, baixa o ticker inteiro de novo, porque o Yahoo reajusta o passado)."""
    import yfinance as yf
    download = download or yf.download
    os.makedirs(pasta, exist_ok=True)
    arq = lambda t: os.path.join(pasta, f'{t}.parquet'); vz = lambda t: os.path.join(pasta, f'{t}.vazio')
    pend = [t for t in tickers if atualiza or not (os.path.exists(arq(t)) or os.path.exists(vz(t)))]
    log(f'preços históricos: {len(tickers)} tickers, {len(tickers) - len(pend)} já em cache, {len(pend)} a baixar')
    feitos = vazios = falhas = 0
    for i in range(0, len(pend), lote):
        grupo = pend[i:i + lote]; d = None
        for tent in range(3):
            try:
                ini = INICIO_PRECOS
                if atualiza and all(os.path.exists(arq(t)) for t in grupo):
                    ini = (min(pd.read_parquet(arq(t), columns=['date']).date.max() for t in grupo) - pd.Timedelta(days=10)).strftime('%Y-%m-%d')
                d = download([t + '.SA' for t in grupo], start=ini, end=fim, auto_adjust=False, actions=True, group_by='ticker', progress=False, threads=True); break
            except Exception as ex:
                log(f'  erro no download ({repr(ex)[:80]}); nova tentativa em {10 * (tent + 1)} s'); time.sleep(10 * (tent + 1))
        if d is None: falhas += len(grupo); continue
        for t in grupo:
            novo = _parse(d, t + '.SA')
            if novo is None:
                if not os.path.exists(arq(t)): open(vz(t), 'w').write(pd.Timestamp.now().isoformat()); vazios += 1
                continue
            if atualiza and os.path.exists(arq(t)):
                velho = pd.read_parquet(arq(t))
                if (novo[novo.date > velho.date.max()].split > 0).any(): pass   # split novo: o Yahoo reajustou o passado; usa o download inteiro
                else: novo = pd.concat([velho[velho.date < novo.date.min()], novo], ignore_index=True)
            _salva(novo, arq(t)); feitos += 1
        log(f'preços {min(i + lote, len(pend))}/{len(pend)} ({feitos} com preço, {vazios} sem preço no Yahoo, {falhas} falhas de rede)'); time.sleep(pausa)
    return dict(baixados=feitos, vazios=vazios, falhas=falhas)

def baixa_indice(pasta, fim, download=None):
    """Ibovespa (^BVSP) desde 2009 em pasta/_BVSP.parquet (calendário de pregões e β)."""
    import yfinance as yf
    download = download or yf.download; os.makedirs(pasta, exist_ok=True)
    d = download('^BVSP', start=INICIO_PRECOS, end=fim, auto_adjust=False, progress=False)
    if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
    q = d.dropna(subset=['Close']).reset_index()
    out = pd.DataFrame(dict(date=pd.to_datetime(q['Date']).dt.tz_localize(None).dt.normalize(), close=q['Close'].astype(float)))
    out.to_parquet(os.path.join(pasta, '_BVSP.parquet'), index=False); return out

def le_precos_hist(pasta, tickers):
    """ticker -> DataFrame (index data; close, volume, split) dos que têm parquet."""
    out = {}
    for t in tickers:
        f = os.path.join(pasta, f'{t}.parquet')
        if os.path.exists(f): out[t] = pd.read_parquet(f, columns=['date', 'close', 'volume', 'split']).drop_duplicates('date').set_index('date').sort_index()
    return out

def cdi_sgs4389(raw, ate, get=None):
    """Série CDI anualizado (% a.a., base 252) do SGS 4389 desde 2009, em cache raw/cdi_4389.csv (data, valor). Pede só o que falta (janelas de até 9 anos)."""
    f = os.path.join(raw, 'cdi_4389.csv'); S = pd.read_csv(f, parse_dates=['data']) if os.path.exists(f) else pd.DataFrame(columns=['data', 'valor'])
    ate = pd.Timestamp(ate)
    ini = pd.Timestamp(INICIO_PRECOS) - pd.Timedelta(days=15) if S.empty else S.data.max() + pd.Timedelta(days=1)
    get = get or (lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'kmv-pipeline'}), timeout=120).read())
    novos = []
    while ini <= ate:
        fim = min(ini + pd.DateOffset(years=9), ate)
        try: j = fontes.tenta(lambda: json.loads(get(URL_SGS.format(a=ini.strftime('%d/%m/%Y'), b=fim.strftime('%d/%m/%Y')))), nome='SGS 4389')
        except Exception as ex: print(f'AVISO: SGS 4389 não baixada ({repr(ex)[:80]})'); j = None
        if j is None: break
        novos += [dict(data=pd.to_datetime(x['data'], format='%d/%m/%Y'), valor=float(x['valor'])) for x in j]
        ini = fim + pd.Timedelta(days=1)
    if novos:
        partes = [x for x in (S, pd.DataFrame(novos)) if not x.dropna(how='all').empty]      # vazio ou só NA muda o dtype do concat
        S = pd.concat(partes, ignore_index=True).drop_duplicates('data').sort_values('data'); os.makedirs(raw, exist_ok=True); S.to_csv(f, index=False)
    return S.set_index('data').valor

def cdi_em(S, t):
    """CDI (% a.a.) do último dia com valor <= t."""
    x = S[S.index <= pd.Timestamp(t)]
    return float(x.iloc[-1]) if len(x) else np.nan

# ------------------------------------------------------------------ quantidade de ações vigente em t
def le_fre(raw, ano_ini=2010, ano_fim=2020):
    """Capital social das FRE (quantidade de ações ON e PN) para o período em que o ITR/DFP não traz composição de capital (antes de 2020). Zips em raw/zips/ (cache permanente).
    Retorna (cnpj, avail, ds, qt_on, qt_pn): a quantidade vale a partir de max(data de aprovação, data de referência da FRE); por data de aprovação, vale o capital integralizado
    (senão subscrito, senão emitido) da última versão. A FRE inclui ações em tesouraria (o ITR/DFP as exclui); a diferença é pequena e não é corrigida."""
    F = []
    for ano in range(ano_ini, ano_fim + 1):
        try: zp, _ = cvm_zip.obtem_zip(URL_FRE.format(ano=ano), os.path.join(raw, 'zips', f'fre_cia_aberta_{ano}.zip'), recente=False)
        except Exception as e: print(f'AVISO: FRE {ano} não baixada ({repr(e)[:80]})'); continue
        z = zipfile.ZipFile(zp); nome = next((n for n in z.namelist() if n.endswith(f'capital_social_{ano}.csv')), None)
        if nome is None: continue
        F.append(pd.read_csv(z.open(nome), sep=';', encoding='latin1', dtype=str))
    if not F: return pd.DataFrame(columns=['cnpj', 'avail', 'ds', 'qt_on', 'qt_pn'])
    F = pd.concat(F, ignore_index=True)
    prio = {'Capital Integralizado': 0, 'Capital Subscrito': 1, 'Capital Emitido': 2}
    F = F[F.Tipo_Capital.isin(prio)].copy(); F['prio'] = F.Tipo_Capital.map(prio); F['versao'] = pd.to_numeric(F.Versao, errors='coerce')
    F['aprov'] = pd.to_datetime(F.Data_Autorizacao_Aprovacao, errors='coerce'); F['ref'] = pd.to_datetime(F.Data_Referencia, errors='coerce')
    F['aprov'] = F.aprov.fillna(F.ref); F['avail'] = F[['aprov', 'ref']].max(axis=1)
    F['qt_on'] = pd.to_numeric(F.Quantidade_Acoes_Ordinarias, errors='coerce').fillna(0); F['qt_pn'] = pd.to_numeric(F.Quantidade_Acoes_Preferenciais, errors='coerce').fillna(0)
    F = F[(F.qt_on + F.qt_pn) > 0].sort_values(['CNPJ_Companhia', 'aprov', 'prio', 'versao'], ascending=[True, True, True, False]).drop_duplicates(['CNPJ_Companhia', 'aprov'], keep='first')
    return F.rename(columns={'CNPJ_Companhia': 'cnpj', 'aprov': 'ds'})[['cnpj', 'avail', 'ds', 'qt_on', 'qt_pn']].reset_index(drop=True)

def serie_quantidades(Bc, fre_c, splits, sh, PL, preco):
    """Quantidade de ações da companhia ao longo do tempo, na base pós-split e com a escala normalizada como na rodada diária (kmv_nucleo.normaliza_qtd).
    Bc: balanços da companhia (dt_refer, dt_receb, qt_on, qt_pn; a composição de capital existe de 2020 em diante); fre_c: FRE (avail, ds, qt_on, qt_pn); splits: [(data, fator)] do Yahoo;
    sh: ações do Yahoo (NaN se não houver); PL e preco: do último balanço e do último preço. Cada linha vale a partir de `avail` (DT_RECEB no ITR/DFP).
    Retorna (DataFrame avail, ds, qon, qpn, q, fonte; eventos de escala)."""
    R = []
    for r in Bc.itertuples():
        a, b = (0.0 if pd.isna(r.qt_on) else r.qt_on), (0.0 if pd.isna(r.qt_pn) else r.qt_pn)
        if a + b > 0: R.append((pd.Timestamp(r.dt_receb), pd.Timestamp(r.dt_refer), a, b, 'ITR/DFP'))
    for r in fre_c.itertuples(): R.append((pd.Timestamp(r.avail), pd.Timestamp(r.ds), r.qt_on, r.qt_pn, 'FRE'))
    if not R: return pd.DataFrame(columns=['avail', 'ds', 'qon', 'qpn', 'q', 'fonte']), []
    Q = pd.DataFrame(R, columns=['avail', 'ds', 'qon', 'qpn', 'fonte']).sort_values(['ds', 'avail']).drop_duplicates('ds', keep='last').reset_index(drop=True)
    # base pós-split: preços e quantidades na base do Yahoo de hoje (o preço já vem ajustado); a quantidade informada antes de um split está na base antiga
    fat = np.array([np.prod([fc for d, fc in splits if d > a]) if splits else 1.0 for a in Q.avail])
    Q['qon'] *= fat; Q['qpn'] *= fat; Q['q'] = Q.qon + Q.qpn
    qn, dn, k0, fonte, esc = nuc.normaliza_qtd(list(Q.q), list(Q.ds), sh, PL, preco, encadeia=True)
    mapa = dict(zip(dn, qn)); Q = Q[Q.ds.isin(mapa)].copy(); fk = Q.ds.map(mapa) / Q.q
    Q['qon'] *= fk; Q['qpn'] *= fk; Q['q'] = Q.ds.map(mapa)
    return Q.reset_index(drop=True), esc

# ------------------------------------------------------------------ KMV de uma companhia em t (mesma rotina da rodada diária)
def estima(cal, px, tk, Q, esc, PL, D, r, cdi_pct, IB, premio=PREMIO, estimador='bruta'):
    """KMV de uma companhia numa data. cal: pregões da janela (np.datetime64, até t); px: ticker, date, close, volume da janela; tk: tickers da companhia (ticker, classe, qtd_on_unit,
    qtd_pn_unit); Q: quantidades vigentes em t (avail <= t, já normalizadas); esc: eventos de escala; PL e D: patrimônio líquido e ponto de default (PC + 0,5·PNC) do balanço de t;
    r: taxa contínua; cdi_pct: CDI % a.a.; IB: Ibovespa (série). Retorna dict com motivo (None se estimada) e as variáveis do modelo."""
    out = dict(motivo=None); flags = []; motivo = None
    cal = np.asarray(cal); r_d = (1 + cdi_pct / 100) ** (1 / 252) - 1
    px, REM = nuc.limpa_precos(px)
    liq = px.groupby('ticker').agg(vf=('vfin', 'sum'), dias=('volume', 'size'))
    if liq.empty or liq.vf.max() <= 0: out['motivo'] = 'sem cotação'; return out
    tmain = liq.vf.idxmax(); out['ticker'] = tmain; cov = liq.dias[tmain] / nuc.N_PREG; out['pct_pregoes'] = cov
    if liq.dias[tmain] < MIN_PREGOES: out['motivo'] = 'histórico curto'; out['flags'] = ''; return out
    if cov < 0.8: flags.append('ilíquido')
    par = nuc.le_liquidez(); neg = px[px.volume > 0]  # no painel (backtest e calibragem) o filtro de liquidez só marca, não exclui
    if nuc.sigma_pouco_confiavel(neg.date[neg.ticker == tmain].values, cal, par): flags.append(nuc.FLAG_SIGMA)
    estado = nuc.estado_liquidez(nuc.pregoes_parados(neg.date.values, cal), par)
    if estado != 'normal': flags.append(nuc.FLAG_DEFASADO if estado == nuc.FLAG_DEFASADO else nuc.FLAG_PARADO)
    s = px[px.ticker == tmain].set_index('date').close; lr = np.log(s).diff().dropna()
    if Q.empty: out['motivo'] = 'sem quantidade de ações'; return out
    qs, ds = list(Q.q), list(Q.ds)
    evs, ev_real, f, M, sE, sE_rb = nuc.eventos_sigma(qs, ds, lr, s, cal, [x for x in esc if x['data'] <= pd.Timestamp(cal[-1])], estimador)
    data_trunc = max([x['data'] for x in ev_real if x['truncar']], default=None)
    flags += [('qtd ITR corrigida (escala ×10^k)' if x['tipo'] == 'escala' else 'trimestre de qtd descartado (erro de dado)' if x['tipo'] == 'qtd descartada' else x['tipo']) for x in evs]
    wide = px.pivot(index='date', columns='ticker', values='close').reindex(cal).ffill()
    qon, qpn = float(Q.qon.iloc[-1]), float(Q.qpn.iloc[-1])
    on, pn, usados, m_cl = nuc.escolhe_precos(tk, liq, wide, qon, qpn, tmain, flags)
    if m_cl: out['motivo'] = m_cl; out['flags'] = '; '.join(dict.fromkeys(flags)); return out
    if Q.fonte.iloc[-1] == 'ITR/DFP' and (pd.Timestamp(cal[-1]) - Q.ds.iloc[-1]).days > IDADE_QTD_MAX: flags.append('qtd defasada')   # a FRE só muda com o capital: sem marca de idade
    Es = f * (qon * (wide[on] if on else 0) + qpn * (wide[pn] if pn else 0)); Es = Es.dropna(); Es = Es[Es > 0]
    if Es.empty: out['motivo'] = 'sem cotação'; out['flags'] = '; '.join(dict.fromkeys(flags)); return out
    n_rem = sum(len(REM[x][k]) for x in usados if x in REM for k in range(3))
    if n_rem: flags.append(f'erro de preço removido ({n_rem} pregões)')
    E = Es.iloc[-1]; out.update(E=E, sigma_E=sE, DP=D, qtd=qon + qpn, n_removidos=n_rem, n_eventos=len(ev_real))
    pv = E / PL if pd.notna(PL) and PL > 0 else np.nan; out.update(PL=PL, pvpa=pv, qtd_fonte=Q.fonte.iloc[-1])
    if np.isfinite(pv) and pv < nuc.PVPA_MIN: flags.append('P/VPA < 0,05 (distress ou quantidade a verificar)')
    if np.isfinite(pv) and pv > nuc.PVPA_MAX: out['motivo'] = 'qtd inconsistente (P/VPA > 50)'   # sem a conferência com o Yahoo da rodada diária, um valor desses é erro de quantidade, não risco
    elif D <= 0: out['motivo'] = 'DP nulo'
    elif not np.isfinite(sE) or sE <= 0: out['motivo'] = 'σ_E inválida'
    if out['motivo']: out['flags'] = '; '.join(dict.fromkeys(flags)); return out
    try:
        V, sV, mu, out['metodo'], Vs_, idx_, fb = nuc.resolve(Es, sE, D, r, data_trunc, out, flags, estimador)
    except Exception:
        out['motivo'] = 'não convergiu'; out['flags'] = '; '.join(dict.fromkeys(flags)); return out
    if fb: flags.append('fallback 2 eq.')
    DD = (np.log(V / D) + (r - 0.5 * sV ** 2) * nuc.T) / (sV * np.sqrt(nuc.T))
    bV, fb_b = nuc.beta_V(Vs_, idx_, M, E, V, IB, r_d)
    mu_c = cdi_pct / 100 + bV * premio; m_c = np.log(1 + mu_c)
    DDrw, PDrw = merton.dd_pd(V, D, sV, m_c, nuc.T)
    out.update(V=V, sigma_V=sV, DD=DD, PD_RN=norm.cdf(-DD), DD_RW=DDrw, PD_RW=PDrw, beta_V=bV, beta_fonte=fb_b, janela_iter=out.get('janela_iter'))
    out['flags'] = '; '.join(dict.fromkeys(flags))
    return out

# ------------------------------------------------------------------ contexto e processamento por companhia
class Contexto:
    """Dados do painel já carregados (a construção a partir de DataFrames permite testar com dados sintéticos).
    B: balanços não financeiros (cnpj, dt_refer, dt_receb, PC, PNC, PL, qt_on, qt_pn); I: intervalos de negociação (cnpj, ticker, inicio, fim); TK: tickers (cnpj, ticker, classe,
    qtd_on_unit, qtd_pn_unit); PX: ticker -> preços (index data; close, volume, split); IB: Ibovespa (série); CDI: série % a.a.; FRE: quantidades da FRE; SH: ticker -> ações do Yahoo."""
    def __init__(self, B, I, TK, PX, IB, CDI, FRE, SH, datas):
        self.B = {c: g.sort_values(['dt_receb', 'dt_refer']).reset_index(drop=True) for c, g in B.groupby('cnpj')}
        self.I = {c: g for c, g in I.groupby('cnpj')}; self.TK = TK; self.PX = PX; self.IB = IB; self.CDI = CDI
        self.FRE = {c: g for c, g in FRE.groupby('cnpj')}; self.SH = SH; self.datas = [pd.Timestamp(d) for d in datas]
        self.cnpjs = sorted(set(self.B) & set(self.I))

    def splits(self, tickers):
        """Splits do Yahoo do ticker mais antigo da companhia que os tem (fator < 1 = grupamento)."""
        for t in tickers:
            if t in self.PX:
                x = self.PX[t].split; x = x[x > 0]
                return [(d, float(v)) for d, v in x.items()]
        return []

def balanco_em(Bc, t):
    """Point-in-time: o balanço de dt_refer mais recente entre os recebidos até t (dt_receb <= t); None se não houver."""
    d = balancos.ate_data(Bc, t)
    return d.iloc[0] if len(d) else None

def processa_empresa(ctx, cnpj, fixa=None, variantes=None):
    """Linhas (uma por data t com ação listada) do KMV da companhia. fixa (comparação controlada com a rodada diária, kmv_painel_valida.consistencia_controlada): dict com DP, qon, qpn que substitui,
    em todas as datas, o balanço point-in-time e a quantidade da FRE/ITR (mesmo balanço e mesma quantidade da rodada diária; sem P/VPA, que depende do PL).
    variantes (estudo da EDF v2, tools/estudo_edf_v2.py): {nome: (função balanço -> ponto de default, estimador da σ)}; acrescenta DP_, sigma_E_, sigma_V_, metodo_ e DD_<nome> à linha."""
    versao = versao_edf.versao_edf(); Bc, Ic = ctx.B[cnpj], ctx.I[cnpj]; tks = sorted(Ic.ticker.unique())
    tkc = ctx.TK[ctx.TK.cnpj == cnpj]
    px_c = {t: ctx.PX[t] for t in tks if t in ctx.PX}
    sp = ctx.splits(sorted(px_c, key=lambda t: px_c[t].index.min()))
    sh = next((float(ctx.SH[t]) for t in tks if t in ctx.SH.index and np.isfinite(ctx.SH[t]) and ctx.SH[t] > 0), np.nan)
    ult = Bc.iloc[-1]
    preco = np.nan
    if px_c:
        tm = max(px_c, key=lambda t: (px_c[t].close * px_c[t].volume).sum()); p = px_c[tm]; preco = float(p.close.iloc[-1]) if len(p) else np.nan
    if fixa is None: Q, esc = serie_quantidades(Bc, ctx.FRE.get(cnpj, pd.DataFrame(columns=['avail', 'ds', 'qt_on', 'qt_pn'])), sp, sh, float(ult.PL) if pd.notna(ult.PL) else np.nan, preco)
    else: Q, esc = pd.DataFrame(), []
    rows = []; cal_all = ctx.IB.index
    for t in ctx.datas:
        ativos = Ic[(Ic.inicio <= t) & (Ic.fim >= t)].ticker.unique()
        if len(ativos) == 0: continue
        row = dict(cnpj=cnpj, data=t)
        b = balanco_em(Bc, t) if fixa is None else pd.Series(dict(PC=fixa['DP'], PNC=0.0, PL=np.nan, dt_refer=t, dt_receb=t))
        if b is None: rows.append(dict(row, motivo='sem balanço', status='excluída')); continue
        row.update(dt_refer=b.dt_refer, dt_receb=b.dt_receb)
        cal = cal_all[cal_all <= t][-nuc.N_PREG:].values
        D = po.ponto_default(b, versao)
        win = [(tk_, px_c[tk_].loc[(px_c[tk_].index >= cal[0]) & (px_c[tk_].index <= t)]) for tk_ in ativos if tk_ in px_c]
        win = [(tk_, w) for tk_, w in win if len(w)]
        if not win: rows.append(dict(row, DP=D, motivo='sem cotação', status='excluída')); continue
        px = pd.concat([w.reset_index().assign(ticker=tk_)[['ticker', 'date', 'close', 'volume']] for tk_, w in win], ignore_index=True)
        tkt = tkc[tkc.ticker.isin(ativos)]
        Qt = Q[Q.avail <= t] if fixa is None else pd.DataFrame(dict(avail=[t], ds=[t], qon=[fixa['qon']], qpn=[fixa['qpn']], q=[fixa['qon'] + fixa['qpn']], fonte=['diária']))
        cdi = cdi_em(ctx.CDI, t); r = np.log(1 + cdi / 100)
        try: o = estima(cal, px, tkt, Qt, esc, float(b.PL) if pd.notna(b.PL) else np.nan, D, r, cdi, ctx.IB)
        except Exception as ex: o = dict(motivo='erro: ' + repr(ex)[:60])
        if versao == 'v2b':      # o `o` acima é o da versão atual (dá a EDF do sinal de estresse); sem sinal, refaz sem fornecedores e adiantamentos
            sinal = estresse.motivos(cnpj, t, b.PL, o.get('DD'))
            if not sinal:
                D = po.dp_sem_comercial(b)
                try: o = estima(cal, px, tkt, Qt, esc, float(b.PL) if pd.notna(b.PL) else np.nan, D, r, cdi, ctx.IB)
                except Exception as ex: o = dict(motivo='erro: ' + repr(ex)[:60])
            o['sinal_estresse'] = sinal
        if (t - pd.Timestamp(b.dt_refer)).days > 548: o['flags'] = (o.get('flags') or '') + ('; ' if o.get('flags') else '') + 'balanço defasado'
        for nome, (dp, est) in (variantes or {}).items():
            try: v = estima(cal, px, tkt, Qt, esc, float(b.PL) if pd.notna(b.PL) else np.nan, dp(b), r, cdi, ctx.IB, estimador=est)
            except Exception: v = {}
            row.update({f'{k}_{nome}': v.get(k, np.nan) for k in ('DP', 'sigma_E', 'sigma_V', 'metodo', 'DD')})
        mot = o.pop('motivo', None); rows.append({**row, **o, 'DP': D, 'motivo': mot, 'status': 'analisada' if mot is None else 'excluída'})
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ default em 12 meses e episódios
def episodios_abertos(path):
    """Datas de eventos de episódio (situacao = default ou continuacao, sem terceiro) por companhia: (cnpj, data)."""
    E = pd.read_csv(path, dtype=str); E = E[E.situacao.isin(['default', 'continuacao']) & (E.terceiro != 'True')]
    return pd.DataFrame({'cnpj': E.cnpj, 'data': pd.to_datetime(E.data_entrega)}).drop_duplicates().reset_index(drop=True)

def em_episodio(cnpjs, datas, EP, janela=JANELA_EPISODIO):
    """Booleano: a companhia tem episódio de default em curso em t (um default ou documento de continuação em (t - janela, t])."""
    X = pd.DataFrame({'cnpj': list(cnpjs), 't': pd.to_datetime(list(datas))}); X['i'] = range(len(X))
    m = X.merge(EP, on='cnpj'); m = m[(m.data <= m.t) & (m.data > m.t - pd.Timedelta(days=janela))]
    out = np.zeros(len(X), dtype=bool); out[m.i.unique()] = True
    return out

def monta_amostra(P, D, EP, data_base):
    """Acrescenta o default em 12 meses (D: defaults da base limpa) e retira a companhia com episódio em curso na data. `default_12m` é NaN quando a janela passa de data_base."""
    P = P.copy(); P['em_episodio'] = em_episodio(P.cnpj, P.data, EP)
    n_ep = P.groupby('data').em_episodio.sum()
    P = P[~P.em_episodio].drop(columns='em_episodio').reset_index(drop=True)
    y = matrizes.default_em_12m(P.cnpj, P.data, D).astype(float)
    P['default_12m'] = np.where(P.data + pd.DateOffset(months=12) <= pd.Timestamp(data_base), y, np.nan)
    return P, n_ep

# ------------------------------------------------------------------ carga a partir de disco
def _universo(base):
    """Balanços e intervalos de negociação das companhias não financeiras: (B, I, TK, tickers.csv)."""
    work, raw = os.path.join(base, 'work'), os.path.join(base, 'raw')
    B = pd.read_parquet(os.path.join(work, 'balancos.parquet')); B = B[B.plano == 'padrao']
    B = B.sort_values(['cnpj', 'dt_refer', 'dt_receb', 'doc']).drop_duplicates(['cnpj', 'dt_refer', 'dt_receb'], keep='first')  # ITR e DFP no mesmo dia: a DFP
    versao = versao_edf.versao_edf()
    if versao in versao_edf.OPERACIONAIS:
        W = pd.read_parquet(os.path.join(work, 'operacionais.parquet'))      # gravado por build_cvm.py na v2 e na v2b
        if versao == 'v2b' and 'COM_PC' not in W: raise ValueError('work/operacionais.parquet sem a parte comercial: rode build_cvm.py com a v2b')
        B = po.junta(B, W)
    tk = pd.read_csv(os.path.join(work, 'tickers.csv'), dtype=str)
    for c in ('qtd_on_unit', 'qtd_pn_unit'): tk[c] = pd.to_numeric(tk[c], errors='coerce')
    cad = es.le_cadastro(os.path.join(raw, 'cad_cia_aberta.csv'), tk)
    nao_fin = set(cad.cnpj[~cad.financeira]); B = B[B.cnpj.isin(nao_fin)]
    ano = max(pd.Timestamp(ULTIMO_T).year, pd.Timestamp.now().year)
    I = listagem.intervalos(listagem.le_fca(raw, 2010, ano, ano - 1))
    I = I[I.cnpj.isin(set(B.cnpj)) & I.ticker.str.match(r'^[A-Z0-9]{4}\d{1,2}$')].copy()
    # companhia cancelada deixa de contar a partir da data de cancelamento
    canc = pd.to_datetime(pd.read_csv(os.path.join(raw, 'cad_cia_aberta.csv'), sep=';', encoding='latin1', dtype=str).drop_duplicates('CNPJ_CIA', keep='last').set_index('CNPJ_CIA').DT_CANCEL, errors='coerce')
    I['fim'] = [min(f, canc.get(c)) if pd.notna(canc.get(c)) else f for c, f in zip(I.cnpj, I.fim)]
    suf = I.ticker.str.extract(r'(\d{1,2})$')[0]
    cl = np.select([suf == '3', suf.isin(['4', '5', '6', '7', '8']), suf == '11'], ['ON', 'PN', 'UNIT'], 'PN')
    TK = I[['cnpj', 'ticker']].assign(classe=cl).merge(tk[['ticker', 'classe', 'qtd_on_unit', 'qtd_pn_unit']].rename(columns={'classe': 'classe_tk'}), on='ticker', how='left')
    TK['classe'] = TK.classe_tk.fillna(TK.classe); TK = TK.drop(columns='classe_tk')
    return B, I, TK

def carrega(base, datas, log=print):
    """Contexto a partir de work/, raw/ e saida/historico/ do repositório."""
    work, raw = os.path.join(base, 'work'), os.path.join(base, 'raw'); pasta = os.path.join(raw, 'precos_hist')
    B, I, TK = _universo(base)
    PX = le_precos_hist(pasta, sorted(I.ticker.unique()))
    IB = pd.read_parquet(os.path.join(pasta, '_BVSP.parquet')).set_index('date').close
    CDI = cdi_sgs4389(raw, pd.Timestamp(ULTIMO_T) + pd.Timedelta(days=5))
    FRE = le_fre(raw)
    sh = pd.read_csv(os.path.join(work, 'shares_yahoo.csv'), dtype={'ticker': str}).set_index('ticker').shares
    log(f'contexto: {B.cnpj.nunique()} companhias não financeiras, {len(I)} tickers ({len(PX)} com preço), {len(datas)} datas')
    return Contexto(B, I, TK, PX, IB, CDI, FRE, sh, datas)

def _universo_tickers(base): return sorted(_universo(base)[1].ticker.unique())

def carrega_universo(base):
    """Tickers (sem .SA) das companhias não financeiras do painel, a baixar do Yahoo (lista usada por run_painel.py antes de carregar os preços)."""
    return _universo_tickers(base)

_CTX = None
def _init(base, datas):
    global _CTX; _CTX = carrega(base, datas, log=lambda *a: None)

def _trabalha(args):
    cnpj, destino = args
    arq = os.path.join(destino, cnpj.replace('/', '').replace('.', '').replace('-', '') + '.parquet')
    try: df = processa_empresa(_CTX, cnpj)
    except Exception as ex: df = pd.DataFrame([dict(cnpj=cnpj, motivo='erro: ' + repr(ex)[:80], status='excluída')])
    df.to_parquet(arq, index=False); return cnpj, len(df)

def roda_painel(base, datas, destino, nproc=1, log=print):
    """Estima o KMV de todas as companhias (um parquet por companhia em `destino`, retomável) e retorna o DataFrame concatenado."""
    os.makedirs(destino, exist_ok=True)
    ctx = carrega(base, datas, log=log); feitos = {f[:-8] for f in os.listdir(destino) if f.endswith('.parquet')}
    nome = lambda c: c.replace('/', '').replace('.', '').replace('-', '')
    pend = [c for c in ctx.cnpjs if nome(c) not in feitos]
    log(f'KMV trimestral: {len(ctx.cnpjs)} companhias, {len(ctx.cnpjs) - len(pend)} já calculadas, {len(pend)} a calcular')
    t0 = time.time()
    if nproc > 1 and pend:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(nproc, initializer=_init, initargs=(base, datas)) as pool:
            for i, (c, n) in enumerate(pool.imap_unordered(_trabalha, [(c, destino) for c in pend], chunksize=2), 1):
                if i % 20 == 0 or i == len(pend): log(f'  {i}/{len(pend)} companhias ({time.time() - t0:.0f} s)')
    else:
        global _CTX; _CTX = ctx
        for i, c in enumerate(pend, 1):
            _trabalha((c, destino))
            if i % 20 == 0 or i == len(pend): log(f'  {i}/{len(pend)} companhias ({time.time() - t0:.0f} s)')
    return pd.concat([pd.read_parquet(os.path.join(destino, f'{nome(c)}.parquet')) for c in ctx.cnpjs if os.path.exists(os.path.join(destino, f'{nome(c)}.parquet'))], ignore_index=True)
