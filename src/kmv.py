"""Merton/KMV 1 ano. Uso: python kmv.py <work_dir> <precos.csv> <r_anual_cdi_%>
precos.csv (longo): ticker,date,close,adjclose,volume  (ticker sem .SA)"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import norm
W, PRE, CDI = sys.argv[1], sys.argv[2], float(sys.argv[3])
IBOV = sys.argv[4] if len(sys.argv) > 4 else os.path.join(W, 'ibov.csv')
PREMIO = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05  # prêmio de risco de mercado (CAPM) sobre o CDI
BETA_MIN, BETA_MAX = 0.0, 3.0
T, N_PREG, SV_MIN = 1.0, 260, 0.050
QUEBRA_V = 0.7
DEBUG = {}
SERIES = {}  # cnpj -> série (E_t, V_t) do KMV iterativo
r = np.log(1 + CDI / 100)
r_d = (1 + CDI / 100) ** (1 / 252) - 1  # CDI diário simples
IB = pd.read_csv(IBOV, parse_dates=['date']).set_index('date').close

def beta(ret_a, ret_m):
    """β por MQO dos excessos de retorno (já líquidos de r_d) contra o Ibovespa; truncado em [0; 3]. NaN com < 30 observações."""
    ok = np.isfinite(ret_a) & np.isfinite(ret_m)
    if ok.sum() < 30 or np.var(ret_m[ok]) <= 0: return np.nan
    return float(np.clip(np.cov(ret_a[ok], ret_m[ok])[0, 1] / np.var(ret_m[ok], ddof=1), BETA_MIN, BETA_MAX))

FIN_SET = {'Bancos', 'Seguradoras e Corretoras', 'Intermediação Financeira', 'Bolsas de Valores/Mercadorias e Futuros',
           'Arrendamento Mercantil', 'Securitização de Recebíveis', 'Crédito Imobiliário', 'Factoring',
           'Emp. Adm. Part. - Bancos', 'Emp. Adm. Part. - Intermediação Financeira', 'Emp. Adm. Part. - Seguradoras e Corretoras',
           'Emp. Adm. Part. - Crédito Imobiliário', 'Emp. Adm. Part. - Arrendamento Mercantil', 'Emp. Adm. Part. - Securitização de Recebíveis'}
FIN_TICKERS = {'ITSA'}  # Itaúsa: holding financeira fora dos setores financeiros da CVM

import merton
_ann = 252  # anualização dos retornos diários (padrão B3)
bs_call = lambda V, D, s: merton.bs_call(V, D, s, r, T)
inv_V = lambda E, D, s: merton.inv_V(E, D, s, r, T)
kmv_iter = lambda Es, D, sE, maxit=200, tol=1e-6: merton.kmv_iter(Es, D, sE, r, T, _ann, maxit, tol)
kmv_2eq = lambda E, D, sE: merton.kmv_2eq(E, D, sE, r, T)

emp = pd.read_csv(f"{W}/empresas.csv", dtype={'cnpj': str}); tk = pd.read_csv(f"{W}/tickers.csv", dtype=str)
for c in ('qtd_on_unit', 'qtd_pn_unit'): tk[c] = pd.to_numeric(tk[c], errors='coerce')
if 'remapeado_de' not in tk: tk['remapeado_de'] = np.nan
# overrides manuais: raiz do ticker -> flag
OVR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'overrides.csv')
ovr = pd.read_csv(OVR, dtype=str).dropna(subset=['raiz']) if os.path.exists(OVR) else pd.DataFrame(columns=['raiz', 'flag'])
ovr_flag = ovr.groupby('raiz').flag.apply(list).to_dict()
P = pd.read_csv(PRE, parse_dates=['date']).sort_values(['ticker', 'date'])
cal = np.sort(P.date.unique())[-N_PREG:]; d_ult = cal[-1]
P = P[P.date.isin(cal)]
P_bruto = P.copy()

# --- (1) erro de dado: só pregões com volume > 0; descarta close <= 0,01 e aplica Hampel em duas passadas sobre ln(close):
#     (1) mediana móvel centrada de 11 pregões, limite 1,0; (2) só pregões de baixo volume financeiro (< 5% da mediana do ticker),
#     mediana centrada de 21 pregões, limite 0,5. Repete as duas até não haver novos descartes.
H1_J, H1_K, H2_J, H2_K, H2_VOL = 11, 1.0, 21, 0.5, 0.05
def descartes(g):
    """(close<=0,01, descartados na passada 1, descartados na passada 2) -- conjuntos de datas."""
    lp = set(g.date[(g.volume > 0) & (g.close <= 0.01)])
    t = g[(g.volume > 0) & (g.close > 0.01)]
    d, x = t.date.values, np.log(t.close.values)
    vf = (t.close * t.volume).values; low = vf < H2_VOL * np.median(vf) if len(vf) else vf < 0
    keep = np.ones(len(x), bool); p1, p2 = set(), set()
    while True:
        novo = False
        idx = np.where(keep)[0]
        if len(idx) >= 6:
            m = pd.Series(x[idx]).rolling(H1_J, center=True, min_periods=6).median().values
            bad = np.abs(x[idx] - m) > H1_K
            if bad.any(): keep[idx[bad]] = False; p1 |= {pd.Timestamp(v) for v in d[idx[bad]]}; novo = True
        idx = np.where(keep)[0]
        if len(idx) >= 11:
            m = pd.Series(x[idx]).rolling(H2_J, center=True, min_periods=11).median().values
            bad = low[idx] & (np.abs(x[idx] - m) > H2_K)
            if bad.any(): keep[idx[bad]] = False; p2 |= {pd.Timestamp(v) for v in d[idx[bad]]}; novo = True
        if not novo: break
    return {pd.Timestamp(v) for v in lp}, p1, p2
REM = {tk_: descartes(g) for tk_, g in P.groupby('ticker')}
_rm = pd.MultiIndex.from_tuples([(k, d) for k, v in REM.items() for d in (v[0] | v[1] | v[2])], names=['ticker', 'date'])
P = P[(P.volume > 0) & (P.close > 0.01)]
P = P[~pd.MultiIndex.from_frame(P[['ticker', 'date']]).isin(_rm)].copy()  # P = pregões negociados e válidos
P['vfin'] = P.close * P.volume

# --- (2) eventos societários (quantidade em circulação sem tesouraria, ITR/DFP consecutivos)
# Normalização de escala: a CVM não informa a escala da composição de capital (algumas companhias informam em milhares).
LN3, LN1000, LN12, LN15, LR_EV = np.log(3), np.log(1000), np.log(1.2), np.log(1.5), 0.30
PVPA_MIN, PVPA_MAX = 0.05, 50.0  # faixa plausível do P/VPA
QH = pd.read_csv(f"{W}/qtd_historico.csv", dtype={'cnpj': str}, parse_dates=['dt_refer']).sort_values(['cnpj', 'dt_refer'])
QGRP = {cn: g.reset_index(drop=True) for cn, g in QH.groupby('cnpj')}
SH = pd.read_csv(f"{W}/shares_yahoo.csv", dtype={'ticker': str}).set_index('ticker').shares if os.path.exists(f"{W}/shares_yahoo.csv") else pd.Series(dtype=float)

_fd = f"{W}/fundamentus.csv"  # terceira fonte de quantidade (src/shares_fundamentus.py); ausente/vazio -> só CVM e Yahoo
FUND = pd.read_csv(_fd, dtype={'ticker': str}).drop_duplicates('ticker').set_index('ticker') if os.path.exists(_fd) and os.path.getsize(_fd) > 0 else pd.DataFrame()
FUND_COLS = {'nro_acoes': 'fund_nro_acoes', 'div_bruta': 'fund_div_bruta', 'div_liquida': 'fund_div_liquida', 'vol_med_2m': 'fund_vol_2m', 'subsetor': 'fund_subsetor'}
_sp = f"{W}/splits_yahoo.csv"
SPLITS = {}  # ticker -> [(data, fator)] ordenado; fator < 1 = grupamento. Os preços do Yahoo (close) já vêm ajustados a estes splits.
if os.path.exists(_sp):
    for t_, d_, f_ in pd.read_csv(_sp, dtype={'ticker': str}).itertuples(index=False): SPLITS.setdefault(t_, []).append((pd.Timestamp(d_), float(f_)))
    SPLITS = {k: sorted(v) for k, v in SPLITS.items()}

def normaliza_qtd(cn, q_fallback, tickers_ord, PL, preco):
    """Retorna (qs, ds, k_latest, fonte, shares, qtd_cvm, eventos_escala): quantidades normalizadas dos ITR/DFP (k ∈ {0,3,6}).
    Mais recente: k que aproxima q·10^k das ações do Yahoo (resíduo < ln 3); senão P/B em [0,05; 50]; senão k = 0 sem validação.
    Anteriores: k que aproxima da mais recente normalizada; resíduo > ln 1000 descarta o trimestre."""
    g = QGRP.get(cn)
    qs = list(g.qt_total.astype(float)) if g is not None else [q_fallback]
    ds = list(g.dt_refer) if g is not None else [pd.Timestamp(cal[-1])]
    ql = qs[-1]; sh = next((float(SH[x]) for x in tickers_ord if x in SH.index and np.isfinite(SH[x]) and SH[x] > 0), np.nan)
    k0, fonte = 0, 'sem validação'
    if np.isfinite(sh):
        kk = min((0, 3, 6), key=lambda k: abs(np.log(ql * 10.0 ** k / sh)))
        if abs(np.log(ql * 10.0 ** kk / sh)) < LN3: k0, fonte = kk, 'yahoo'
    if fonte != 'yahoo' and PL is not None and np.isfinite(PL) and PL > 0 and np.isfinite(preco):
        for k in (0, 3, 6):
            if 0.05 <= ql * 10.0 ** k * preco / PL <= 50: k0, fonte = k, 'P/B'; break
    out_q, out_d, esc = [ql * 10.0 ** k0], [ds[-1]], []
    if k0: esc.append(dict(tipo='escala', data=ds[-1], k=k0, dt_ant=ds[-1], dt_novo=ds[-1], dq=np.nan, descartado=False))
    ref = out_q[0]
    for i in range(len(qs) - 2, -1, -1):
        k = min((0, 3, 6), key=lambda k: abs(np.log(qs[i] * 10.0 ** k / ref)))
        if abs(np.log(qs[i] * 10.0 ** k / ref)) > LN1000:
            esc.append(dict(tipo='qtd descartada', data=ds[i], k=np.nan, dt_ant=ds[i], dt_novo=ds[i], dq=np.nan, descartado=True)); continue
        if k: esc.append(dict(tipo='escala', data=ds[i], k=k, dt_ant=ds[i], dt_novo=ds[i], dq=np.nan, descartado=False))
        out_q.insert(0, qs[i] * 10.0 ** k); out_d.insert(0, ds[i])
    return out_q, out_d, k0, fonte, sh, ql, esc

def detecta_eventos(qs, ds, lr):
    """Evento se |ln(q_novo/q_antigo)| > ln 1,2 entre datas consecutivas (já normalizadas). lr: log-retornos (close) do ticker de σ_E."""
    evs = []
    for i in range(1, len(qs)):
        if pd.Timestamp(ds[i]) < cal[0]: continue
        ratio = qs[i] / qs[i - 1]; dq = ratio - 1
        if abs(np.log(ratio)) <= LN12: continue
        lo, hi = pd.Timestamp(ds[i - 1]), pd.Timestamp(ds[i])
        lq = lr[(lr.index > lo) & (lr.index <= hi)]; v = lq.values
        best = None  # grupamento/desdobramento: soma dos log-retornos em até 5 pregões consecutivos
        for st in range(len(v)):
            sm = 0.0
            for ln_ in range(1, 6):
                if st + ln_ > len(v): break
                sm += v[st + ln_ - 1]; res = abs(sm + np.log(ratio))
                if abs(sm) > LR_EV and res < LR_EV and (best is None or res < best[0]): best = (res, lq.index[st], sm)
        ev = dict(dq=dq, dt_ant=lo, dt_novo=hi, fator=ratio, truncar=False, slr=best[2] if best is not None else np.nan)
        if best is not None: ev.update(tipo='grupamento/desdobramento', data=pd.Timestamp(best[1]))
        else:
            if len(lq) and lq.abs().max() > LR_EV: ev['data'] = pd.Timestamp(lq.abs().idxmax()); big = True
            else:
                dd_ = cal[cal <= np.datetime64(hi)]; ev['data'] = pd.Timestamp(dd_[-1] if len(dd_) else cal[0]); big = False
            ev['tipo'] = 'emissão/conversão' if big else 'emissão/conversão (sem confirmação de preço)'; ev['truncar'] = bool(abs(np.log(ratio)) > LN15 and big)
        ev['degrau'] = best is not None or big
        evs.append(ev)
    return evs

_ph = os.path.join(W, 'precos_historico.csv')
PRECO_HIST = set(pd.read_csv(_ph, dtype=str).ticker) if os.path.exists(_ph) else set()  # preço vindo do histórico (falha no download)
_qm = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'qtd_manual.csv')  # override manual da quantidade (prioridade sobre qualquer decisão)
MANUAL = {}
if os.path.exists(_qm):
    for r_ in pd.read_csv(_qm, dtype={'ticker': str}).dropna(subset=['ticker']).itertuples(index=False):
        a_, b_ = pd.to_numeric(r_.qtd_on, errors='coerce'), pd.to_numeric(r_.qtd_pn, errors='coerce')
        a_, b_ = (0.0 if pd.isna(a_) else float(a_)), (0.0 if pd.isna(b_) else float(b_))
        if a_ + b_ > 0: MANUAL[r_.ticker.strip().upper()] = dict(qtd_on=a_, qtd_pn=b_, data_ref=str(r_.data_ref), fonte=str(r_.fonte) if pd.notna(r_.fonte) else 'sem fonte')
rows = []; TR = []
for _, e in emp.iterrows():
    out = dict(empresa=e.DENOM_COMERC if isinstance(e.DENOM_COMERC, str) else e.nome_fca, razao_social=e.DENOM_SOCIAL if isinstance(e.DENOM_SOCIAL, str) else e.nome_fca,
               cnpj=e.cnpj, setor=e.SETOR_ATIV, tickers_fca=e.tickers, situacao_cvm=e.SIT, situacao_emissor=e.SIT_EMISSOR,
               data_balanco=e.dt_bal, fonte_balanco=e.fonte)
    flags = []; motivo = None
    fin = (e.SETOR_ATIV in FIN_SET) or any(t[:4] in FIN_TICKERS for t in str(e.tickers).split(','))
    if fin: flags.append('financeira')
    if e.SIT == 'CANCELADA': motivo = 'registro CVM cancelado'
    elif pd.isna(e.dt_bal): motivo = 'sem balanço'
    elif fin: motivo = 'financeira'
    t = tk[tk.cnpj == e.cnpj]
    px = P[P.ticker.isin(t.ticker)]  # só pregões negociados, sem erros de preço
    liq = px.groupby('ticker').agg(vf=('vfin', 'sum'), dias=('volume', 'size'))
    if motivo is None and (liq.empty or liq.vf.max() <= 0): motivo = 'sem cotação'
    for raiz in sorted({x[:4] for x in str(e.tickers).split(',')} & set(ovr_flag)): flags += ovr_flag[raiz]
    if motivo is None and t.remapeado_de.notna().any() and set(t.ticker[t.remapeado_de.notna()]) & set(liq.index): flags.append('ticker remapeado')
    if motivo is None:
        tmain = liq.vf.idxmax(); out['ticker'] = tmain
        out['classe_sigma'] = t.set_index('ticker').classe[tmain]
        cov = liq.dias[tmain] / N_PREG; out['pct_pregoes'] = cov
        if cov < 0.8: flags.append('ilíquido')
        sb = P_bruto[(P_bruto.ticker == tmain) & (P_bruto.volume > 0) & (P_bruto.close > 0)].set_index('date').close.dropna()
        sE_bruta = np.std(np.diff(np.log(sb.values)), ddof=1) * np.sqrt(252) if len(sb) > 2 else np.nan
        s = px[px.ticker == tmain].set_index('date').close
        lr = np.log(s).diff().dropna()
        if len(FUND) and tmain in FUND.index:
            for c_, o_ in FUND_COLS.items():
                if c_ in FUND: out[o_] = FUND.at[tmain, c_]
        tord = [tmain] + [x for x in liq.vf.sort_values(ascending=False).index if x != tmain]
        qs_n, ds_n, k0, fonte_k, sh_y, q_cvm, esc = normaliza_qtd(e.cnpj, float(e.qt_on or 0) + float(e.qt_pn or 0), tord, float(e.PL) if pd.notna(e.PL) else np.nan, s.iloc[-1])
        out.update(qtd_cvm=q_cvm, k_qtd=k0, fonte_k=fonte_k, shares_yahoo=sh_y, n_trim_descartados=sum(1 for x in esc if x.get('descartado')))
        if fonte_k == 'sem validação': flags.append('qtd sem validação externa')
        # splits do Yahoo (ticker de σ_E) até o último ITR: os preços já estão ajustados, então os ITRs na base pré-split vão para a base pós-split.
        # A base de cada ITR é a da composição informada (pode já ser pós-split mesmo com fim de trimestre anterior à data do split): só se converte
        # até o salto de quantidade entre ITRs consecutivos que bate com o fator (|ln(q_i/q_{i-1}) − ln fator| < 0,3), ainda pré-split no 1º deles.
        # Split posterior ao primeiro ITR sem esse salto (nem antes nem depois do último ITR) é "não refletido" na CVM: entra na regra (a) da decisão de quantidade.
        spl = SPLITS.get(tmain, []); conv = False; nao_ref = []
        for d_sp, fc in spl:
            if d_sp <= pd.Timestamp(ds_n[0]): continue  # todos os ITRs já são pós-split
            salto = [i_ for i_ in range(1, len(qs_n)) if pd.Timestamp(ds_n[i_ - 1]) < d_sp and abs(np.log(qs_n[i_] / qs_n[i_ - 1]) - np.log(fc)) < LR_EV]
            if not salto: nao_ref.append((d_sp, fc))
            elif d_sp <= pd.Timestamp(ds_n[-1]):
                for k_ in range(salto[-1]): qs_n[k_] *= fc
                conv = True
        if conv: flags.append('qtd ITR convertida para base pós-split')
        out['converteu_base_split'] = conv
        def eventos_sigma(qs, ds):
            """Eventos societários, quantidade em degrau f(t) = q(t)/q_atual, valor de mercado M da classe σ_E e σ_E."""
            evs = esc + (detecta_eventos(qs, ds, lr) if len(s) > 2 else [])
            ev_real = [x for x in evs if x.get('degrau')]
            # cada evento (grupamento, emissão) muda q a partir do pregão do evento
            f = pd.Series(1.0, index=pd.DatetimeIndex(cal))
            for x in ev_real: f[f.index < x['data']] /= x['fator']
            M = (s * f.reindex(s.index)).dropna()  # valor de mercado da classe σ_E (a menos de constante)
            lrM = np.log(M).diff().dropna()
            for x in ev_real:
                if x['tipo'] == 'emissão/conversão': lrM = lrM.drop(index=x['data'], errors='ignore')  # retorno do dia do evento fora
            sE = np.std(lrM.values, ddof=1) * np.sqrt(252) if len(lrM) > 1 else np.nan
            sE_rb = 1.4826 * np.median(np.abs(lrM - np.median(lrM))) * np.sqrt(252) if len(lrM) else np.nan  # só diagnóstico
            return evs, ev_real, f, M, sE, sE_rb
        evs, ev_real, f, M, sE, sE_rb = eventos_sigma(qs_n, ds_n)
        out.update(sigma_E_bruta=sE_bruta, sigma_E_robusta=sE_rb)
        def flags_eventos(evs):
            return [('qtd ITR corrigida (escala ×10^k)' if x['tipo'] == 'escala' else 'trimestre de qtd descartado (erro de dado)' if x['tipo'] == 'qtd descartada' else x['tipo']) for x in evs]
        flags = list(dict.fromkeys(flags + flags_eventos(evs)))
        data_trunc = max([x['data'] for x in ev_real if x['truncar']], default=None)
        if ev_real:
            ult = max(ev_real, key=lambda x: x['data'])
            out.update(delta_qtd=ult['dq'], data_evento=ult['data'].date().isoformat(), trimestre_evento=f"{(ult['dt_novo'].month - 1) // 3 + 1}T{ult['dt_novo'].year}")
        out['n_eventos'] = len(ev_real)
        # preço por classe: classe mais líquida dentro de ON e de PN (units não entram em E)
        cls = t.set_index('ticker').classe
        wide = px.pivot(index='date', columns='ticker', values='close').reindex(cal).ffill()  # forward-fill do último preço negociado válido
        def best(c):
            cand = [x for x in liq.index if cls.get(x) == c and liq.vf[x] > 0]
            return max(cand, key=lambda x: liq.vf[x]) if cand else None
        on, pn = best('ON'), best('PN')
        qon, qpn = float(e.qt_on or 0) * 10.0 ** k0, float(e.qt_pn or 0) * 10.0 ** k0
        usados = {tmain}
        # preço via unit (dia a dia): antes do fallback "ON sem cotação: preço PN"
        need_on, need_pn = qon > 0 and on is None, qpn > 0 and pn is None
        if need_on or need_pn:
            ut = t[(t.classe == 'UNIT') & t.qtd_on_unit.notna() & t.qtd_pn_unit.notna() & t.ticker.isin(liq.index)]
            ut = ut[ut.ticker.map(liq.vf) > 0]
            if not ut.empty:
                u = ut.loc[ut.ticker.map(liq.vf).idxmax()]; a, b = u.qtd_on_unit, u.qtd_pn_unit; Pu = wide[u.ticker]
                pos = lambda x: x.where(x > 0).ffill()
                if on is None and pn is None:
                    wide['ON_unit'] = wide['PN_unit'] = pos(Pu / (a + b)); on, pn = 'ON_unit', 'PN_unit'
                elif on is not None and pn is None:
                    wide['PN_unit'] = pos((Pu - a * wide[on]) / b); pn = 'PN_unit'; usados.add(on)
                elif pn is not None and on is None:
                    wide['ON_unit'] = pos((Pu - b * wide[pn]) / a); on = 'ON_unit'; usados.add(pn)
                usados.add(u.ticker); flags.append('preço derivado da unit')
        if qon > 0 and on is None: flags.append('ON sem cotação: preço PN'); on = pn
        if qpn > 0 and pn is None: flags.append('PN sem cotação: preço ON'); pn = on
        if on is None and pn is None: motivo = 'sem cotação ON/PN'
        elif sum(1 for x in cls.index if cls[x] == 'PN' and x in liq.index) > 1: flags.append('várias classes PN: preço da mais líquida')
    if motivo is None and np.isfinite(sh_y) and sh_y > 0 and not tmain.endswith('11') and qon + qpn > 0:
        # (A1) conferência da quantidade pós-ITR: E (qtd CVM normalizada × preços) contra o Yahoo (ações × último preço do ticker σ_E).
        # Divergência > fator 3: o Yahoo só substitui a CVM se (B) um grupamento/desdobramento posterior ao último ITR for confirmado pelo preço
        # com a razão Yahoo/CVM, ou (C) o P/VPA com a CVM estiver fora de [0,05; 50] e com o Yahoo dentro. Se um evento confirmado do último trimestre
        # (CVM coerente com ele) explica a razão, o Yahoo está defasado (A). Demais casos: mantém a CVM.
        E_pre = f.iloc[-1] * (qon * (wide[on].iloc[-1] if on else 0) + qpn * (wide[pn].iloc[-1] if pn else 0))
        if E_pre > 0 and abs(np.log(E_pre / (sh_y * s.iloc[-1]))) > LN3:
            fac = sh_y / (qon + qpn); lnr = np.log(fac); out.update(razao_yahoo_cvm=fac)
            pl = float(e.PL) if pd.notna(e.PL) else np.nan
            pvpa = lambda E_: E_ / pl if np.isfinite(pl) and pl > 0 else np.nan
            q_cvm_n = qon + qpn; q_fund = float(out['fund_nro_acoes']) if pd.notna(out.get('fund_nro_acoes')) else np.nan
            ok_f = lambda v: np.isfinite(v) and PVPA_MIN <= v <= PVPA_MAX
            ult_itr = pd.Timestamp(ds_n[-1]); pen_itr = pd.Timestamp(ds_n[-2]) if len(ds_n) > 1 else pd.Timestamp(cal[0])
            # (A) eventos confirmados pelo preço no último trimestre, com a CVM coerente (|Σlr + ln(q_novo/q_antigo)| < 0,3)
            conf = [x for x in evs if x['tipo'] == 'grupamento/desdobramento' and x['data'] > pen_itr and abs(x['slr'] + np.log(x['fator'])) < LR_EV]
            expl_A = bool(conf) and abs(lnr + sum(np.log(x['fator']) for x in conf)) < LR_EV  # Yahoo ≈ quantidade anterior ao(s) evento(s)
            # (B) salto de preço depois do último ITR compatível com a razão Yahoo/CVM (grupamento posterior ao balanço)
            w = lr[lr.index > ult_itr]; v = w.values; salto_B = None
            for st_ in range(len(v)):
                sm_ = 0.0
                for ln_ in range(1, 6):
                    if st_ + ln_ > len(v): break
                    sm_ += v[st_ + ln_ - 1]
                    if abs(sm_) > LR_EV and abs(sm_ + lnr) < LR_EV and (salto_B is None or abs(sm_ + lnr) < salto_B[0]): salto_B = (abs(sm_ + lnr), w.index[st_])
            pv_c, pv_y = pvpa(E_pre), pvpa(E_pre * fac)
            out.update(pvpa_cvm=pv_c, pvpa_yahoo=pv_y)
            # (a) splits do Yahoo que a série da CVM não reflete (depois ou dentro do período dos ITRs), cujo fator acumulado explica a divergência:
            # preços já ajustados -> qtd CVM × Π fatores na janela inteira
            Pi = float(np.prod([fc for _, fc in nao_ref])) if nao_ref else np.nan
            expl_a = bool(nao_ref) and abs(lnr - np.log(Pi)) < LR_EV
            # (0) consenso entre fontes: duas de três (CVM normalizada, Yahoo, Fundamentus) com |ln(a/b)| < ln 1,2 decidem; CVM e Yahoo divergem (> ln 3),
            # então o Fundamentus concorda com um dos dois ou com nenhum. Sem consenso (ou sem Fundamentus) valem as regras abaixo (splits etc.).
            conc = lambda a_, b_: np.isfinite(a_) and np.isfinite(b_) and a_ > 0 and b_ > 0 and abs(np.log(a_ / b_)) < LN12
            if conc(q_cvm_n, q_fund): dec, rot = 'consenso_cvm_fundamentus', 'qtd por consenso (fontes)'
            elif conc(sh_y, q_fund): dec, rot = 'yahoo_consenso_fundamentus', 'qtd por consenso (fontes)'
            elif expl_a and all(d_ > ult_itr for d_, _ in nao_ref): dec, rot = 'yahoo_split_pos_itr', f'evento pós-ITR registrado no Yahoo (fator {Pi:.3f})'
            elif expl_a: dec, rot = 'yahoo_split_nao_refletido', f'evento registrado no Yahoo e não refletido na CVM (fator {Pi:.3f})'
            elif expl_A: dec, rot = 'cvm_yahoo_defasado', 'Yahoo defasado (evento confirmado)'
            elif salto_B is not None: dec, rot = 'yahoo_grupamento_pos_itr', 'qtd substituída pelo Yahoo (grupamento/escala pós-ITR)'
            elif not ok_f(pv_c) and ok_f(pv_y): dec, rot = 'yahoo_pvpa', 'qtd substituída pelo Yahoo (P/VPA fora da faixa)'
            else: dec, rot = 'cvm_sem_resolucao', 'qtd divergente sem resolução'
            out['decisao_qtd'] = dec; flags.append(rot)
            if dec == 'yahoo_consenso_fundamentus': flags.append('qtd substituída pelo Yahoo (consenso)')
            if dec.startswith('yahoo'):
                mult = Pi if expl_a else fac  # (a): CVM × Π (≈ Yahoo), sem "trimestre" novo; demais: quantidade do Yahoo entra como último trimestre
                qon, qpn = qon * mult, qpn * mult
                out.update(qtd_cvm_antes=qon / mult + qpn / mult, fator_qtd_yahoo=mult)
                if expl_a: evs, ev_real, f, M, sE, sE_rb = eventos_sigma([q * mult for q in qs_n], ds_n)
                else: evs, ev_real, f, M, sE, sE_rb = eventos_sigma(qs_n + [qs_n[-1] * fac], ds_n + [pd.Timestamp(cal[-1])])
                out.update(sigma_E_robusta=sE_rb)
                flags = list(dict.fromkeys(flags + flags_eventos(evs)))
                data_trunc = max([x['data'] for x in ev_real if x['truncar']], default=None)
                if ev_real:
                    ult = max(ev_real, key=lambda x: x['data'])
                    out.update(delta_qtd=ult['dq'], data_evento=ult['data'].date().isoformat(), trimestre_evento=f"{(ult['dt_novo'].month - 1) // 3 + 1}T{ult['dt_novo'].year}")
                out['n_eventos'] = len(ev_real)
    if motivo is None and MANUAL:
        mt_ = [x for x in t.ticker if x in MANUAL]
        if mt_:
            m_ = MANUAL[mt_[0]]; q0 = qon + qpn
            qon, qpn = m_['qtd_on'], m_['qtd_pn']
            out.update(qtd_cvm_antes=q0, fator_qtd_yahoo=(qon + qpn) / q0 if q0 > 0 else np.nan, decisao_qtd='manual', qtd_manual_ref=m_['data_ref'])
            # a quantidade manual vale para a janela inteira (sem eventos); substitui qualquer decisão anterior
            evs, ev_real, f, M, sE, sE_rb = eventos_sigma([qon + qpn] * len(qs_n), ds_n)
            out.update(sigma_E_robusta=sE_rb); data_trunc = None; out['n_eventos'] = 0
            flags = [x for x in flags if x not in ('qtd divergente sem resolução', 'Yahoo defasado (evento confirmado)', 'emissão/conversão', 'emissão/conversão (sem confirmação de preço)', 'grupamento/desdobramento',
                                                   'qtd ITR corrigida (escala ×10^k)', 'trimestre de qtd descartado (erro de dado)') and x != 'qtd por consenso (fontes)' and not x.startswith(('qtd substituída pelo Yahoo', 'evento pós-ITR', 'evento registrado no Yahoo'))]
            flags = list(dict.fromkeys(flags + flags_eventos(evs) + [f"qtd manual ({m_['fonte']})"]))
    if motivo is None:
        usados |= {x for x in (on, pn) if x in liq.index}
        out['tickers_preco'] = ','.join(sorted(usados))
        if usados & PRECO_HIST: flags.append('preço do histórico (falha no download)')
        Es = f * (qon * (wide[on] if on else 0) + qpn * (wide[pn] if pn else 0))
        Es = Es.dropna(); Es = Es[Es > 0]
        reais = sorted(x for x in usados if x in REM)
        n_lp = sum(len(REM[x][0]) for x in reais); n_p1 = sum(len(REM[x][1]) for x in reais); n_p2 = sum(len(REM[x][2]) for x in reais)
        n_rem = n_lp + n_p1 + n_p2
        dts = lambda k: '; '.join(f"{x}:{pd.Timestamp(d).date()}" for x in reais for d in sorted(REM[x][k]))
        if n_rem:
            out.update(n_removidos=n_rem, n_pass1=n_p1, n_pass2=n_p2, n_close_baixo=n_lp, datas_removidas='; '.join(z for z in (dts(0), dts(1), dts(2)) if z))
            flags.append(f"erro de preço removido ({n_rem} pregões)")
        out['tipo_tratamento'] = '; '.join(dict.fromkeys(
            (['erro de dado'] if n_rem else []) + [x['tipo'] for x in evs]))
        out['data_preco'] = pd.Timestamp(px.date.max()).date().isoformat()
        E = Es.iloc[-1]; D = float(e.PC or 0) + 0.5 * float(e.PNC or 0)
        out.update(E=E, sigma_E=sE, PC=float(e.PC or 0), PNC=float(e.PNC or 0), DP=D, qt_on=qon, qt_pn=qpn)
        if out['data_preco'] < pd.Timestamp(d_ult).date().isoformat(): flags.append('preço defasado')
        if D <= 0: motivo = 'DP nulo'
        elif not np.isfinite(sE) or sE <= 0: motivo = 'σ_E inválida'
    if motivo is None:
        def resolve(Ser, sig):
            """KMV iterativo (série truncada após emissão grande e após quebras estruturais |Δln V| > 0,7, se >= 60 pregões);
            2 equações como fallback (também se σ_V > σ_E); σ_V ingênua de Bharath-Shumway se degenerada (σ_V < 0,050)."""
            S = Ser if data_trunc is None else Ser[Ser.index > data_trunc]
            El = Ser.iloc[-1]; it_res = None
            if data_trunc is None or len(S) >= 60:
                while True:
                    try: Vs, sV, it = kmv_iter(S.values, D, sig)
                    except Exception: break
                    bad = np.where(np.abs(np.diff(np.log(Vs))) > QUEBRA_V)[0]
                    if len(bad) == 0:
                        it_res = (Vs[-1], sV, np.mean(np.diff(np.log(Vs))) * 252 + 0.5 * sV ** 2, Vs, S.index, it); out['sigma_V_iter'] = sV; break
                    brk = S.index[bad[-1] + 1]; out['n_quebras_V'] = out.get('n_quebras_V', 0) + 1
                    flags.append(f"quebra estrutural em V_t ({pd.Timestamp(brk).date()})"); S = S[S.index > brk]
                    if len(S) < 60: break
            out['janela_iter'] = len(S); out['inicio_janela'] = pd.Timestamp(S.index[0]).date().isoformat() if len(S) else None
            if it_res is not None and it_res[1] >= SV_MIN:
                if it_res[1] <= sig: return it_res[:3] + ('iterativo', it_res[3], it_res[4], False)
                flags.append('σ_V > σ_E: inconsistente'); out['guarda_sV_sE'] = True
            degen = it_res is not None and it_res[1] < SV_MIN
            if degen: flags.append('E ≪ DP: σ_V ingênua (Bharath-Shumway)' if El / D < 0.01 else 'σ_V≈0: verificar dados')
            try:
                V2, s2 = kmv_2eq(El, D, sig)
                if s2 >= SV_MIN and s2 <= sig * (1 + 1e-9): return V2, s2, np.nan, '2 eq.', None, None, True
            except Exception:
                if it_res is None: raise
            sV = El / (El + D) * sig + D / (El + D) * (0.05 + 0.25 * sig)  # Bharath-Shumway (2008)
            if degen and El / D >= 0.01: flags.append('solução degenerada → σ_V ingênua (Bharath-Shumway)')
            return inv_V(El, D, sV), sV, np.nan, 'ingênua', None, None, False
        try:
            V, sV, mu, out['metodo'], Vs_, idx_, fb = resolve(Es, sE)
            if fb: flags.append('fallback 2 eq.')
            DEBUG[e.cnpj] = dict(qs=qs_n, ds=ds_n, esc=esc, Es=Es, Vs=Vs_, idx=idx_)
            if Vs_ is not None: SERIES[e.cnpj] = pd.DataFrame(dict(cnpj=e.cnpj, date=idx_, E_t=Es.reindex(idx_).values, V_t=Vs_))
        except Exception:
            motivo = 'não convergiu'
    if motivo is None:
        DD = (np.log(V / D) + (r - 0.5 * sV ** 2) * T) / (sV * np.sqrt(T))
        # μ real-world via CAPM: β_V (V_t contra Ibovespa; sem série completa: β do equity × E/V); μ = CDI + β·prêmio; m = ln(1 + μ)
        if Vs_ is not None:
            ibr = IB.reindex(idx_).pct_change().values; bV = beta(pd.Series(Vs_).pct_change().values - r_d, ibr - r_d); fb_b = 'V_t'
        else:
            ibr = IB.reindex(M.index).pct_change().values; bE = beta(np.expm1(np.log(M).diff().values) - r_d, ibr - r_d)
            bV = float(np.clip(bE * E / V, BETA_MIN, BETA_MAX)) if np.isfinite(bE) else np.nan; fb_b = 'E×E/V'
        if not np.isfinite(bV): bV, fb_b = 0.0, 'indisponível'
        mu_c = CDI / 100 + bV * PREMIO; m_c = np.log(1 + mu_c)
        DDrw, PDrw = merton.dd_pd(V, D, sV, m_c, T)
        out.update(beta_V=bV, beta_fonte=fb_b, mu_CAPM=mu_c, m_CAPM=m_c)
        if Vs_ is None: SERIES[e.cnpj] = pd.DataFrame(dict(cnpj=[e.cnpj], date=[Es.index[-1]], E_t=[E], V_t=[V]))  # sem série completa: só o último ponto
        out.update(V=V, sigma_V=sV, alavancagem_DP_V=D / V, DD=DD, PD_RN=norm.cdf(-DD), DD_RW=DDrw, PD_RW=PDrw)
        if str(e.SIT_EMISSOR).startswith('EM RECUPERA') or 'FALIDA' in str(e.SIT_EMISSOR): flags.append('RJ/falência (CVM)')
        # tabela de tratamento (uma linha por tipo): erro de dado e cada evento societário
        base = dict(cnpj=e.cnpj, empresa=out['empresa'], ticker=tmain, sigma_E_bruta=sE_bruta, sigma_E=sE, janela_iter=out['janela_iter'])
        if n_rem: TR.append(dict(base, tipo='erro de dado', datas='; '.join(z for z in (dts(0), dts(1), dts(2)) if z), n_close_baixo=n_lp, n_pass1=n_p1, n_pass2=n_p2,
                                 datas_pass1=dts(1), datas_pass2=dts(2), datas_close_baixo=dts(0)))
        for x in evs:
            TR.append(dict(base, tipo=x['tipo'], datas=f"{x['data'].date()}" + (f" (×10^{int(x['k'])})" if x['tipo'] == 'escala' else ''),
                           delta_qtd=x['dq'], truncou_janela=x.get('truncar', False)))
    out['status'] = 'analisada' if motivo is None else 'excluída'; out['motivo_exclusao'] = motivo
    out['flags'] = '; '.join(flags); rows.append(out)

R = pd.DataFrame(rows)
for c in ('fator_qtd_yahoo', 'qtd_cvm_antes', 'razao_yahoo_cvm', 'pvpa_cvm', 'pvpa_yahoo', 'decisao_qtd', 'converteu_base_split', 'qtd_manual_ref', *FUND_COLS.values()):
    if c not in R: R[c] = np.nan  # colunas da conferência de quantidade existem mesmo sem divergência
R.to_csv(f"{W}/resultado.csv", index=False)
pd.concat(SERIES.values(), ignore_index=True).to_parquet(f"{W}/series.parquet", index=False)
if os.environ.get('KMV_DEBUG'): pd.to_pickle(DEBUG, f"{W}/debug.pkl")
pd.DataFrame(TR).to_csv(f"{W}/tratamento.csv", index=False)
print('r contínuo', round(r, 6), '| último pregão', pd.Timestamp(d_ult).date())
print(R.status.value_counts().to_dict(), R.motivo_exclusao.value_counts().to_dict())
