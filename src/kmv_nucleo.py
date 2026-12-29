"""Núcleo do KMV compartilhado pela rodada diária (kmv.py) e pelo painel trimestral (kmv_painel.py): limpeza de preços (Hampel), normalização da quantidade de ações,
eventos societários, σ_E, resolução do KMV (iterativo, 2 equações, guarda σ_V > σ_E, quebra estrutural) e β para o PD_RW. As funções são as da rodada diária, só com o que antes
vinha de variáveis globais passado como argumento. Os testes de tests/test_kmv_painel.py conferem que os dois caminhos dão o mesmo resultado."""
import os
import numpy as np, pandas as pd
import merton

BETA_MIN, BETA_MAX = 0.0, 3.0
T, N_PREG, SV_MIN = 1.0, 260, 0.050
QUEBRA_V = 0.7
H1_J, H1_K, H2_J, H2_K, H2_VOL = 11, 1.0, 21, 0.5, 0.05
LN3, LN1000, LN12, LN15, LR_EV = np.log(3), np.log(1000), np.log(1.2), np.log(1.5), 0.30
PVPA_MIN, PVPA_MAX = 0.05, 50.0  # faixa plausível do P/VPA

LAMBDA_EWMA = 0.97                # decaimento diário da σ EWMA (RiskMetrics, horizonte mensal)

def vol_robusta(x):
    """Volatilidade por período pelo desvio absoluto mediano (1,4826·MAD). MAD nulo (mais da metade dos retornos iguais): desvio-padrão."""
    x = np.asarray(x, float); m = 1.4826 * np.median(np.abs(x - np.median(x)))
    return float(m) if m > 0 else float(np.std(x, ddof=1))

def vol_ewma(x, lam=LAMBDA_EWMA):
    """Volatilidade por período com pesos exponenciais (média zero; pesos somam 1 na janela)."""
    x = np.asarray(x, float); w = lam ** np.arange(len(x) - 1, -1, -1.0); return float(np.sqrt(np.sum(w * x ** 2) / w.sum()))

ESTIMADORES = {'bruta': None, 'robusta': vol_robusta, 'ewma': vol_ewma}     # σ_E e σ_V; 'bruta' = desvio-padrão (rodada vigente)

def beta(ret_a, ret_m):
    """β por MQO dos excessos de retorno (já líquidos de r_d) contra o Ibovespa; truncado em [0; 3]. NaN com < 30 observações."""
    ok = np.isfinite(ret_a) & np.isfinite(ret_m)
    if ok.sum() < 30 or np.var(ret_m[ok]) <= 0: return np.nan
    return float(np.clip(np.cov(ret_a[ok], ret_m[ok])[0, 1] / np.var(ret_m[ok], ddof=1), BETA_MIN, BETA_MAX))

LIQUIDEZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'parametros_liquidez.csv')
FLAG_SIGMA, FLAG_PARADO = 'sigmaE_pouco_confiavel', 'preço parado'
FLAG_DEFASADO, FLAG_CONGELADA, SEM_COTACAO = 'preco_defasado', 'edf_congelada', 'sem cotação'

def le_liquidez(arq=LIQUIDEZ):
    """Parâmetros de liquidez: pregoes_sem_negocio, pregoes_sem_cotacao, validade_edf_meses, janela_liquidez, cobertura_min."""
    return pd.read_csv(arq).set_index('parametro').valor.astype(float).to_dict()

def pregoes_parados(datas, pregoes):
    """Pregões do mercado depois do último negócio em `datas` (todos, se não há nenhum). pregoes: datas com negócio no mercado, em ordem, até a data-base."""
    m = np.flatnonzero(np.isin(np.asarray(pregoes, 'datetime64[ns]'), np.asarray(datas, 'datetime64[ns]')))
    return int(len(pregoes) - 1 - m[-1]) if len(m) else len(pregoes)

def estado_liquidez(parados, par):
    """'normal' (até pregoes_sem_negocio sem negócio), 'preco_defasado' (até pregoes_sem_cotacao) ou 'sem cotação'."""
    return 'normal' if parados <= par['pregoes_sem_negocio'] else FLAG_DEFASADO if parados <= par['pregoes_sem_cotacao'] else SEM_COTACAO

def sigma_pouco_confiavel(datas, pregoes, par):
    """True se o ticker negociou em menos de `cobertura_min` dos últimos `janela_liquidez` pregões."""
    j = np.asarray(pregoes, 'datetime64[ns]')[-int(par['janela_liquidez']):]
    return bool(np.isin(j, np.asarray(datas, 'datetime64[ns]')).mean() < par['cobertura_min'])

def descartes(g):
    """(close<=0,01, descartados na passada 1, descartados na passada 2) -- conjuntos de datas. Erro de dado: só pregões com volume > 0; descarta close <= 0,01 e aplica Hampel em duas
    passadas sobre ln(close): (1) mediana móvel centrada de 11 pregões, limite 1,0; (2) só pregões de baixo volume financeiro (< 5% da mediana do ticker), mediana centrada de 21
    pregões, limite 0,5. Repete as duas até não haver novos descartes."""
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

def limpa_precos(P):
    """P (ticker, date, close, volume): (pregões negociados e válidos com vfin = close·volume, REM = ticker -> descartes)."""
    REM = {tk_: descartes(g) for tk_, g in P.groupby('ticker')}
    _rm = pd.MultiIndex.from_tuples([(k, d) for k, v in REM.items() for d in (v[0] | v[1] | v[2])], names=['ticker', 'date'])
    P = P[(P.volume > 0) & (P.close > 0.01)]
    P = P[~pd.MultiIndex.from_frame(P[['ticker', 'date']]).isin(_rm)].copy()
    P['vfin'] = P.close * P.volume
    return P, REM

def normaliza_qtd(qs, ds, sh, PL, preco, encadeia=False):
    """Retorna (qs, ds, k_latest, fonte, eventos_escala): quantidades normalizadas dos ITR/DFP (k ∈ {0,3,6}); `sh` = ações do Yahoo (NaN se não houver).
    Mais recente: k que aproxima q·10^k das ações do Yahoo (resíduo < ln 3); senão P/B em [0,05; 50]; senão k = 0 sem validação.
    Anteriores: k que aproxima da mais recente normalizada; resíduo > ln 1000 descarta o trimestre.
    encadeia=True (painel histórico): cada quantidade se compara à vizinha posterior já normalizada, e não à mais recente; com a quantidade variando mais de ~30× no histórico (diluição de reestruturação,
    fusão com grupamento) a referência fixa escolhe a escala errada nos trimestres antigos. A rodada diária usa a referência fixa (encadeia=False)."""
    ql = qs[-1]; k0, fonte = 0, 'sem validação'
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
        if encadeia: ref = out_q[0]
    return out_q, out_d, k0, fonte, esc

def detecta_eventos(qs, ds, lr, cal):
    """Evento se |ln(q_novo/q_antigo)| > ln 1,2 entre datas consecutivas (já normalizadas). lr: log-retornos (close) do ticker de σ_E; cal: pregões da janela."""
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

def eventos_sigma(qs, ds, lr, s, cal, esc, estimador='bruta'):
    """Eventos societários, quantidade em degrau f(t) = q(t)/q_atual, valor de mercado M da classe σ_E e σ_E. s: preços (close) do ticker de σ_E; lr: seus log-retornos."""
    evs = esc + (detecta_eventos(qs, ds, lr, cal) if len(s) > 2 else [])
    ev_real = [x for x in evs if x.get('degrau')]
    # cada evento (grupamento, emissão) muda q a partir do pregão do evento
    f = pd.Series(1.0, index=pd.DatetimeIndex(cal))
    for x in ev_real: f[f.index < x['data']] /= x['fator']
    M = (s * f.reindex(s.index)).dropna()  # valor de mercado da classe σ_E (a menos de constante)
    lrM = np.log(M).diff().dropna()
    for x in ev_real:
        if x['tipo'] == 'emissão/conversão': lrM = lrM.drop(index=x['data'], errors='ignore')  # retorno do dia do evento fora
    vol = ESTIMADORES[estimador]
    sE = (np.std(lrM.values, ddof=1) if vol is None else vol(lrM.values)) * np.sqrt(252) if len(lrM) > 1 else np.nan
    sE_rb = 1.4826 * np.median(np.abs(lrM - np.median(lrM))) * np.sqrt(252) if len(lrM) else np.nan  # só diagnóstico
    return evs, ev_real, f, M, sE, sE_rb

def resolve(Ser, sig, D, r, data_trunc, out, flags, estimador='bruta'):
    """KMV iterativo (série truncada após emissão grande e após quebras estruturais |Δln V| > 0,7, se >= 60 pregões);
    estimador: o mesmo da σ_E, aplicado a Δln V. 2 equações como fallback (também se σ_V > σ_E); σ_V ingênua de Bharath-Shumway se degenerada (σ_V < 0,050).
    Retorna (V, σ_V, μ implícito, método, Vs, índice, fallback); `out` e `flags` recebem os diagnósticos."""
    S = Ser if data_trunc is None else Ser[Ser.index > data_trunc]
    El = Ser.iloc[-1]; it_res = None
    if data_trunc is None or len(S) >= 60:
        while True:
            try: Vs, sV, it = merton.kmv_iter(S.values, D, sig, r, T, 252, vol=ESTIMADORES[estimador])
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
        V2, s2 = merton.kmv_2eq(El, D, sig, r, T)
        if s2 >= SV_MIN and s2 <= sig * (1 + 1e-9): return V2, s2, np.nan, '2 eq.', None, None, True
    except Exception:
        if it_res is None: raise
    sV = El / (El + D) * sig + D / (El + D) * (0.05 + 0.25 * sig)  # Bharath-Shumway (2008)
    if degen and El / D >= 0.01: flags.append('solução degenerada → σ_V ingênua (Bharath-Shumway)')
    return merton.inv_V(El, D, sV, r, T), sV, np.nan, 'ingênua', None, None, False

def beta_V(Vs, idx, M, E, V, IB, r_d):
    """β do ativo para o μ do CAPM (PD no mundo real): V_t contra o Ibovespa; sem série completa de V, β do equity × E/V. Retorna (β, fonte)."""
    if Vs is not None:
        ibr = IB.reindex(idx).pct_change().values; bV = beta(pd.Series(Vs).pct_change().values - r_d, ibr - r_d); fb_b = 'V_t'
    else:
        ibr = IB.reindex(M.index).pct_change().values; bE = beta(np.expm1(np.log(M).diff().values) - r_d, ibr - r_d)
        bV = float(np.clip(bE * E / V, BETA_MIN, BETA_MAX)) if np.isfinite(bE) else np.nan; fb_b = 'E×E/V'
    if not np.isfinite(bV): bV, fb_b = 0.0, 'indisponível'
    return bV, fb_b

def escolhe_precos(t, liq, wide, qon, qpn, tmain, flags):
    """Preço por classe: ON e PN mais líquidas (units não entram em E, salvo para derivar o preço da classe que não negocia). t: tickers da companhia (ticker, classe, qtd_on_unit, qtd_pn_unit);
    liq: vf (volume financeiro) por ticker; wide: preços por data e ticker (recebe colunas derivadas da unit). Retorna (ON, PN, tickers usados, motivo de exclusão ou None)."""
    cls = t.set_index('ticker').classe
    def best(c):
        cand = [x for x in liq.index if cls.get(x) == c and liq.vf[x] > 0]
        return max(cand, key=lambda x: liq.vf[x]) if cand else None
    on, pn = best('ON'), best('PN')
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
    motivo = None
    if on is None and pn is None: motivo = 'sem cotação ON/PN'
    elif sum(1 for x in cls.index if cls[x] == 'PN' and x in liq.index) > 1: flags.append('várias classes PN: preço da mais líquida')
    return on, pn, usados, motivo
