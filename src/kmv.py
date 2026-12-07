"""Merton/KMV 1 ano. Uso: python kmv.py <work_dir> <precos.csv> <r_anual_cdi_%>
precos.csv (longo): ticker,date,close,adjclose,volume  (ticker sem .SA)"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq, fsolve
W, PRE, CDI = sys.argv[1], sys.argv[2], float(sys.argv[3])
T, N_PREG, MU_SPREAD = 1.0, 260, 0.15
r = np.log(1 + CDI / 100)

FIN_SET = {'Bancos', 'Seguradoras e Corretoras', 'Intermediação Financeira', 'Bolsas de Valores/Mercadorias e Futuros',
           'Arrendamento Mercantil', 'Securitização de Recebíveis', 'Crédito Imobiliário', 'Factoring',
           'Emp. Adm. Part. - Bancos', 'Emp. Adm. Part. - Intermediação Financeira', 'Emp. Adm. Part. - Seguradoras e Corretoras',
           'Emp. Adm. Part. - Crédito Imobiliário', 'Emp. Adm. Part. - Arrendamento Mercantil', 'Emp. Adm. Part. - Securitização de Recebíveis'}
FIN_TICKERS = {'ITSA'}  # Itaúsa: holding financeira fora dos setores financeiros da CVM

def bs_call(V, D, s):
    d1 = (np.log(V / D) + (r + 0.5 * s * s) * T) / (s * np.sqrt(T)); d2 = d1 - s * np.sqrt(T)
    return V * norm.cdf(d1) - D * np.exp(-r * T) * norm.cdf(d2), d1

def inv_V(E, D, s):
    f = lambda V: bs_call(V, D, s)[0] - E
    return brentq(f, max(E, 1e-6), E + D * 2 + 1, xtol=1e-6)

def inv_V_vec(E, D, s, n=80):
    """Bisseção vetorizada: call(V) é monótona em V; V ∈ [E, E + D]."""
    lo, hi = E.copy(), E + D + 1.0
    for _ in range(n):
        mid = 0.5 * (lo + hi); c = bs_call(mid, D, s)[0]
        lo = np.where(c < E, mid, lo); hi = np.where(c < E, hi, mid)
    return 0.5 * (lo + hi)

def kmv_iter(Es, D, sE, maxit=200, tol=1e-6):
    sV = sE * Es[-1] / (Es[-1] + D)
    for it in range(maxit):
        V = inv_V_vec(Es, D, sV)
        sn = np.std(np.diff(np.log(V)), ddof=1) * np.sqrt(252)
        if not np.isfinite(sn) or sn <= 0: raise ValueError('sigmaV inválido')
        if abs(sn - sV) < tol: return V, sn, it + 1
        sV = sn
    raise ValueError('não convergiu')

def kmv_2eq(E, D, sE):
    def F(x):
        V, s = np.exp(x[0]), np.exp(x[1]); c, d1 = bs_call(V, D, s)
        return [c / E - 1, norm.cdf(d1) * s * V / (sE * E) - 1]
    x, info, ok, msg = fsolve(F, [np.log(E + D), np.log(sE * E / (E + D))], full_output=True)
    if ok != 1: raise ValueError(msg)
    return np.exp(x[0]), np.exp(x[1])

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
P['vfin'] = P.close * P.volume

rows = []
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
    px = P[P.ticker.isin(t.ticker) & (P.close > 0.01)]  # descarta preços <= 0,01
    liq = px.groupby('ticker').agg(vf=('vfin', 'sum'), dias=('volume', lambda s: (s > 0).sum()))
    if motivo is None and (liq.empty or liq.vf.max() <= 0): motivo = 'sem cotação'
    for raiz in sorted({x[:4] for x in str(e.tickers).split(',')} & set(ovr_flag)): flags += ovr_flag[raiz]
    if motivo is None and t.remapeado_de.notna().any() and set(t.ticker[t.remapeado_de.notna()]) & set(liq.index): flags.append('ticker remapeado')
    if motivo is None:
        tmain = liq.vf.idxmax(); out['ticker'] = tmain
        out['classe_sigma'] = t.set_index('ticker').classe[tmain]
        cov = liq.dias[tmain] / N_PREG; out['pct_pregoes'] = cov
        if cov < 0.8: flags.append('ilíquido')
        s = px[(px.ticker == tmain) & (px.volume > 0)].set_index('date').adjclose.dropna()
        lr = np.diff(np.log(s.values)); ld = s.index[1:]
        sE_cl = np.std(lr, ddof=1) * np.sqrt(252)
        sE_rb = 1.4826 * np.median(np.abs(lr - np.median(lr))) * np.sqrt(252)
        salto = len(lr) > 2 and (np.abs(lr).max() > 1.0 or (sE_rb > 0 and sE_cl / sE_rb > 3))
        sE = sE_cl; data_salto = None
        out.update(sigma_E_classica=sE_cl, sigma_E_robusta=sE_rb, salto_preco=bool(salto))
        if salto:
            # dia do último salto: último |lr| > 1; se só a razão σ clássica/robusta disparou, o dia do maior |lr|
            js = np.where(np.abs(lr) > 1.0)[0]; j = js[-1] if len(js) else int(np.abs(lr).argmax())
            data_salto = pd.Timestamp(ld[j]); sE = sE_rb
            out.update(data_ultimo_salto=data_salto.date().isoformat(), maior_log_retorno=lr[np.abs(lr).argmax()])
            flags.append('salto de preço / evento societário')
        # preço por classe: classe mais líquida dentro de ON e de PN (units não entram em E)
        cls = t.set_index('ticker').classe
        wide = px.pivot(index='date', columns='ticker', values='close').reindex(cal).ffill()
        def best(c):
            cand = [x for x in liq.index if cls.get(x) == c and liq.vf[x] > 0]
            return max(cand, key=lambda x: liq.vf[x]) if cand else None
        on, pn = best('ON'), best('PN')
        qon, qpn = float(e.qt_on or 0), float(e.qt_pn or 0)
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
    if motivo is None:
        usados |= {x for x in (on, pn) if x in liq.index}
        out['tickers_preco'] = ','.join(sorted(usados))
        Es = (qon * (wide[on] if on else 0) + qpn * (wide[pn] if pn else 0)).dropna()
        Es = Es[Es > 0]
        out['data_preco'] = pd.Timestamp(px.date.max()).date().isoformat()
        E = Es.iloc[-1]; D = float(e.PC or 0) + 0.5 * float(e.PNC or 0)
        out.update(E=E, sigma_E=sE, PC=float(e.PC or 0), PNC=float(e.PNC or 0), DP=D, qt_on=qon, qt_pn=qpn)
        if out['data_preco'] < pd.Timestamp(d_ult).date().isoformat(): flags.append('preço defasado')
        if D <= 0: motivo = 'DP nulo'
        elif not np.isfinite(sE) or sE <= 0: motivo = 'σ_E inválida'
    if motivo is None:
        def resolve(Ser, sig, pos_salto):
            """KMV iterativo (fallback 2 eq.). Com salto: só pregões após o último salto, se >= 60; senão 2 eq."""
            fb = False
            if pos_salto is not None: Ser = Ser[Ser.index >= pos_salto]
            if pos_salto is None or len(Ser) >= 60:
                try:
                    Vs, sV, it = kmv_iter(Ser.values, D, sig)
                    return Vs[-1], sV, np.mean(np.diff(np.log(Vs))) * 252 + 0.5 * sV ** 2, f'KMV iterativo ({it} it.)', False
                except Exception: pass
            V, sV = kmv_2eq(Es.iloc[-1], D, sig)
            return V, sV, np.nan, 'sistema 2 equações', True
        try:
            V, sV, mu, out['metodo'], fb = resolve(Es, sE, data_salto)
            if fb: flags.append('fallback 2 eq.')
        except Exception:
            motivo = 'não convergiu'
        if salto and motivo is None:  # PD sem tratamento (σ_E clássica, série inteira), só para comparação
            try:
                V0, sV0, _, _, _ = resolve(Es, sE_cl, None)
                out['PD_RN_sem_tratamento'] = norm.cdf(-(np.log(V0 / D) + (r - 0.5 * sV0 ** 2) * T) / (sV0 * np.sqrt(T)))
            except Exception: pass
    if motivo is None:
        DD = (np.log(V / D) + (r - 0.5 * sV ** 2) * T) / (sV * np.sqrt(T))
        out['mu_no_piso'] = bool(np.isfinite(mu) and mu < r); out['mu_no_teto'] = bool(np.isfinite(mu) and mu > r + MU_SPREAD)
        mu_t = r if not np.isfinite(mu) else min(max(mu, r), r + MU_SPREAD)
        DDrw = (np.log(V / D) + (mu_t - 0.5 * sV ** 2) * T) / (sV * np.sqrt(T))
        out.update(V=V, sigma_V=sV, alavancagem_DP_V=D / V, mu_V=mu, mu_truncado=mu_t, DD=DD, PD_RN=norm.cdf(-DD), DD_RW=DDrw, PD_RW=norm.cdf(-DDrw))
        if str(e.SIT_EMISSOR).startswith('EM RECUPERA') or 'FALIDA' in str(e.SIT_EMISSOR): flags.append('RJ/falência (CVM)')
    out['status'] = 'analisada' if motivo is None else 'excluída'; out['motivo_exclusao'] = motivo
    out['flags'] = '; '.join(flags); rows.append(out)

R = pd.DataFrame(rows)
for c in ('mu_no_piso', 'mu_no_teto'): R[c] = R[c].fillna(False).astype(bool)
R.to_csv(f"{W}/resultado.csv", index=False)
print('r contínuo', round(r, 6), '| último pregão', pd.Timestamp(d_ult).date())
print(R.status.value_counts().to_dict(), R.motivo_exclusao.value_counts().to_dict())
