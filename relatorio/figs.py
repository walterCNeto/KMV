"""Figuras do relatório Merton/KMV B3 (cinza, serifada). Uso: python figs.py [--data AAAA-MM-DD]
Também importado por app.py (ficha_fig): as funções não dependem de variáveis globais."""
import os, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from scipy.stats import norm, lognorm
import comum
import formato  # src/formato.py (comum.py põe src/ no sys.path): rótulos pt-BR do estilo 'app'

K, G1, G2, G3 = '0.0', '0.35', '0.65', '0.85'

def bs_call(V, D, s, r):
    d1 = (np.log(V / D) + (r + .5 * s * s)) / s
    return V * norm.cdf(d1) - D * np.exp(-r) * norm.cdf(d1 - s)

def inv_V(E, D, s, r, n=90):
    lo, hi = np.asarray(E, float).copy(), np.asarray(E, float) + D + 1.0
    for _ in range(n):
        m = .5 * (lo + hi); c = bs_call(m, D, s, r); lo = np.where(c < E, m, lo); hi = np.where(c < E, hi, m)
    return .5 * (lo + hi)

def _tick(v, _=None):
    """Rótulo de eixo pt-BR sem zeros à direita: 2,5 / 10 / 1.250."""
    s = formato.num(v, 2)
    return s.rstrip('0').rstrip(',') if ',' in s else s

def _eixos_br(*eixos):
    from matplotlib.ticker import FuncFormatter
    for ax in eixos: ax.set_major_formatter(FuncFormatter(_tick))

def escala(x):
    return (1e9, 'R\\$ bi') if x >= 1e9 else (1e6, 'R\\$ mi')

def serie_V(e, S, P, data, r):
    """Série de V_t: a do método iterativo ou, sem série completa, reconstruída a partir do preço (3º valor = True)."""
    s = S[S.cnpj == e.cnpj].sort_values('date')
    if len(s) >= 20 and e.metodo == 'iterativo':
        return s.date.values, s.V_t.values, False
    # reconstrução: E_t ∝ preço do ticker σ_E (quantidade constante), V_t por BS com σ_V final
    p = P[(P.ticker == e.ticker) & (P.volume > 0)].sort_values('date')
    p = p[p.close > 0.01]
    for c in ('inicio_janela', 'data_evento'):
        v = getattr(e, c, None)
        if isinstance(v, str) and v[:4].isdigit():
            p = p[p.date >= pd.Timestamp(v[:10])]
    if len(p) < 5:
        return np.array([np.datetime64(data)]), np.array([e.V]), True
    Et = e.E * p.close.values / p.close.values[-1]
    return p.date.values, inv_V(Et, e.DP, e.sigma_V, r), True

def painel_dd(ax, t_obs, V_obs, V0, D, s, mu, pd_lbl, dd, t0, esc, horizonte=365, dens_w=0.42, legenda=True, estilo='relatorio'):
    """Trajetória observada, difusão até T=1 e densidade de V_T deitada no horizonte."""
    f, un = esc
    T1 = t0 + np.timedelta64(horizonte, 'D')
    tt = np.linspace(0, 1, 120); dts = t0 + (tt * horizonte).astype('timedelta64[D]')
    med = V0 * np.exp((mu - .5 * s * s) * tt)
    b = lambda k: V0 * np.exp((mu - .5 * s * s) * tt + k * s * np.sqrt(tt))
    ax.fill_between(dts, b(-2) / f, b(2) / f, color=G3, lw=0, label='Difusão: $\\pm2\\sigma_V$')
    ax.fill_between(dts, b(-1) / f, b(1) / f, color=G2, lw=0, alpha=.7, label='Difusão: $\\pm1\\sigma_V$')
    ax.plot(dts, med / f, color=K, lw=.9, ls=(0, (4, 2)), label='Mediana projetada de $V_T$')
    ax.plot(t_obs, V_obs / f, color=K, lw=.8, label='$V_t$ observado' if len(V_obs) > 1 else None)
    ax.plot([t0], [V0 / f], 'o', ms=3.5, color=K)
    # densidade lognormal no horizonte (deitada)
    mT, sT = np.log(V0) + (mu - .5 * s * s), s
    lo_, hi_ = np.exp(mT - 4 * sT), np.exp(mT + 4 * sT)
    ytop = max(np.nanmax(V_obs), b(2).max(), D * 1.15)
    yy = np.linspace(1e-9 * V0, min(hi_, ytop * 1.02), 600)
    pdf = lognorm.pdf(yy, sT, scale=np.exp(mT)); pdf = pdf / pdf.max()
    span = (T1 - t_obs[0]) if len(t_obs) > 1 else np.timedelta64(horizonte, 'D')
    w = (span / np.timedelta64(1, 'D')) * dens_w * 0.45
    x = T1 + (pdf * w).astype('timedelta64[D]')
    km = pdf > 2e-3
    ax.plot(x[km], yy[km] / f, color=K, lw=.8)
    m = yy <= D
    ax.fill_betweenx(yy[m] / f, np.full(m.sum(), T1), x[m], color=G1, lw=0, alpha=.85)
    ax.axvline(T1, color=K, lw=.6)
    ax.axhline(D / f, color=K, lw=.8, ls=(0, (1.5, 1.5)))
    ax.text(t_obs[0] if len(t_obs) > 1 else t0 - np.timedelta64(60, 'D'), D / f, ' Ponto de default (DP)', va='bottom', ha='left', fontsize=7.5)
    # seta DD: da mediana de V_T ao DP; rótulos à direita da densidade
    xa = T1 + np.timedelta64(int(w * 0.18) + 1, 'D')
    mT_lvl = np.exp(mT)
    if abs(mT_lvl - D) > 0.03 * ytop: ax.annotate('', xy=(xa, D / f), xytext=(xa, mT_lvl / f), arrowprops=dict(arrowstyle='<->', lw=.7, color=K, shrinkA=0, shrinkB=0))
    xl = T1 + np.timedelta64(int(w * 1.05) + 3, 'D')
    ax.text(xl, max(mT_lvl, D * 1.02) / f, f'DD = {formato.num(dd)}' if estilo == 'app' else f'DD = {dd:.3f}'.replace('.', ','), fontsize=7.5, va='bottom')
    ax.annotate(pd_lbl.replace('.', ','), (xl, D / f), xytext=(0, -4), textcoords='offset points', fontsize=7.5, va='top')
    ax.set_ylim(0, ytop * 1.05 / f); ax.set_ylabel(f'Valor dos ativos ({un})')
    if estilo == 'app': _eixos_br(ax.yaxis)
    ax.set_xlim((t_obs[0] if len(t_obs) > 1 else t0 - np.timedelta64(120, 'D')), T1 + np.timedelta64(int(w * 1.75) + 10, 'D'))
    ax.set_xticks([t_obs[0] if len(t_obs) > 1 else t0 - np.timedelta64(120, 'D'), t0, T1])
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m/%y'))
    ax.text(t0, ax.get_ylim()[1], 'hoje', ha='center', va='bottom', fontsize=7)
    ax.text(T1, ax.get_ylim()[1], 'horizonte $T$', ha='center', va='bottom', fontsize=7)
    ax.axvline(t0, color=G1, lw=.4, ls=':')
    if legenda == 'fig':
        h, l = ax.get_legend_handles_labels()
        ax.figure.legend(h, l, loc='upper center', ncol=4, fontsize=7, handlelength=2.2, bbox_to_anchor=(0.5, 1.0))
    elif legenda: ax.legend(loc='upper left', fontsize=6.8, ncol=2, handlelength=2.2)

def painel_payoff(ax, V0, D, s, mu, esc, estilo='relatorio'):
    f, un = esc
    mT, sT = np.log(V0) + (mu - .5 * s * s), s
    xmax = max(2.2 * D, np.exp(mT + 2.5 * sT), 1.3 * V0)
    x = np.linspace(0, xmax, 400)
    ax.plot(x / f, np.maximum(x - D, 0) / f, color=K, lw=1.0)
    ax.plot(x / f, np.minimum(x, D) / f, color=G1, lw=1.0, ls=(0, (5, 2)))
    ax.axvline(D / f, color=K, lw=.6, ls=(0, (1.5, 1.5)))
    ytop = max(xmax - D, D) * 1.12
    pdf = lognorm.pdf(x, sT, scale=np.exp(mT)); pdf = pdf / max(pdf.max(), 1e-300) * ytop * 0.28
    ax.plot(x / f, pdf / f, color=G1, lw=.6)
    mm = x <= D; ax.fill_between(x[mm] / f, 0, pdf[mm] / f, color=G1, alpha=.6, lw=0)
    xa_ = D + 0.62 * (xmax - D)
    ax.annotate('Acionista', (xa_ / f, (xa_ - D) / f), xytext=(-4, 2), textcoords='offset points', fontsize=7.5, ha='right', va='bottom')
    ax.annotate('Credor', (D / f, D / f), xytext=(6, 4), textcoords='offset points', fontsize=7.5, ha='left', va='bottom', color=G1)
    ax.plot([V0 / f], [0], marker='^', ms=5, color=K, clip_on=False)
    ax.annotate('$V_0$', (V0 / f, 0), xytext=(0, 6), textcoords='offset points', fontsize=7.5, ha='center')
    ax.text(D / f, ytop * 0.97 / f, ' DP', fontsize=7.5, va='top')
    ax.set_xlim(0, xmax / f); ax.set_ylim(0, ytop / f)
    ax.set_xlabel(f'$V_T$ ({un})'); ax.set_ylabel(f'Payoff no vencimento ({un})')
    if estilo == 'app': _eixos_br(ax.xaxis, ax.yaxis)

def ficha_fig(e, S, P, data, r, medida='RW', estilo='relatorio'):
    """Ficha de uma companhia: painel de difusão de V (esquerda) e payoff (direita). e: linha de resultado (atributos E, DP, V, sigma_V,
    DD, DD_RW, PD_RW, PD_RN, m_CAPM, ticker, cnpj, metodo...). medida 'RW' (drift m_CAPM) ou 'RN' (drift r).
    estilo 'relatorio' (padrão: PD$_{RN}$ = 0,424; 3 casas) ou 'app' (PD = 42,40%; DD = 0,19; eixos em R$ mi/bi pt-BR). Retorna (figura, reconstruída)."""
    t, Vs, rec = serie_V(e, S, P, data, r)
    t0 = np.datetime64(data); esc = escala(max(e.V, e.DP))
    mu, dd, pdv, nome = (e.m_CAPM, e.DD_RW, e.PD_RW, 'RW') if medida == 'RW' else (r, e.DD, e.PD_RN, 'RN')
    with plt.rc_context(comum.rc()):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.5) if estilo == 'app' else (7.0, 2.95), gridspec_kw={'width_ratios': [2.15, 1]})
        pd_lbl = formato.pd_igual('PD' if estilo == 'app' else f'PD$_{{{nome}}}$', pdv)
        painel_dd(a1, t, Vs, e.V, e.DP, e.sigma_V, mu, pd_lbl, dd, t0, esc, legenda='fig', estilo=estilo)
        painel_payoff(a2, e.V, e.DP, e.sigma_V, mu, esc, estilo=estilo)
        if rec and len(Vs) > 1: a1.text(0.99, 0.02, 'trajetória reconstruída', transform=a1.transAxes, ha='right', fontsize=6.5, style='italic')
        fig.tight_layout(pad=0.4, w_pad=2.0, rect=(0, 0, 1, 0.9))
    return fig, rec

def teoricas(out):
    with plt.rc_context(comum.rc()):
        fig, ax = plt.subplots(figsize=(3.4, 2.5)); D = 1.0; x = np.linspace(0, 2.6, 300)
        ax.plot(x, np.maximum(x - D, 0), color=K, lw=1.1, label='Acionista')
        ax.plot(x, np.minimum(x, D), color=G1, lw=1.1, ls=(0, (5, 2)), label='Credor')
        ax.axvline(D, color=K, lw=.6, ls=(0, (1.5, 1.5))); ax.text(D, 1.55, ' Valor de face da dívida $F$\n (strike)', fontsize=7.5)
        ax.set_xlabel('Valor dos ativos no vencimento, $V_T$'); ax.set_ylabel('Payoff'); ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlim(0, 2.6); ax.set_ylim(0, 1.75); ax.legend(loc='upper left', fontsize=7.5)
        fig.tight_layout(pad=.3); fig.savefig(f'{out}/fig/teo_payoff.pdf'); plt.close(fig)

        rng = np.random.default_rng(7); n = 250; s = .25; mu = .10
        lv = np.cumsum(rng.normal((mu - .5 * s * s) / 252, s / np.sqrt(252), n)); Vt = 100 * np.exp(lv - lv[-1])
        tt = np.datetime64('2025-12-01') + np.arange(n).astype('timedelta64[D]') * 7 // 5
        t0 = tt[-1]; Dg = 72.0; DDg = (np.log(100 / Dg) + (mu - .5 * s * s)) / s
        fig, ax = plt.subplots(figsize=(5.6, 3.0))
        painel_dd(ax, tt, Vt, 100.0, Dg, s, mu, formato.pd_igual('PD = $N(-DD)$', norm.cdf(-DDg)), DDg, t0, (1.0, 'unidades'))
        ax.set_ylabel('Valor dos ativos'); fig.tight_layout(pad=.3); fig.savefig(f'{out}/fig/teo_dd.pdf'); plt.close(fig)

def teo_cronologia(out, data, bal):
    """Linha do tempo de 12 meses até a data-base: 4 faixas, monocromática. data e bal em AAAA-MM-DD (macros BaseIso e BalancoIso)."""
    D = pd.Timestamp(data); B = pd.Timestamp(bal); I = D - pd.DateOffset(years=1)
    fech = [B - pd.DateOffset(months=m) + pd.offsets.MonthEnd(0) for m in (6, 3, 0)]
    pub = [c + pd.Timedelta(days=45) for c in fech]
    fim = pub[1:] + [D]
    num = lambda d: mdates.date2num(d)
    with plt.rc_context(comum.rc()):
        fig, ax = plt.subplots(figsize=(6.4, 3.0))
        faixas = ['Cotações (260 pregões)', 'CDI (diário)', 'Balanço / ponto de default', 'Quantidade de ações']
        ys = {n: 3 - i for i, n in enumerate(faixas)}
        for n, hatch in zip(faixas[:2], ('', '////')):
            y = ys[n]; ax.barh(y, num(D) - num(I), left=num(I), height=.34, color=G1 if not hatch else 'white', edgecolor=K, hatch=hatch, lw=.6)
        for n in faixas[2:]:
            y = ys[n]
            for c, p, e in zip(fech, pub, fim):
                ax.plot([num(c)], [y], marker='o', color=K, ms=4.5)
                ax.annotate('', xy=(num(p), y), xytext=(num(c), y), arrowprops=dict(arrowstyle='->', lw=.7, color=K))
                ax.plot([num(p), num(e)], [y - .22, y - .22], color=K, lw=2.2, solid_capstyle='butt')
            if n == faixas[2]:
                ax.text(num(fech[0]) + (num(pub[0]) - num(fech[0])) / 2, y + .45, 'publicação', fontsize=6.5, ha='center')
                ax.text(num(pub[0]) + (num(fim[0]) - num(pub[0])) / 2, y - .5, 'vigente', fontsize=6.5, ha='center')
        for c in fech: ax.text(num(c), ys[faixas[2]] + .2, c.strftime('%d/%m'), fontsize=6.5, ha='center', va='bottom')
        ax.axvline(num(D), color=K, lw=.8, ls=(0, (4, 2)))
        ax.text(num(D) - 3, 3.75, 'data-base ' + D.strftime('%d/%m/%Y'), fontsize=7, ha='right', va='center')
        ax.set_yticks([ys[n] for n in faixas]); ax.set_yticklabels(faixas, fontsize=7.5)
        ax.set_ylim(-.7, 4.1); ax.set_xlim(num(I) - 3, num(D) + 55)
        ax.xaxis_date(); ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%y'))
        ax.tick_params(axis='x', labelsize=7); ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
        ax.text(num(D) + 28, 3.5, '$T$ = 1 ano', fontsize=7, va='bottom', ha='center')
        ax.annotate('', xy=(num(D) + 52, 3.45), xytext=(num(D) + 3, 3.45), arrowprops=dict(arrowstyle='->', lw=.7, color=K))
        fig.tight_layout(pad=.3); fig.savefig(f'{out}/fig/teo_cronologia.pdf'); plt.close(fig)

def cred_curvas(out, hist, data):
    """Curvas de crédito de três emissores (um por rating): spread de crédito em Q por espécie (LGD × hazard neutro ao risco) somado ao prêmio de liquidez ℓ do DI, em pontos-base ao ano."""
    c = pd.read_parquet(f'{hist}/curvas_credito_{data}.parquet'); esp = [('quirografaria', 'Quirografária', '-'), ('garantia_real', 'Garantia real', '--'), ('flutuante', 'Flutuante', '-.'), ('subordinada', 'Subordinada', ':')]
    em = comum.emissores_curvas(hist, data); cinza = [K, G1, G1, G2]
    with plt.rc_context(comum.rc()):
        fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)
        for ax, (tk, cn, gr, _) in zip(axs, em):
            d = c[c.cnpj == cn].sort_values('T')
            for (k, nm, ls), cor in zip(esp, cinza):
                ax.plot(d['T'], 1e4 * (d['spread_' + k] + d.l_di), ls=ls, color=cor, lw=1.1, marker='o', ms=2.2, label=nm)
            ax.plot(d['T'], 1e4 * d.l_di, color=G2, lw=.8, ls=(0, (1, 1.5)), label='Só o prêmio de liquidez')
            ax.set_title(f'{tk} ({gr})', fontsize=8.5); ax.set_xlabel('Prazo (anos)'); ax.set_xticks([0, 2, 4, 6, 8, 10])
            _eixos_br(ax.xaxis, ax.yaxis)
        axs[0].set_ylabel('Spread sobre o DI (pontos-base ao ano)'); axs[0].legend(fontsize=6.8, loc='upper left')
        fig.tight_layout(pad=.3, w_pad=0.8); fig.savefig(f'{out}/fig/cred_curvas.pdf'); plt.close(fig)

def edf_graus(out, hist, data):
    """Barras do número de companhias por rating da escala mestra (cinza), com a EDF mediana de cada rating no rótulo."""
    import migracao as mg
    R = pd.read_csv(f'{hist}/resultado_{data}.csv', dtype={'cnpj': str}); R = R[R.status == 'analisada']
    esc_ = mg.carrega_escala(); g = mg.edf_para_grau(R.EDF.values, esc_); n = pd.Series(g).value_counts().reindex(list(esc_.grau)).fillna(0)
    with plt.rc_context(comum.rc()):
        fig, ax = plt.subplots(figsize=(5.4, 2.8))
        ax.bar(n.index, n.values, color=G2, edgecolor=K, lw=.6)
        for i, v in enumerate(n.values): ax.text(i, v + .6, str(int(v)), ha='center', fontsize=7.5)
        ax.set_xlabel('Rating da escala mestra (faixas crescentes de EDF)'); ax.set_ylabel('Companhias analisadas')
        fig.tight_layout(pad=.3); fig.savefig(f'{out}/fig/edf_graus.pdf'); plt.close(fig)

def curvas_grau(out, hist, data):
    """Curvas de spread por rating (mediana dos emissores do KMV, espécie quirografária) e por espécie no antepenúltimo rating da escala, em pontos-base ao ano; spread = prêmio de liquidez do DI + LGD × hazard neutro ao risco."""
    c = pd.read_parquet(f'{hist}/curvas_credito_{data}.parquet'); R = pd.read_csv(f'{hist}/resultado_{data}.csv', dtype={'cnpj': str})
    c = c[c.cnpj.isin(R[R.status == 'analisada'].cnpj) & (c.grau != 'D')]
    graus = sorted(c.grau.unique()); tons = np.linspace(0.8, 0.0, len(graus)); esp = [('quirografaria', 'Quirografária', '-'), ('garantia_real', 'Garantia real', '--'), ('flutuante', 'Flutuante', '-.'), ('subordinada', 'Subordinada', ':')]
    with plt.rc_context(comum.rc()):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
        for g, t in zip(graus, tons):
            d = c[c.grau == g].assign(s=lambda x: 1e4 * (x.spread_quirografaria + x.l_di)).groupby('T').s.median()
            a1.plot(d.index, d.values, color=str(t), lw=1.1, label=g)
        a1.set_title('Quirografária, por rating', fontsize=8.5); a1.legend(fontsize=6.5, ncol=3, loc='upper right')
        g_esp = comum.graus_escala()[-3]; g6 = c[c.grau == g_esp]
        for k, nm, ls in esp:
            d = g6.assign(s=lambda x: 1e4 * (x['spread_' + k] + x.l_di)).groupby('T').s.median(); a2.plot(d.index, d.values, ls=ls, color=K, lw=1.1, label=nm)
        d = g6.assign(s=lambda x: 1e4 * x.l_di).groupby('T').s.median(); a2.plot(d.index, d.values, color=G2, lw=.8, ls=(0, (1, 1.5)), label='Só o prêmio de liquidez')
        a2.set_title(f'Rating {g_esp}, por espécie', fontsize=8.5); a2.legend(fontsize=6.5, loc='upper right')
        for ax in (a1, a2): ax.set_xlabel('Prazo (anos)'); _eixos_br(ax.xaxis, ax.yaxis)
        a1.set_ylabel('Spread sobre o DI (pontos-base ao ano)')
        fig.tight_layout(pad=.3, w_pad=0.8); fig.savefig(f'{out}/fig/curvas_grau.pdf'); plt.close(fig)

def main():
    a = comum.args([('--tickers', dict(help='só estes tickers (separados por vírgula), para teste')), ('--fichas', dict(action='store_true', help='gera também as fichas por companhia (fig/emp); o relatório não as usa'))])
    os.makedirs(f'{a.out}/fig/emp', exist_ok=True)
    r = comum.carrega_params(a.hist, a.data)['r_continuo']
    R = pd.read_csv(f'{a.hist}/resultado_{a.data}.csv', dtype={'cnpj': str})
    S = pd.read_parquet(f'{a.hist}/series_{a.data}.parquet'); P = pd.read_parquet(f'{a.hist}/precos_{a.data}.parquet'); P['date'] = pd.to_datetime(P.date)
    A = R[R.status == 'analisada'].sort_values('PD_RN', ascending=False)
    teoricas(a.out)
    if os.path.exists(f'{a.hist}/curvas_credito_{a.data}.parquet'): cred_curvas(a.out, a.hist, a.data); curvas_grau(a.out, a.hist, a.data); edf_graus(a.out, a.hist, a.data)
    st = json.load(open(f'{a.out}/tex/stats.json', encoding='utf-8')); teo_cronologia(a.out, st['BaseIso'], st['BalancoIso'])
    if a.tickers: A = A[A.ticker.isin(a.tickers.split(','))]
    for e in (A.itertuples() if (a.fichas or a.tickers) else []):
        fig, _ = ficha_fig(e, S, P, a.data, r); fig.savefig(f'{a.out}/fig/emp/{e.ticker}.pdf'); plt.close(fig)
    print('fichas', len(A) if (a.fichas or a.tickers) else 0, '| data', a.data, '| fonte', comum.fonte())

if __name__ == '__main__':
    main()
