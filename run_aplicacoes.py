"""Curvas de crédito por emissor (P, Q e spread), sob demanda: não faz parte do run_all diário (que só acumula o histórico da ANBIMA). Uso: python run_aplicacoes.py [data-base AAAA-MM-DD]
(padrão: último resultado_). Lê saida/historico/ (resultado_, params_, kmv_painel, eventos_credito), src/escala_mestra.csv e src/aplicacoes/grupos.csv; baixa curva e debêntures para raw/.
Grava em saida/historico/: curvas_credito_<data>.parquet (parcela de crédito e ℓ contínuos, em decimal), debentures_spread_<data>.csv (spreads efetivos anuais, em bps),
curvas_comparacao_<data>.csv, diagnostico_intra_emissor_<data>.csv, estabilidade_spread.csv, estabilidade_fora_amostra.csv, curvas_credito_<data>_validacao.txt; e
src/aplicacoes/calibragem_spread.json."""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import norm

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, 'src'))
from aplicacoes import calibra_spread as cal, curvas as cv, debentures as db, diagnostico as dg, estabilidade as est, historico, juros

HIST = os.path.join(BASE, 'saida', 'historico')
INDEXADORES = ('DI', 'IPCA', 'PRE')
FORMAS = (('p', 'Q = P'), ('kappa', 'κ'), ('alpha', 'β = 1, α livre'), ('q', 'Q implícita (α, β)'))
LGD_SENSIBILIDADE = (0.45, 0.60, 0.70)

def monta_saida(x, data, curva, lgd):
    """Colunas do CSV das debêntures, hazard implícito (bootstrap do cap. 10) e flags."""
    x = x.copy(); x['hazard_mercado_cds'] = np.nan; x['faixa'] = np.where(x.duration_anos > 0, cal.faixa(x.duration_anos.fillna(1)), None)
    for i, l in x[cal.amostra(x) & (x.spread_mercado > 0) & (x.duration_anos >= 1 / 12)].iterrows():
        T = round(l.duration_anos * 12) / 12; rT = float(np.log1p(curva.pre(T)))
        try: x.loc[i, 'hazard_mercado_cds'] = float(cv.lt.hazard_de_cds([T], [l.spread_mercado], rT, 1 - lgd[l.especie], por_ano=12).hazards[0])
        except ValueError: pass      # spread alto demais para o intervalo de busca do bootstrap
    x['na_estimacao'] = cal.na_estimacao(x)
    x['flags'] = ['; '.join(f for f, v in (('incentivada', l.incentivada), ('emissor em default', l.em_default), ('sem emissor no KMV', pd.isna(l.cnpj_kmv)), ('sem spread', pd.isna(l.spread_mercado)),
                                           ('spread não positivo', l.spread_mercado <= 0), ('curva no 1º vértice', l.duration_anos < juros.T_MIN), (curva.flag, bool(curva.flag)),
                                           ('suporte de grupo', l.suporte in ('forte', 'moderado')), ('Q(1) < P(1)', l.q1_menor_p1),
                                           ('spread de emissão (SND)', l.indexador == 'emissão')) if v) for l in x.itertuples()]
    x.insert(0, 'data', data)
    return x[['data', 'papel', 'emissor', 'cnpj_emissor', 'cnpj_kmv', 'ticker', 'empresa', 'setor', 'grau', 'em_default', 'suporte', 'ticker_ctl', 'especie', 'incentivada', 'amortizacao',
              'resgate_antecipado', 'indexador', 'indice', 'taxa_indicativa', 'duration_anos', 'faixa', 'vencimento', 'spread_mercado_bps', 'l_bps', 'credito_bps', 'spread_modelo_bps', 'residuo_bps',
              'credito_p_bps', 'spread_modelo_p_bps', 'gap_pq_bps', 'q1_menor_p1', 'hazard_q_implicito', 'hazard_mercado_cds', 'na_estimacao', 'flags']]

def roda_forma(d, E, r, lgd, z, forma):
    C = cal.estima(d, E, r, lgd, z, forma=forma); x = cal.aplica(d, E, r, lgd, z, C); x['na_estimacao'] = cal.na_estimacao(x)
    return C, x

def l_resumo(tab): return {f'ℓ {t["indexador"]} {t["faixa"]}': 1e4 * t['l'] for t in tab}

def main(data=None):
    data = data or sorted(glob.glob(os.path.join(HIST, 'resultado_????-??-??.csv')))[-1][-14:-4]
    R = pd.read_csv(os.path.join(HIST, f'resultado_{data}.csv'), dtype={'cnpj': str})
    P = json.load(open(os.path.join(HIST, f'params_{data}.json'), encoding='utf-8'))
    r, lgd = P['r_continuo'], cv.carrega_lgd()
    E0 = cv.emissores(R, data, os.path.join(HIST, 'eventos_credito.csv'))
    G = cv.carrega_grupos(); Es = {'sem suporte': cv.efetivos(E0), 'com suporte': cv.efetivos(E0, G)}; E = Es['com suporte']
    historico.atualiza(BASE)
    curva = juros.carrega_curva(BASE, data, P['cdi_pct'])
    taxas, snd, fonte_deb = db.baixa_dados(BASE, data)
    Gs, rot = cv.gerador_do_painel(BASE); z = cv.z_efetiva(Gs, rot)
    ds = {k: db.monta(taxas, snd, curva, e) for k, e in Es.items()}; d = ds['com suporte']
    res = {(k, f): roda_forma(ds[k], Es[k], r, lgd, z, f) for k in Es for f, _ in FORMAS}
    C, xa = res['com suporte', 'q']
    x = monta_saida(xa, data, curva, lgd); x.to_csv(os.path.join(HIST, f'debentures_spread_{data}.csv'), index=False)

    # ------------------------------------------------ curvas por emissor
    Ck = res['com suporte', 'kappa'][0]
    S = cv.estrutura(E, Gs, rot, r, lgd, C['alpha'], C['beta'], Ck['kappa']); S.insert(0, 'data', data)
    fx = cal.faixa(S['T'])
    for g in INDEXADORES: S[f'l_{g.lower()}'] = cal.l_dos_papeis(C['l'], [g] * len(S), fx)
    S.to_parquet(os.path.join(HIST, f'curvas_credito_{data}.parquet'), index=False)
    comp = cv.comparacao(S, rot); comp.to_csv(os.path.join(HIST, f'curvas_comparacao_{data}.csv'), index=False)

    # ------------------------------------------------ relatório
    L = []; p = L.append; pd.set_option('display.width', 250); tab = lambda T: p(pd.DataFrame(T).round(3).to_string(index=False))
    p(f'Curvas de crédito, data-base {data}'); p(f'Curva: {curva.fonte} {curva.flag}'); p(f'Debêntures: {fonte_deb}')
    p(f'Emissores: {len(E)} ({int(E.em_default.sum())} em default). Debêntures: {len(x)}; na estimação {C["n_papeis"]} ({C["n_emissores"]} emissores)')

    p('\n== 1. Suporte de grupo ==')
    ap = G[G.suporte != 'nenhum']; p(ap[['emissor', 'controlador', 'suporte']].to_string(index=False)); p(f'Candidatos para revisão em src/aplicacoes/grupos.csv (suporte = nenhum): {int((G.suporte == "nenhum").sum())}')
    forte = cv.efetivos(E0, G.assign(suporte=G.suporte.replace('moderado', 'forte'))); df_ = db.monta(taxas, snd, curva, forte)
    variantes = [('sem suporte', res['sem suporte', 'q']), ('com suporte', res['com suporte', 'q']), ('Simpar forte', roda_forma(df_, forte, r, lgd, z, 'q'))]
    alvo = E0[E0.cnpj.str.replace(r'\D', '', regex=True).str[:8].isin(ap.cnpj_emissor.str[:8])]
    linhas = []
    for e in alvo.itertuples():
        for nome, (C_, y) in variantes:
            u = y[cal.elegivel(y) & (y.cnpj_kmv == e.cnpj)]
            if not len(u): continue
            ee = (forte if nome == 'Simpar forte' else Es[nome]).set_index('cnpj').loc[e.cnpj]
            linhas.append(dict(ticker=e.ticker, variante=nome, papeis=len(u), pd1_efetiva_pct=100 * ee.EDF_ef, mercado_bps=u.spread_mercado_bps.mean(), modelo_p_bps=u.spread_modelo_p_bps.mean(),
                               modelo_q_bps=u.spread_modelo_bps.mean(), residuo_medio_bps=u.residuo_bps.mean(), residuo_abs_medio_bps=u.residuo_bps.abs().mean()))
    p('Efeito nos resíduos (média dos papéis elegíveis, Q implícita reestimada em cada variante):'); tab(linhas)

    p('\n== 2. α, β, ℓ e métricas (não incentivadas) ==')
    linhas = []
    for f, nome in FORMAS:
        for k in Es:
            C_, y = res[k, f]
            linhas.append(dict(forma=nome, grupo=k, alpha=C_['alpha'], beta=C_['beta'], kappa=C_['kappa'], limite=C_['no_limite'], **cal.metricas(y[y.na_estimacao])))
    tab(linhas)
    p('Incentivadas (mesmo Q, ℓ próprio):')
    inc = lambda y: y[y.incentivada.astype(bool) & ~y.em_default.astype(bool) & cal.amostra(y)]
    tab([dict(forma=nome, grupo=k, **cal.metricas(inc(res[k, f][1]))) for f, nome in FORMAS for k in Es])
    for titulo, t_ in (('ℓ (bps, contínuo), Q implícita com suporte, não incentivadas', C['l']), ('ℓ das incentivadas', C['l_incentivada'])):
        p(titulo + ':'); tab(pd.DataFrame(t_).assign(l=lambda t: 1e4 * t.l))
    p('ℓ (bps) por forma, com suporte, todas as faixas do indexador:')
    tab([dict(forma=nome, **{k: v for k, v in l_resumo(res['com suporte', f][0]['l']).items() if k.endswith('todas')}) for f, nome in FORMAS])

    p('\n== 3. Sensibilidade da LGD quirografária (com suporte) ==')
    linhas = []
    for v in LGD_SENSIBILIDADE:
        lg = dict(lgd, quirografaria=v); Ci, y = roda_forma(d, E, r, lg, z, 'q'); Ki, yk = roda_forma(d, E, r, lg, z, 'kappa'); u = y[y.na_estimacao]; m = cal.metricas(u)
        linhas.append(dict(lgd=v, alpha=Ci['alpha'], beta=Ci['beta'], **{k: w for k, w in l_resumo(Ci['l']).items() if k.endswith('todas')}, credito_medio_bps=u.credito_bps.mean(),
                           rmse_log=m['rmse_log'], rmse_bps=m['rmse_bps'], spearman=m['spearman'], kappa=Ki['kappa'], rmse_log_kappa=cal.metricas(yk[yk.na_estimacao])['rmse_log']))
    tab(linhas)

    p('\n== 4. Emissores com Q(1) < P(1) ==')
    if C['beta'] != 1:
        corte = 100 * norm.cdf(C['alpha'] / (1 - C['beta']))
        p(f'Com α = {C["alpha"]:.3f} e β = {C["beta"]:.3f}, Q < P quando a PD efetiva de 1 ano está {"acima" if C["beta"] < 1 else "abaixo"} de {corte:.3f}%')
    um = S[S['T'] == 1][['cnpj', 'ticker', 'empresa', 'grau', 'cpd_p_efetiva', 'cpd_q', 'q_menor_p']]
    n_pap = xa[cal.amostra(xa)].groupby('cnpj_kmv').size()
    q_ = um[um.q_menor_p].assign(papeis=um.cnpj.map(n_pap).fillna(0).astype(int), pd1_p_pct=100 * um.cpd_p_efetiva, pd1_q_pct=100 * um.cpd_q)
    p(f'{len(q_)} das {len(um)} companhias; {int((q_.papeis > 0).sum())} com debênture (lista abaixo)')
    tab(q_[q_.papeis > 0].sort_values('pd1_p_pct', ascending=False)[['ticker', 'grau', 'papeis', 'pd1_p_pct', 'pd1_q_pct']])
    p('gap P–Q (bps; spread do modelo com Q − com P) por grau, na estimação:')
    u = x[x.na_estimacao]
    p(u.groupby('grau').gap_pq_bps.agg(['size', 'median', 'mean']).reindex([g for g in rot if g in set(u.grau)]).round(3).to_string())

    p('\n== 5. Resíduos (Q implícita com suporte) ==')
    ver = ['papel', 'ticker', 'grau', 'suporte', 'indexador', 'duration_anos', 'spread_mercado_bps', 'l_bps', 'credito_bps', 'residuo_bps']
    p('10 mais baratos:'); tab(u.nlargest(10, 'residuo_bps')[ver]); p('10 mais ricos:'); tab(u.nsmallest(10, 'residuo_bps')[ver])
    reg = dg.regressao(xa); reg.to_csv(os.path.join(HIST, f'diagnostico_intra_emissor_{data}.csv'), index=False)
    p('Regressão intra-emissor do resíduo (bps):'); tab(reg)

    p('\n== 6. Estabilidade ==')
    serie, fora = est.roda(BASE, E, snd, r, lgd, z, log=p)
    serie.to_csv(os.path.join(HIST, 'estabilidade_spread.csv'), index=False); fora.to_csv(os.path.join(HIST, 'estabilidade_fora_amostra.csv'), index=False)
    p(serie.round(3).T.to_string(header=False))
    if len(fora): p('Fora da amostra (média por horizonte; "dentro" = calibrado no próprio dia):'); p(fora.groupby('h')[['rmse_log', 'rmse_log_dentro', 'rmse_bps', 'rmse_bps_dentro']].mean().assign(pares=fora.groupby('h').size()).round(3).to_string())

    p('\n== Curvas ==')
    p(f'Q >= P: {100 * (S.cpd_q >= S.cpd_p_efetiva - 1e-12).mean():.3f}% das linhas; Q crescente no prazo em todas as companhias: {bool(S.sort_values("T").groupby("cnpj").cpd_q.apply(lambda v: v.is_monotonic_increasing).all())}')

    final = cal.metricas(u)
    resumo = dict(data=data, fonte_curva=curva.fonte, flag_curva=curva.flag, fonte_debentures=fonte_deb, **C, metricas=final, comparacao_kappa=dict(kappa=Ck['kappa'], erro_log=Ck['erro_log'], no_limite=Ck['no_limite']))
    with open(os.path.join(BASE, 'src', 'aplicacoes', 'calibragem_spread.json'), 'w', encoding='utf-8') as f: json.dump(resumo, f, ensure_ascii=False, indent=1)
    txt = '\n'.join(L)
    with open(os.path.join(HIST, f'curvas_credito_{data}_validacao.txt'), 'w', encoding='utf-8') as f: f.write(txt + '\n')
    print(txt)

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
