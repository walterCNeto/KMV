"""Curvas de crédito por emissor (P, Q e spread), sob demanda: não faz parte do run_all diário. Uso: python run_aplicacoes.py [data-base AAAA-MM-DD] (padrão: último resultado_).
Lê saida/historico/ (resultado_, params_, kmv_painel, eventos_credito) e src/escala_mestra.csv; baixa curva e debêntures para raw/. Grava em saida/historico/:
curvas_credito_<data>.parquet (spreads contínuos, em decimal), debentures_spread_<data>.csv (spreads efetivos anuais, em bps), curvas_comparacao_<data>.csv,
curvas_credito_<data>_validacao.txt; e src/aplicacoes/calibragem_spread.json."""
import glob, json, os, sys
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, 'src'))
from aplicacoes import calibra_spread as cal, curvas as cv, debentures as db, juros

HIST = os.path.join(BASE, 'saida', 'historico')
DUR_CURTA = 0.25   # anos

def setor_curto(s): return str(s).replace('Emp. Adm. Part. - ', '').strip()

def tabela_debentures(d, E, curva, r, lgd, C, data):
    """Spread do modelo, hazard implícito no mercado (cap. 10 e fórmula direta), resíduo (mercado − modelo; positivo = barato) e flags."""
    m = cal.amostra(d)
    for col in ('spread_modelo', 'spread_modelo_grau', 'hazard_mercado_cds', 'hazard_mercado_direto'): d[col] = np.nan
    x = d[m]
    d.loc[m, 'spread_modelo'] = cal.spread_modelo(x, E, r, C['kappa'], lgd)
    d.loc[m, 'spread_modelo_grau'] = cal.spread_modelo(x, E, r, x.grau.map(lambda g: C['kappa_por_grau'].get(g, {}).get('kappa', C['kappa'])).values, lgd)
    for i, l in d[m & (d.spread_mercado > 0) & (d.duration_anos >= 1 / 12)].iterrows():
        T = round(l.duration_anos * 12) / 12; L = lgd[l.especie]; rT = float(np.log1p(curva.pre(T)))
        d.loc[i, 'hazard_mercado_direto'] = float(cv.hazard_do_spread(np.log1p(l.spread_mercado), L, T))
        try: d.loc[i, 'hazard_mercado_cds'] = float(cv.lt.hazard_de_cds([T], [l.spread_mercado], rT, 1 - L, por_ano=12).hazards[0])
        except ValueError: pass      # spread alto demais para o intervalo de busca do bootstrap
    for col in ('spread_mercado', 'spread_modelo', 'spread_modelo_grau'): d[col + '_bps'] = d[col] * 1e4
    d['residuo_bps'] = d.spread_mercado_bps - d.spread_modelo_bps
    d['na_estimacao'] = cal.na_estimacao(d)
    d['flags'] = ['; '.join(f for f, v in (('incentivada', l.incentivada), ('emissor em default', l.em_default), ('sem emissor no KMV', pd.isna(l.cnpj_kmv)), ('sem spread', pd.isna(l.spread_mercado)),
                                           ('spread não positivo', l.spread_mercado <= 0), (curva.flag, bool(curva.flag)), ('spread de emissão (SND)', l.indexador == 'emissão')) if v) for l in d.itertuples()]
    d.insert(0, 'data', data)
    return d[['data', 'papel', 'emissor', 'cnpj_emissor', 'cnpj_kmv', 'ticker', 'empresa', 'setor', 'grau', 'em_default', 'especie', 'incentivada', 'indexador', 'indice', 'taxa_indicativa', 'duration_anos',
              'vencimento', 'spread_mercado_bps', 'spread_modelo_bps', 'spread_modelo_grau_bps', 'residuo_bps', 'hazard_mercado_cds', 'hazard_mercado_direto', 'na_estimacao', 'flags']]

def relatorio(data, curva, fonte_deb, E, d, S, comp, rot, C, C2, r, lgd):
    L = []; p = L.append
    usados = d[d.na_estimacao]; cas = d[d.cnpj_kmv.notna() & d.spread_mercado_bps.notna()]; inc = cas[cas.incentivada & cas.spread_modelo_bps.notna()]
    est = cal.estatisticas(usados)
    p(f'Curvas de crédito, data-base {data}'); p(f'Curva: {curva.fonte} {curva.flag}'); p(f'Debêntures: {fonte_deb}')
    p(f'Emissores KMV: {len(E)} ({int(E.em_default.sum())} em episódio de default)')
    p(f'Debêntures no arquivo: {len(d)}; com taxa: {int(d.taxa_indicativa.notna().sum())}; com spread: {int(d.spread_mercado_bps.notna().sum())}; com taxa e emissor no KMV: '
      f'{int((d.cnpj_kmv.notna() & d.taxa_indicativa.notna()).sum())} ({d[d.taxa_indicativa.notna()].cnpj_kmv.nunique()} emissores)')
    p(f'Na estimação: {C["n_papeis"]} ({C["n_emissores"]} emissores). Fora, entre as casadas com spread: incentivadas {int(cas.incentivada.sum())}; em default {int((~cas.incentivada & cas.em_default).sum())}; '
      f'spread <= 0 {int((~cas.incentivada & ~cas.em_default & (cas.spread_mercado_bps <= 0)).sum())}')
    p(f'κ global = {C["kappa"]:.3f}{" (NO LIMITE)" if C["kappa_no_limite"] else ""}; RMSE log-spread = {C["erro_log"]:.3f}; com κ por grau = {C["erro_log_por_grau"]:.3f}')
    p(f'Sensibilidade, sem duration < {DUR_CURTA:g} ano ({C["n_papeis"] - C2["n_papeis"]} papéis fora): κ = {C2["kappa"]:.3f}, RMSE = {C2["erro_log"]:.3f}, n {C2["n_papeis"]}')
    for g, v in C['kappa_por_grau'].items(): p(f'  {g}: κ = {v["kappa"]:.3f}{"" if v["proprio"] else " (global)"}, RMSE {v["erro_log"]:.3f}, {v["n_papeis"]} papéis, {v["n_emissores"]} emissores')
    fmt = lambda s: (f'n {s["n"]} ({s["emissores"]} emissores), Spearman {s["spearman"]:.3f}, erro abs. médio {s["erro_abs_medio_bps"]:.1f} bps (mediano {s["erro_abs_mediano_bps"]:.1f}), '
                     f'resíduo mediano {s["residuo_mediano_bps"]:.1f} bps')
    p('Geral (estimação): ' + fmt(est))
    emis = usados.groupby('cnpj_kmv')[['spread_mercado_bps', 'spread_modelo_bps']].median()
    p(f'Por emissor (mediana dos papéis, {len(emis)}): Spearman {emis.corr("spearman").iloc[0, 1]:.3f}')
    p(f'Spread mediano (estimação): mercado {usados.spread_mercado_bps.median():.1f} bps, modelo {usados.spread_modelo_bps.median():.1f} bps; modelo < 1 bp em {int((usados.spread_modelo_bps < 1).sum())} papéis')
    g_ = usados.assign(residuo_bps=usados.spread_mercado_bps - usados.spread_modelo_grau_bps, spread_modelo_bps=usados.spread_modelo_grau_bps)
    p('Variante κ por grau: ' + fmt(cal.estatisticas(g_)))
    p('Incentivadas (fora da estimação): ' + fmt(cal.estatisticas(inc)))
    p('Por setor (estimação, setores com 5 papéis ou mais):')
    for s, g in sorted(usados.groupby(usados.setor.map(setor_curto)), key=lambda t: -len(t[1])):
        if len(g) >= 5: p(f'  {s}: ' + fmt(cal.estatisticas(g)))
    ver = ['papel', 'ticker', 'grau', 'especie', 'indexador', 'duration_anos', 'spread_mercado_bps', 'spread_modelo_bps', 'residuo_bps']
    p('10 mais baratos (mercado acima do modelo):'); p(usados.nlargest(10, 'residuo_bps')[ver].round(3).to_string(index=False))
    p('10 mais ricos (mercado abaixo do modelo):'); p(usados.nsmallest(10, 'residuo_bps')[ver].round(3).to_string(index=False))
    h = d.dropna(subset=['hazard_mercado_cds', 'hazard_mercado_direto']); rel = h.hazard_mercado_cds / h.hazard_mercado_direto - 1
    p(f'Spread de mercado -> hazard, bootstrap do cap. 10 × fórmula direta: n {len(h)}, diferença relativa mediana {rel.median():.3f}, percentil 95 do módulo {rel.abs().quantile(.95):.3f}')
    dif = []
    for _, g in S.groupby('cnpj'):
        g = g.sort_values('T')
        if g.cpd_q.iloc[-1] < 0.99: dif.append((float(g[g['T'] == 5].spread_quirografaria.iloc[0]) * 1e4, cv.spread_cds(5, g['T'].values, g.cpd_q.values, r, lgd['quirografaria']) * 1e4))
    dif = np.array(dif); ok = dif[:, 0] > 1
    p(f'Spread Q de 5 anos (quirografária), fórmula direta × CDS par do cap. 10: n {len(dif)}, medianas {np.median(dif[:, 0]):.1f} × {np.median(dif[:, 1]):.1f} bps, razão CDS/direta mediana {np.median(dif[ok, 1] / dif[ok, 0]):.3f}')
    p(f'Forma Merton: curta invertida em {S[S["flags"].str.contains("curta")].cnpj.nunique()} companhias, platô em {S[S["flags"].str.contains("platô")].cnpj.nunique()}; Q >= P em todas as linhas: {bool((S.cpd_q >= S.cpd_p_merton - 1e-12).all())}')
    p('Mediana de CPD_P (%) por grau e prazo, Merton × migração:')
    w = comp.pivot(index='grau', columns='T', values=['merton', 'migracao']).reindex([g for g in rot if g in set(comp.grau)])
    w.insert(0, ('n', ''), comp.groupby('grau').n.first())
    p(w.assign(**{}).pipe(lambda t: t.mul([1] + [100] * (t.shape[1] - 1))).round(3).to_string())
    return '\n'.join(L), est

def main(data=None):
    data = data or sorted(glob.glob(os.path.join(HIST, 'resultado_????-??-??.csv')))[-1][-14:-4]
    R = pd.read_csv(os.path.join(HIST, f'resultado_{data}.csv'), dtype={'cnpj': str})
    P = json.load(open(os.path.join(HIST, f'params_{data}.json'), encoding='utf-8'))
    r, lgd = P['r_continuo'], cv.carrega_lgd()
    E = cv.emissores(R, data, os.path.join(HIST, 'eventos_credito.csv'))
    curva = juros.carrega_curva(BASE, data, P['cdi_pct'])
    taxas, snd, fonte_deb = db.baixa_dados(BASE, data)
    d = db.monta(taxas, snd, curva, E)
    C = cal.estima(d, E, r, lgd)
    C2 = cal.estima(d[~(d.duration_anos < DUR_CURTA)], E, r, lgd)      # só sensibilidade: o κ principal usa todos os papéis elegíveis
    d = tabela_debentures(d, E, curva, r, lgd, C, data)
    d.to_csv(os.path.join(HIST, f'debentures_spread_{data}.csv'), index=False)

    Gs, rot = cv.gerador_do_painel(BASE)
    S = cv.estrutura(E, Gs, rot, r, C['kappa'], lgd); S.insert(0, 'data', data)
    S.to_parquet(os.path.join(HIST, f'curvas_credito_{data}.parquet'), index=False)
    comp = cv.comparacao(S, rot); comp.to_csv(os.path.join(HIST, f'curvas_comparacao_{data}.csv'), index=False)

    txt, est = relatorio(data, curva, fonte_deb, E, d, S, comp, rot, C, C2, r, lgd)
    resumo = dict(data=data, fonte_curva=curva.fonte, flag_curva=curva.flag, fonte_debentures=fonte_deb, **C, sem_duration_curta=dict(corte_anos=DUR_CURTA, n_papeis=C2['n_papeis'], kappa=C2['kappa'], erro_log=C2['erro_log']), spearman=est['spearman'], erro_abs_medio_bps=est['erro_abs_medio_bps'])
    with open(os.path.join(BASE, 'src', 'aplicacoes', 'calibragem_spread.json'), 'w', encoding='utf-8') as f: json.dump(resumo, f, ensure_ascii=False, indent=1)
    with open(os.path.join(HIST, f'curvas_credito_{data}_validacao.txt'), 'w', encoding='utf-8') as f: f.write(txt + '\n')
    pd.set_option('display.width', 250); print(txt)

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
