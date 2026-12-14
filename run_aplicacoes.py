"""Curvas de crédito por emissor (P, Q e spread), sob demanda: não faz parte do run_all diário. Uso: python run_aplicacoes.py [data-base AAAA-MM-DD] (padrão: último resultado_).
Lê saida/historico/ (resultado_, params_, kmv_painel, eventos_credito) e src/escala_mestra.csv; baixa curva e debêntures para raw/. Grava em saida/historico/:
curvas_credito_<data>.parquet (parcela de crédito e ℓ contínuos, em decimal), debentures_spread_<data>.csv (spreads efetivos anuais, em bps), curvas_comparacao_<data>.csv,
diagnostico_intra_emissor_<data>.csv, estabilidade_spread.csv, estabilidade_fora_amostra.csv, curvas_credito_<data>_validacao.txt; e src/aplicacoes/calibragem_spread.json."""
import glob, json, os, sys
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, 'src'))
from aplicacoes import calibra_spread as cal, curvas as cv, debentures as db, diagnostico as dg, estabilidade as est, juros

HIST = os.path.join(BASE, 'saida', 'historico')
INDEXADORES = ('DI', 'IPCA', 'PRE')
# Parcela do spread explicada por default na literatura (rating americano; sem correspondência direta com a escala mestra)
HUANG_HUANG = 'Huang e Huang (versão de trabalho de 2002, Tabela 2, 4 anos): Aaa 2,1%, Aa 9,2%, A 10,3%, Baa 20,3%, Ba 53,9%, B 94,8%; 10 anos: Baa 29,1%, B 82,5%'
LONGSTAFF = 'Longstaff, Mithal e Neis (2005), pelo resumo do CFA Digest: parcela de default média de 50% a pelo menos 83%, conforme rating e curva livre de risco'

def setor_curto(s): return str(s).replace('Emp. Adm. Part. - ', '').strip()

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
                                           ('spread de emissão (SND)', l.indexador == 'emissão')) if v) for l in x.itertuples()]
    x.insert(0, 'data', data)
    return x[['data', 'papel', 'emissor', 'cnpj_emissor', 'cnpj_kmv', 'ticker', 'empresa', 'setor', 'grau', 'em_default', 'especie', 'incentivada', 'amortizacao', 'resgate_antecipado', 'indexador',
              'indice', 'taxa_indicativa', 'duration_anos', 'faixa', 'vencimento', 'spread_mercado_bps', 'l_bps', 'credito_bps', 'spread_modelo_bps', 'residuo_bps', 'hazard_q_implicito',
              'hazard_mercado_cds', 'na_estimacao', 'flags']]

def fracao_default(d):
    """Por grau, nos papéis da estimação: média de crédito/modelo (parcela do modelo) e razão das médias crédito/mercado."""
    x = d[d.na_estimacao]; g = x.assign(parcela=x.credito_bps / x.spread_modelo_bps).groupby('grau')
    T = pd.DataFrame(dict(n=g.size(), mercado_bps=g.spread_mercado_bps.mean(), credito_bps=g.credito_bps.mean(), l_bps=g.l_bps.mean(), parcela_default=g.parcela.mean()))
    T['credito_sobre_mercado'] = T.credito_bps / T.mercado_bps
    T.loc['Total'] = [len(x), x.spread_mercado_bps.mean(), x.credito_bps.mean(), x.l_bps.mean(), (x.credito_bps / x.spread_modelo_bps).mean(), x.credito_bps.mean() / x.spread_mercado_bps.mean()]
    return T

def main(data=None):
    data = data or sorted(glob.glob(os.path.join(HIST, 'resultado_????-??-??.csv')))[-1][-14:-4]
    R = pd.read_csv(os.path.join(HIST, f'resultado_{data}.csv'), dtype={'cnpj': str})
    P = json.load(open(os.path.join(HIST, f'params_{data}.json'), encoding='utf-8'))
    r, lgd = P['r_continuo'], cv.carrega_lgd()
    E = cv.emissores(R, data, os.path.join(HIST, 'eventos_credito.csv'))
    curva = juros.carrega_curva(BASE, data, P['cdi_pct'])
    taxas, snd, fonte_deb = db.baixa_dados(BASE, data)
    Gs, rot = cv.gerador_do_painel(BASE); zh = cv.z_hibrida(Gs, rot)
    d = db.monta(taxas, snd, curva, E)
    L = []; p = L.append
    pd.set_option('display.width', 250)

    # ------------------------------------------------ passos: I1 publicado -> correções -> híbrida -> híbrida com ℓ
    curva0 = juros.ettj_anbima(data, os.path.join(BASE, 'raw', 'curvas'), t_min=0.0) if not curva.flag else curva
    d0 = db.monta(taxas, snd, curva0, E, override=None)
    passos = {}
    for nome, base_, z, com_l in (('I1 (Merton, sem ℓ)', d0, cv.z_merton, False), ('+ correções', d, cv.z_merton, False), ('+ curva híbrida', d, zh, False), ('+ ℓ (final)', d, zh, True)):
        C_ = cal.estima(base_, E, r, lgd, z, com_l=com_l, por_grau=False); x = cal.aplica(base_, E, r, lgd, z, C_); x['na_estimacao'] = cal.na_estimacao(x); passos[nome] = (x, C_)
    C = cal.estima(d, E, r, lgd, zh)
    x = monta_saida(cal.aplica(d, E, r, lgd, zh, C), data, curva, lgd)
    x.to_csv(os.path.join(HIST, f'debentures_spread_{data}.csv'), index=False)

    # ------------------------------------------------ curvas por emissor
    S = cv.estrutura(E, Gs, rot, r, C['kappa'], lgd); S.insert(0, 'data', data)
    fx = cal.faixa(S['T'])
    for g in INDEXADORES: S[f'l_{g.lower()}'] = cal.l_dos_papeis(C['l'], [g] * len(S), fx)
    S.to_parquet(os.path.join(HIST, f'curvas_credito_{data}.parquet'), index=False)
    comp = cv.comparacao(S, rot); comp.to_csv(os.path.join(HIST, f'curvas_comparacao_{data}.csv'), index=False)

    # ------------------------------------------------ relatório
    p(f'Curvas de crédito, data-base {data}'); p(f'Curva: {curva.fonte} {curva.flag}'); p(f'Debêntures: {fonte_deb}')
    p(f'Emissores KMV: {len(E)} ({int(E.em_default.sum())} em episódio de default). Debêntures: {len(x)}; com taxa {int(x.taxa_indicativa.notna().sum())}; na estimação {C["n_papeis"]} ({C["n_emissores"]} emissores)')

    p('\n== 1. Diagnóstico intra-emissor (emissores com 3 papéis ou mais, na estimação) ==')
    x0, xc = passos['I1 (Merton, sem ℓ)'][0], passos['+ correções'][0]
    troca = d0[['papel', 'ticker']].merge(d[['papel', 'ticker']], on='papel', suffixes=('_antes', '_depois')); troca = troca[troca.ticker_antes.fillna('') != troca.ticker_depois.fillna('')]
    p(f'Erro 1 (casamento): {len(troca)} papéis mudam de emissor: ' + ', '.join(f'{a} {b}->{c}' for a, b, c in troca.itertuples(index=False)))
    m = d0[['papel', 'spread_mercado', 'duration_anos', 'indexador']].merge(d[['papel', 'spread_mercado']], on='papel', suffixes=('_antes', '_depois'))
    m = m[(m.spread_mercado_antes - m.spread_mercado_depois).abs() > 1e-6]
    for i, g in m.groupby('indexador'):
        p(f'Erro 2 (curva abaixo do 1º vértice): {i}: {len(g)} papéis, spread de mercado mediano {1e4 * g.spread_mercado_antes.median():.3f} -> {1e4 * g.spread_mercado_depois.median():.3f} bps')
    comuns = set(dg.amostra_intra(x0).papel) & set(dg.amostra_intra(xc).papel) & set(dg.amostra_intra(passos['+ ℓ (final)'][0]).papel)
    p('Dispersão do resíduo dentro do emissor (mesmos papéis):')
    for nome, (xx, _) in passos.items():
        s = dg.dispersao(xx, comuns); p(f'  {nome}: {s["dispersao_bps"]:.3f} bps (mediana do desvio absoluto {s["mediana_abs_bps"]:.3f}), n {s["n"]}, {s["emissores"]} emissores')
    diag = []
    for nome in ('I1 (Merton, sem ℓ)', '+ correções', '+ ℓ (final)'):
        t = dg.regressao(passos[nome][0]); t.insert(0, 'passo', nome); diag.append(t)
        p(f'Regressão intra-emissor do resíduo (bps), {nome}:'); p(t.drop(columns='passo').round(3).to_string(index=False))
    pd.concat(diag).to_csv(os.path.join(HIST, f'diagnostico_intra_emissor_{data}.csv'), index=False)

    p('\n== 2-3. κ e ℓ ==')
    p(f'κ = {C["kappa"]:.3f}{" (NO LIMITE)" if C["kappa_no_limite"] else ""}')
    for titulo, tab in (('ℓ (bps, contínuo), não incentivadas', C['l']), ('ℓ das incentivadas', C['l_incentivada'])):
        p(titulo + ':'); p(pd.DataFrame(tab).assign(l=lambda t: (1e4 * t.l).round(3)).to_string(index=False))
    for g, v in C['kappa_por_grau'].items(): p(f'  κ por grau, ℓ fixo: {g}: {v["kappa"]:.3f}{"" if v["proprio"] else " (global)"}, RMSE log {v["erro_log"]:.3f}, {v["n_papeis"]} papéis')

    k_livre, livre = cal.sem_restricao(d, E, r, lgd, zh, C['kappa'])
    p(f'Sensibilidade às restrições: κ sem restrição de sinal = {k_livre:.3f}; s − crédito (ℓ sem restrição), mediana por grupo:')
    p(livre.round(3).to_string(index=False))

    p('\n== 4. Métricas ==')
    linhas = []
    for nome, (xx, C_) in passos.items():
        linhas.append(dict(passo=nome, kappa=C_['kappa'], **cal.metricas(xx[cal.na_estimacao(xx)])))
    p('Não incentivadas (estimação):'); p(pd.DataFrame(linhas).round(3).to_string(index=False))
    inc = lambda xx: xx[xx.incentivada.fillna(False).astype(bool) & ~xx.em_default.fillna(False).astype(bool) & cal.amostra(xx)]
    p('Incentivadas:'); p(pd.DataFrame([dict(passo=n_, **cal.metricas(inc(xx))) for n_, (xx, _) in passos.items()]).round(3).to_string(index=False))
    p('Por setor, modelo final (5 papéis ou mais):')
    u = x[x.na_estimacao]
    p(pd.DataFrame([dict(setor=s, **cal.metricas(g)) for s, g in u.groupby(u.setor.map(setor_curto)) if len(g) >= 5]).sort_values('n', ascending=False).round(3).to_string(index=False))

    p('\n== Fração do spread explicada por default, por grau ==')
    fr = fracao_default(x); p(fr.reindex([g for g in rot if g in fr.index] + ['Total']).round(3).to_string()); p(HUANG_HUANG); p(LONGSTAFF)

    p('\n== 5. Estabilidade ==')
    fim = pd.Timestamp(data) + pd.offsets.BDay(3)
    serie, fora = est.roda(BASE, E, snd, r, lgd, zh, fim)
    serie = est.acumula(serie, os.path.join(HIST, 'estabilidade_spread.csv'), ['data']); serie.to_csv(os.path.join(HIST, 'estabilidade_spread.csv'), index=False)
    fora = est.acumula(fora, os.path.join(HIST, 'estabilidade_fora_amostra.csv'), ['calibrado', 'medido']); fora.to_csv(os.path.join(HIST, 'estabilidade_fora_amostra.csv'), index=False)
    p(f'{len(serie)} dias (a ANBIMA só mantém cerca de 5 no acesso público; insumos do emissor fixos em {data})')
    p(serie.round(3).T.to_string(header=False))
    p('Fora da amostra (média por horizonte h; "dentro" = calibrado no próprio dia):')
    p(fora.groupby('h')[['rmse_log', 'rmse_log_dentro', 'rmse_bps', 'rmse_bps_dentro']].mean().assign(pares=fora.groupby('h').size()).round(3).to_string())
    p('Pares com h = 5:'); p(fora[fora.h == 5].round(3).to_string(index=False) if (fora.h == 5).any() else '  nenhum')

    p('\n== 6. Resíduos (modelo final) ==')
    ver = ['papel', 'ticker', 'grau', 'especie', 'indexador', 'duration_anos', 'spread_mercado_bps', 'l_bps', 'credito_bps', 'residuo_bps']
    p('10 mais baratos:'); p(u.nlargest(10, 'residuo_bps')[ver].round(3).to_string(index=False))
    p('10 mais ricos:'); p(u.nsmallest(10, 'residuo_bps')[ver].round(3).to_string(index=False))

    p('\n== Curvas ==')
    p(f'fator do emissor (híbrida): mediana {S[S["T"] == 1].fator.median():.3f}, p5 {S[S["T"] == 1].fator.quantile(.05):.3f}, p95 {S[S["T"] == 1].fator.quantile(.95):.3f}')
    p(f'Q >= P em todas as linhas: {bool((S.cpd_q >= S.cpd_p_hibrida - 1e-12).all())}; Merton: curta invertida {S[S["flags"].str.contains("curta")].cnpj.nunique()}, platô {S[S["flags"].str.contains("platô")].cnpj.nunique()} companhias')
    p('Mediana de CPD_P (%) por grau e prazo:')
    w = comp.pivot(index='grau', columns='T', values=['hibrida', 'migracao', 'merton']).reindex([g for g in rot if g in set(comp.grau)])
    p((100 * w).round(3).to_string())
    dif = []
    for _, g in S.groupby('cnpj'):
        g = g.sort_values('T')
        if g.cpd_q.iloc[-1] < 0.99: dif.append((float(g[g['T'] == 5].spread_quirografaria.iloc[0]) * 1e4, cv.spread_cds(5, g['T'].values, g.cpd_q.values, r, lgd['quirografaria']) * 1e4))
    dif = np.array(dif); ok = dif[:, 0] > 1
    p(f'Cap. 10, crédito de 5 anos quirografário, LGD·h_Q × CDS par: razão mediana {np.median(dif[ok, 1] / dif[ok, 0]):.3f} (n {int(ok.sum())})')

    final = cal.metricas(u)
    resumo = dict(data=data, fonte_curva=curva.fonte, flag_curva=curva.flag, fonte_debentures=fonte_deb, **C, metricas=final, kappa_sem_restricao=k_livre)
    with open(os.path.join(BASE, 'src', 'aplicacoes', 'calibragem_spread.json'), 'w', encoding='utf-8') as f: json.dump(resumo, f, ensure_ascii=False, indent=1)
    txt = '\n'.join(L)
    with open(os.path.join(HIST, f'curvas_credito_{data}_validacao.txt'), 'w', encoding='utf-8') as f: f.write(txt + '\n')
    print(txt)

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
