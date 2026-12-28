"""Curvas de crédito por emissor (P, Q e spread), sob demanda: não faz parte do run_all diário (que só acumula o histórico da ANBIMA). Uso: python run_aplicacoes.py [data-base AAAA-MM-DD]
(padrão: último resultado_). Lê saida/historico/ (resultado_, params_, kmv_painel, eventos_credito), src/escala_mestra.csv e src/aplicacoes/grupos.csv; baixa curva e debêntures para raw/.
Fontes passam pela contingência de src/fontes.py: sem ETTJ, debêntures ou SND dentro da tolerância, as aplicações são puladas (o KMV não depende delas); sem CRI/CRA, só eles.
Grava em saida/historico/: instrumentos_<data>.parquet e fluxos_instrumentos_<data>.parquet (carteira consolidada), grupos_<data>.csv, sinal_emissor_<data>.csv, liquidez_<data>.csv,
fontes_<data>.csv, curvas_credito_<data>.parquet (parcela de crédito e ℓ contínuos, em decimal), debentures_spread_<data>.csv (spreads efetivos anuais, em bps),
curvas_comparacao_<data>.csv, diagnostico_intra_emissor_<data>.csv, estabilidade_spread.csv, estabilidade_fora_amostra.csv, curvas_credito_<data>_validacao.txt; e
src/aplicacoes/calibragem_spread.json.
Marcação a mercado (aplicacoes/marcacao.py): acumula os negócios da B3 em negocios_b3.parquet, grava marcacao_<data>.csv, laudos, insumos da calculadora, o backtest da hierarquia
e src/aplicacoes/tolerancias_marcacao.csv."""
import glob, json, os, sys
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass
import numpy as np, pandas as pd
from scipy.stats import norm

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, 'src'))
from aplicacoes import calibra_spread as cal, carteira, cri_cra, curvas as cv, debentures as db, diagnostico as dg, ecl, estabilidade as est, grupos, historico, juros
from aplicacoes import cadastro_cri_cra
from aplicacoes import consistencia as cons, titulos
from aplicacoes import marcacao as mc, marcacao_rodada as mr, negocios
import fontes

HIST = os.path.join(BASE, 'saida', 'historico')
INDEXADORES = ('DI', 'IPCA', 'PRE')
PD_IMPLICITA = 'PD implícita de mercado (convenção LGD)'
PARAMETROS = dict(tratamento_default='valor_justo', ordem_fontes_primarias='negocios_primeiro')      # parâmetros da marcação (linha de comando: --tratamento-default, --ordem-fontes-primarias)
MODO_QP = dict(modo_qp='congelado')      # α e β da PD implícita: 'congelado' (spread_qp_vigente.json) ou 'diario' (reestimados); linha de comando: --modo-qp
FORMAS = (('p', 'Q = P'), ('kappa', 'κ'), ('alpha', 'β = 1, α livre'), ('q', PD_IMPLICITA + ': α, β'))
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
                                           ('suporte de grupo', l.suporte in ('forte', 'nucleo', 'moderado')),
                                           ('spread de emissão (SND)', l.indexador == 'emissão')) if v) for l in x.itertuples()]
    x.insert(0, 'data', data)
    return x[['data', 'papel', 'emissor', 'cnpj_emissor', 'cnpj_kmv', 'ticker', 'empresa', 'setor', 'grau', 'em_default', 'suporte', 'ticker_ctl', 'especie', 'incentivada', 'amortizacao',
              'resgate_antecipado', 'indexador', 'indice', 'taxa_indicativa', 'duration_anos', 'faixa', 'vencimento', 'spread_mercado_bps', 'l_bps', 'credito_bps', 'spread_modelo_bps', 'residuo_bps',
              'credito_p_bps', 'spread_modelo_p_bps', 'gap_pq_bps', 'hazard_q_implicito', 'hazard_mercado_cds', 'na_estimacao', 'flags']]

def roda_forma(d, E, r, lgd, z, forma):
    C = cal.estima(d, E, r, lgd, z, forma=forma); x = cal.aplica(d, E, r, lgd, z, C); x['na_estimacao'] = cal.na_estimacao(x)
    return C, x

def l_resumo(tab): return {f'ℓ {t["indexador"]} {t["faixa"]}': 1e4 * t['l'] for t in tab}

def _fixo(C):
    """(α, β) a manter nas reestimativas internas da rodada (estabilidade, backtests); None no modo diário."""
    return (C['alpha'], C['beta']) if C['modo_qp'] == 'congelado' else None

def consistencia_precos(p, tab, data, dia, dias, d, E, r, lgd, z, snd, agenda, agenda_hist, pagos, cri, N, carteira_ids, C, cdi, ipca, R, porte):
    """Seções 8 a 11 do relatório: títulos públicos, debêntures, backtest e PLA; grava os CSV que o app lê."""
    out = lambda nome: os.path.join(HIST, f'{nome}_{data}.csv'); semaforo = []
    p('\n== 8. Títulos públicos: PU à taxa ANBIMA (regras oficiais) e preço pela ETTJ ==')
    titulos.carrega(BASE, data)      # registra a fonte na data-base (contingência de src/fontes.py)
    TT, VV = (pd.read_parquet(os.path.join(HIST, a)) for a in (titulos.ARQ_TAXAS, titulos.ARQ_VNA)); TP = []
    for d_, x in sorted(dias.items()):
        dia_ = f'{d_:%Y-%m-%d}'; taxas, vna = TT[TT.data == dia_], VV[VV.data == dia_]
        if len(taxas) and len(vna): TP.append(titulos.confere(taxas, vna, x['curva']))
    TP = pd.concat(TP, ignore_index=True).drop_duplicates(['data', 'titulo', 'vencimento']); TP.to_csv(out('consistencia_titulos'), index=False)
    g = TP.groupby('titulo').agg(precos=('erro_bp', 'size'), dias=('data', 'nunique'), erro_max_bp=('erro_bp', 'max'), erro_pu_max=('erro_pu', lambda s: s.abs().max()),
                                 pu_identico=('erro_pu', lambda s: int((s.abs() < 5e-7).sum()))).reset_index()
    p('(a) PU calculado × ANBIMA, todos os dias do histórico:'); p(g.to_string(index=False, float_format=lambda v: f'{v:.6f}'))
    hoje = TP[TP.data == data]; semaforo.append(dict(meta='títulos públicos: |erro| <= 0,01 bp', valor=float(TP.erro_bp.max()), semaforo=cons.semaforo_titulos(TP.erro_bp.max())))
    u = TP.dropna(subset=['erro_ettj_bp'])
    p('(b) preço pela ETTJ: taxa implícita - taxa indicativa (bps), todos os dias:')
    tab(u.groupby('titulo').erro_ettj_bp.agg(n='size', mediana_abs=lambda s: s.abs().median(), maximo_abs=lambda s: s.abs().max(), media='mean').reset_index())
    p('(b) por vértice na data-base:'); tab(hoje.dropna(subset=['erro_ettj_bp'])[['titulo', 'vencimento', 'du', 'taxa', 'taxa_ettj', 'erro_ettj_bp']])

    p('\n== 9. Debêntures: PU do fluxo à taxa indicativa × ANBIMA ==')
    Rd = cons.reprecifica(dia, snd, agenda, data, cdi, ipca); Rd.to_csv(out('consistencia_debentures'), index=False)
    res = cons.resumo(Rd); res.to_csv(out('consistencia_resumo'), index=False); p('Depois (motor atual), sem eventos extraordinários:'); tab(res)
    semaforo += [dict(meta=f'debêntures {x.indexador}: mediana <= 1 bp e p90 <= 3 bp', valor=x.p90_bp, semaforo=x.semaforo) for x in res.itertuples() if x.indexador != 'todos']
    E_ = cons.escada(dia, snd, agenda, data, cdi, ipca); E_.to_csv(out('consistencia_escada'), index=False)
    p('Antes × depois, correções acumuladas (mediana e p90 do |erro| em bp):')
    ordem = [n for _, n, _ in cons.PASSOS]
    p(E_.pivot(index='passo', columns='indexador', values=['mediana_bp', 'p90_bp']).reindex(ordem).round(3).to_string())
    ev = Rd[Rd.evento != '']; p(f'Fora da meta por evento extraordinário: {len(ev)}'); 
    if len(ev): tab(ev[['papel', 'indexador', 'erro_bp', 'evento']])
    grandes = Rd[(Rd.evento == '') & (Rd.erro_bp.abs() > 10)].sort_values('erro_bp')
    p(f'Acima de 10 bp: {len(grandes)}'); 
    if len(grandes): tab(grandes[['papel', 'indexador', 'erro_bp', 'erro_par_bp', 'duration', 'dur_anbima', 'vna_fonte', 'causa']])
    p(f'PU par do nosso juro corrido (sobre o VNA do SND) a até 1 bp do da ANBIMA: {int((Rd.vna_fonte == "SND").sum())} de {len(Rd)}; nos demais o VNA é o implícito no PU par publicado.')

    p('\n== 10. Backtest de marcação fora da amostra (não incentivadas; erro em bps de spread) ==')
    vm = pd.Series(R.E.values, index=R.cnpj).dropna().groupby(level=0).first()
    B, BR = cons.backtest(d, Rd, E, r, lgd, z, vm.to_dict(), porte, fixo=_fixo(C)); B.to_csv(out('backtest'), index=False); BR.to_csv(out('backtest_resumo'), index=False)
    p(f'Universo: {len(B)} papéis de {B.cnpj_emissor.str[:8].nunique()} emissores')
    for corte in ('total', 'papéis do emissor', 'valor de mercado'):
        p(f'{corte}:'); tab(BR[BR.corte == corte].drop(columns='corte'))

    deb_b3, cri_b3 = mr.universo_b3(N, data, set(d.papel), set(cri.papel) if cri is not None else set())      # negociados na B3 sem taxa indicativa da ANBIMA
    p(f'Universo da marcação além da ANBIMA (negócios da B3 nos últimos {mr.JANELA_NEGOCIOS} dias úteis): {len(deb_b3)} debêntures, {len(cri_b3)} CRI/CRA')
    cad_cri = cadastro_cri_cra.carrega(BASE, data, cadastro_cri_cra.sem_indice(cri) + cri_b3)
    f_ev = os.path.join(HIST, 'eventos_credito.csv'); EV = pd.read_csv(f_ev, dtype=str) if os.path.exists(f_ev) else None
    pagos_default = db.baixa_pagos(BASE, pd.Timestamp(data) - pd.Timedelta(days=mc.JANELA_DEFAULT), data)      # não pagamentos do SND no último ano (degrau D)
    marc = mr.roda(BASE, HIST, data, d, Rd, snd, agenda_hist, dias, cri, N, E, r, lgd, z, C, porte, vm.to_dict(), cdi, ipca, cadastro=cad_cri, eventos=EV, pagos_default=pagos_default, universo=(deb_b3, cri_b3),
                   documentos_ipe=mr.documentos_ipe(BASE, data), **PARAMETROS)

    p('\n== 11. Explicação de P&L (PLA): só risco nos dois lados ==')
    ruins = set(Rd.papel[(Rd.evento != '') | (Rd.erro_bp.abs() > 10)])
    liq = marc['insumos'].set_index('papel')[['faixa_papeis', 'faixa_valor']]
    P, S = cons.pla(BASE, dias, snd, agenda_hist, cdi, ipca, ruins, liq, cons.pares_fora(pagos)); P.to_csv(out('pla'), index=False); S.to_csv(out('pla_resumo'), index=False)
    p(f'{len(dias)} dias de histórico (semáforo a partir de {cons.PLA_MIN_DIAS}), {P.data.nunique() if len(P) else 0} variações diárias, {len(P)} pares papel-dia; '
      f'{int(P.evento.sum()) if len(P) else 0} com cupom ou amortização no dia; {100 * P.empate.mean() if len(P) else 0:.3f}% com taxa indicativa inalterada. Limites FRTB (MAR32, calibrados para 250 dias): '
      f'Spearman verde >= {cons.PLA_SPEARMAN[0]:.2f}, vermelho < {cons.PLA_SPEARMAN[1]:.2f}; KS verde <= {cons.PLA_KS[0]:.2f}, vermelho > {cons.PLA_KS[1]:.2f}; zona = a pior das duas.')
    if len(S): tab(S)
    t = S[(S.nivel == 'papel-dia') & (S.corte == 'total') & (S.metodo == 'reavaliação completa') & (S.amostra == 'todos os pares')] if len(S) else S
    if len(t): semaforo.append(dict(meta=f'PLA ({len(dias)} dias de histórico)', valor=float(t.spearman.iloc[0]), semaforo=t.zona.iloc[0]))
    mr.relatorio(marc, p, tab, carteira_ids)
    pd.DataFrame(semaforo).to_csv(out('consistencia_semaforo'), index=False)
    p('\n== Semáforo =='); tab(semaforo)

def main(data=None):
    fontes.limpa(BASE)
    try: _roda(data)
    except fontes.FonteDegradada as e:
        print('APLICAÇÕES PULADAS (fonte além da tolerância):', e)
    finally:
        fontes.grava(HIST, data or sorted(glob.glob(os.path.join(HIST, 'resultado_????-??-??.csv')))[-1][-14:-4])

def _roda(data=None):
    data = data or sorted(glob.glob(os.path.join(HIST, 'resultado_????-??-??.csv')))[-1][-14:-4]
    R = pd.read_csv(os.path.join(HIST, f'resultado_{data}.csv'), dtype={'cnpj': str})
    P = json.load(open(os.path.join(HIST, f'params_{data}.json'), encoding='utf-8'))
    r, lgd = P['r_continuo'], cv.carrega_lgd()
    E0 = cv.emissores(R, data, os.path.join(HIST, 'eventos_credito.csv'))
    historico.atualiza(BASE); titulos.atualiza(BASE)
    curva = juros.carrega_curva(BASE, data)
    taxas, snd, fonte_deb = db.baixa_dados(BASE, data)
    agenda = db.baixa_agenda(BASE, data)
    hist_dias = sorted(historico.carrega(BASE))      # o PLA e os negócios precisam dos eventos já ocorridos na janela
    pagos = db.baixa_pagos(BASE, min(hist_dias[:1] + [mc.inicio_janela(data, mr.JANELA_NEGOCIOS + 25)]), data)
    agenda_hist = db.agenda_com_pagos(agenda, pagos, snd)
    try: N = negocios.carrega(BASE, data)
    except fontes.FonteDegradada as e: print('AVISO: negócios B3 pulados:', e); N = None
    try: cri = cri_cra.carrega(BASE, data)
    except fontes.FonteDegradada as e: print('AVISO: CRI/CRA pulados:', e); cri = None
    # emissores a cobrir: debêntures com taxa e devedores de CRI/CRA
    base_deb = db.monta(taxas, snd, curva, cv.efetivos(E0))
    emis = base_deb[base_deb.cnpj_emissor.str.len() == 14][['cnpj_emissor', 'emissor']].drop_duplicates('cnpj_emissor').rename(columns={'cnpj_emissor': 'cnpj', 'emissor': 'nome'})
    if cri is not None:
        cad = grupos.cadastro(BASE); fre = grupos.le_fre(BASE, (int(data[:4]) - 1, int(data[:4])))[1]
        sn = snd[snd.cnpj_emissor.str.len() == 14]
        mapa = cri_cra.mapa_nomes([(sn.emissor, sn.cnpj_emissor), (cad.DENOM_SOCIAL, cad.CNPJ_CIA), (cad.DENOM_COMERC, cad.CNPJ_CIA), (fre.Razao_Social, fre.CNPJ)])
        cri = cri_cra.casa(cri, mapa)
        novos = cri.dropna(subset=['cnpj_emissor'])[['cnpj_emissor', 'devedor']].drop_duplicates('cnpj_emissor').rename(columns={'cnpj_emissor': 'cnpj', 'devedor': 'nome'})
        emis = pd.concat([emis, novos[~novos.cnpj.isin(emis.cnpj)]], ignore_index=True)
    carteira_emp, sintetica = ecl.carrega(data)
    G = grupos.gera(BASE, data, emis, E0)
    G.to_csv(os.path.join(HIST, f'grupos_{data}.csv'), index=False)
    Es = {'sem suporte': cv.efetivos(E0), 'só grupos.csv': cv.efetivos(E0, cv.carrega_grupos()), 'regra também em listados': cv.efetivos(E0, G, listados=True), 'com suporte': cv.efetivos(E0, G)}
    E = Es['com suporte']
    Gs, rot = cv.gerador_do_painel(BASE); z = cv.z_efetiva(Gs, rot)
    ds = {k: db.monta(taxas, snd, curva, e) for k, e in Es.items()}; d = ds['com suporte']
    res = {(k, f): roda_forma(ds[k], Es[k], r, lgd, z, f) for k in Es for f, _ in FORMAS}
    # calibragem de produção: α e β congelados (padrão) ou reestimados; res guarda as estimativas livres do dia, usadas como diagnóstico
    C, porte = cal.calibra_rodada(d, E, r, lgd, z, modo=MODO_QP['modo_qp']); xa = cal.aplica(d, E, r, lgd, z, C); xa['na_estimacao'] = cal.na_estimacao(xa); xs = xa
    fixo = _fixo(C)
    # fator de liquidez/porte: testa o resíduo do modelo sem o fator nos dias do histórico; se mantido, o ℓ passa a depender do porte do emissor
    vm = pd.Series(R.E.values, index=R.cnpj).dropna().groupby(level=0).first(); aplicados = {}
    est.roda(BASE, E, snd, r, lgd, z, log=lambda *a: None, aplicados=aplicados, fixo=fixo)
    D_liq, R_liq = dg.liquidez(aplicados, snd, vm)
    if R_liq.mantido[R_liq.fator == dg.FATORES[1]].any():
        C, porte = cal.calibra_rodada(d, E, r, lgd, z, modo=MODO_QP['modo_qp'], valor_mercado=vm.to_dict()); xa = cal.aplica(d, E, r, lgd, z, C, porte); xa['na_estimacao'] = cal.na_estimacao(xa)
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

    p('\n== 0. Fontes da rodada ==')
    T_f = fontes.tabela(BASE); p(T_f[['fonte', 'status', 'data_dado', 'defasagem', 'unidade', 'tolerancia']].to_string(index=False))
    p('Em contingência ou falha: ' + ('; '.join(fontes.avisos(T_f)) or 'nenhuma'))

    p('\n== 1. Suporte de grupo (regra sobre o FRE) ==')
    p(f'Emissores com controlador no KMV: {len(G)}; ' + ', '.join(f'{k} {v}' for k, v in G.suporte.value_counts().items()))
    p(f'Companhias com KMV próprio que usam a curva de grupo: antes {int(((Es["regra também em listados"].suporte != "nenhum") & Es["regra também em listados"].cnpj.isin(E0.cnpj)).sum())}, '
      f'depois {int(((E.suporte != "nenhum") & E.cnpj.isin(E0.cnpj)).sum())} (só as de grupos.csv). "Antes" = linha "regra também em listados"; "depois" = "com suporte".')
    raiz = lambda v: v.astype(str).str.replace(r'\D', '', regex=True).str[:8]
    fora = set(raiz(ds['sem suporte'][ds['sem suporte'].cnpj_kmv.isna() & (ds['sem suporte'].cnpj_emissor.str.len() == 14)].cnpj_emissor))
    for k in ('só grupos.csv', 'regra também em listados', 'com suporte'):
        ganhou = fora & set(raiz(ds[k][ds[k].cnpj_kmv.notna()].cnpj_emissor))
        p(f'{k}: {len(ganhou)} dos {len(fora)} emissores de debêntures fora do KMV passam a ter curva ({int(raiz(ds[k].cnpj_emissor).isin(ganhou).sum())} papéis)')
    p('Efeito nas métricas da calibragem (PD implícita reestimada em cada variante, não incentivadas):')
    tab([dict(grupo=k, alpha=res[k, 'q'][0]['alpha'], beta=res[k, 'q'][0]['beta'], **cal.metricas(res[k, 'q'][1][res[k, 'q'][1].na_estimacao])) for k in Es])
    p('Na mesma amostra de papéis (os que já estavam na estimação sem suporte):')
    base_ids = set(res['sem suporte', 'q'][1].papel[res['sem suporte', 'q'][1].na_estimacao])
    tab([dict(grupo=k, **cal.metricas(res[k, 'q'][1][res[k, 'q'][1].papel.isin(base_ids)])) for k in Es])

    p('\n== 2. α, β, ℓ e métricas (não incentivadas) ==')
    p(f'modo_qp = {C["modo_qp"]}: α = {C["alpha"]:.4f}, β = {C["beta"]:.4f}' + (f' (congelados; calibragem de {C["spread_qp"]["data_estimacao"]})' if fixo else ' (reestimados no dia)')
      + '. A tabela abaixo e as seções 1 e 3 reestimam α e β no dia, como diagnóstico; ℓ da produção nas tabelas de ℓ.')
    linhas = []
    for f, nome in FORMAS:
        for k in ('sem suporte', 'com suporte'):
            C_, y = res[k, f]
            linhas.append(dict(forma=nome, grupo=k, alpha=C_['alpha'], beta=C_['beta'], kappa=C_['kappa'], limite=C_['no_limite'], **cal.metricas(y[y.na_estimacao])))
    tab(linhas)
    p('Incentivadas (mesmo Q, ℓ próprio):')
    inc = lambda y: y[y.incentivada.astype(bool) & ~y.em_default.astype(bool) & cal.amostra(y)]
    tab([dict(forma=nome, grupo=k, **cal.metricas(inc(res[k, f][1]))) for f, nome in FORMAS for k in ('sem suporte', 'com suporte')])
    for titulo, t_ in ((f'ℓ (bps, contínuo), {PD_IMPLICITA} com suporte, não incentivadas', C['l']), ('ℓ das incentivadas', C['l_incentivada'])):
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

    p('\n== 4. Sinal por emissor: resíduo médio (mercado − modelo, bps) e gap entre a PD implícita de mercado e a P do modelo (1 ano) ==')
    sinal = cal.sinal_emissor(xa, S[S['T'] == 1]); sinal.to_csv(os.path.join(HIST, f'sinal_emissor_{data}.csv'), index=False)
    ver_s = ['ticker', 'grau', 'papeis', 'residuo_medio_bps', 'pd1_p_pct', 'pd1_implicita_pct', 'gap_pd_pp']
    p(f'{len(sinal)} emissores; mercado acima do modelo em {int((sinal.residuo_medio_bps > 0).sum())}; PD implícita abaixo da P em {int((sinal.gap_pd_pp < 0).sum())}')
    p('10 maiores resíduos:'); tab(sinal.head(10)[ver_s]); p('10 menores:'); tab(sinal.tail(10)[ver_s])
    p('Spread do modelo com a PD implícita − com a P (bps) por grau, na estimação:')
    u = x[x.na_estimacao]
    p(u.groupby('grau').gap_pq_bps.agg(['size', 'median', 'mean']).reindex([g for g in rot if g in set(u.grau)]).round(3).to_string())

    p(f'\n== 5. Resíduos ({PD_IMPLICITA}, com suporte) ==')
    ver = ['papel', 'ticker', 'grau', 'suporte', 'indexador', 'duration_anos', 'spread_mercado_bps', 'l_bps', 'credito_bps', 'residuo_bps']
    p('10 mais baratos:'); tab(u.nlargest(10, 'residuo_bps')[ver]); p('10 mais ricos:'); tab(u.nsmallest(10, 'residuo_bps')[ver])
    reg = dg.regressao(xa); reg.to_csv(os.path.join(HIST, f'diagnostico_intra_emissor_{data}.csv'), index=False)
    p('Regressão intra-emissor do resíduo (bps):'); tab(reg)

    p('\n== 6. Estabilidade ==')
    serie, fora = est.roda(BASE, E, snd, r, lgd, z, log=p, porte=porte, fixo=fixo)
    serie.to_csv(os.path.join(HIST, 'estabilidade_spread.csv'), index=False); fora.to_csv(os.path.join(HIST, 'estabilidade_fora_amostra.csv'), index=False)
    p(serie.round(3).T.to_string(header=False))
    if len(fora): p('Fora da amostra (média por horizonte; "dentro" = calibrado no próprio dia):'); p(fora.groupby('h')[['rmse_log', 'rmse_log_dentro', 'rmse_bps', 'rmse_bps_dentro']].mean().assign(pares=fora.groupby('h').size()).round(3).to_string())

    p('\n== 7. Fator de liquidez/porte no ℓ ==')
    D_liq.to_csv(os.path.join(HIST, f'liquidez_{data}.csv'), index=False); tab(R_liq)
    p('Mantidos: ' + (', '.join(R_liq.fator[R_liq.mantido]) or 'nenhum (ℓ continua só por indexador e faixa de duration)'))
    if porte:
        p(f'No modelo final: ℓ = ℓ(indexador, faixa) × exp(γ·(ln E − média)), γ = {porte["gamma"]:.3f} (emissor sem valor de mercado: multiplicador 1). Métricas:')
        tab([dict(l='sem porte', **cal.metricas(xs[xs.na_estimacao])), dict(l='com porte', **cal.metricas(xa[xa.na_estimacao]))])
    else: p('Fator não mantido no modelo.')

    # ------------------------------------------------ carteira consolidada
    K = carteira.Curvas(E, Gs, rot, r, C['alpha'], C['beta']); cdi = juros.serie_cdi(BASE, data)
    ipca = juros.serie_ipca(BASE, data); dias = cons.insumos(BASE, snd, agenda, cdi, ipca); dia = dias.get(pd.Timestamp(data))
    deb = carteira.debentures(d, snd, agenda, K, C, curva, data, lgd, cdi, porte, ipca, dia['var_ipca'] if dia else None)
    cr = carteira.cri_cra(cri, K, C, curva, data, lgd, porte) if cri is not None else ([], [])
    emp = carteira.emprestimos(carteira_emp, K, curva, data, lgd, sintetica)
    I, F = carteira.consolida(deb, cr, emp, K, curva, data, fontes_flag=fontes.flag(fontes.tabela(BASE)))
    destino = HIST if sintetica else os.path.join(BASE, 'work')      # carteira real nunca vai para saida/historico
    I.to_parquet(os.path.join(destino, f'instrumentos_{data}.parquet'), index=False)
    F.to_parquet(os.path.join(destino, f'fluxos_instrumentos_{data}.parquet'), index=False)
    p(carteira.relatorio(I, rot))

    if dia is not None:
        try: consistencia_precos(p, tab, data, dia, dias, d, E, r, lgd, z, snd, agenda, agenda_hist, pagos, cri, N, set(I.id[I.tipo != 'empréstimo']), C, cdi, ipca, R, porte)
        except fontes.FonteDegradada as e: p(f'\nConsistência de preços pulada: {e}')
    p('\n== Curvas ==')
    p(f'PD implícita >= P: {100 * (S.cpd_q >= S.cpd_p_efetiva - 1e-12).mean():.3f}% das linhas; PD implícita crescente no prazo em todas as companhias: {bool(S.sort_values("T").groupby("cnpj").cpd_q.apply(lambda v: v.is_monotonic_increasing).all())}')

    final = cal.metricas(u)
    resumo = dict(data=data, fonte_curva=curva.fonte, flag_curva=curva.flag, fonte_debentures=fonte_deb, **C, metricas=final, porte=None if porte is None else dict(gamma=porte['gamma'], media_lnE=porte['media']), comparacao_kappa=dict(kappa=Ck['kappa'], erro_log=Ck['erro_log'], no_limite=Ck['no_limite']))
    with open(os.path.join(BASE, 'src', 'aplicacoes', 'calibragem_spread.json'), 'w', encoding='utf-8') as f: json.dump(resumo, f, ensure_ascii=False, indent=1)
    txt = '\n'.join(L)
    with open(os.path.join(HIST, f'curvas_credito_{data}_validacao.txt'), 'w', encoding='utf-8') as f: f.write(txt + '\n')
    print(txt)

if __name__ == '__main__':
    import argparse
    a = argparse.ArgumentParser(); a.add_argument('data', nargs='?')
    a.add_argument('--tratamento-default', choices=mc.TRATAMENTOS_DEFAULT, default=PARAMETROS['tratamento_default'])
    a.add_argument('--ordem-fontes-primarias', choices=mc.ORDENS_FONTES, default=PARAMETROS['ordem_fontes_primarias'])
    a.add_argument('--modo-qp', choices=cal.MODOS_QP, default=MODO_QP['modo_qp'])
    a = a.parse_args(); MODO_QP['modo_qp'] = a.modo_qp; PARAMETROS.update(tratamento_default=a.tratamento_default, ordem_fontes_primarias=a.ordem_fontes_primarias)
    main(a.data)
