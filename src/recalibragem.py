"""Recalibragem periódica com aprovação (governança de modelo). Nada muda a versão vigente sem promoção manual.
    python src/recalibragem.py candidata [--data AAAA-MM-DD] [--se-devida] [--nproc N]
    python src/recalibragem.py promove AAAA-MM-DD --componente {edf,escala,spread_qp} [--componente ...] --responsavel X --justificativa "..." [--contra-recomendacao]
    python src/recalibragem.py status
`candidata` reconstrói o painel (mesma lógica do run_painel.py), reestima a calibragem DD→EDF (edf.calibra), a escala de rating (migracao.py) e o α/β da PD implícita de mercado (spread_qp,
em janela do histórico ANBIMA) e grava tudo em saida/recalibragem/<data>/,
com relatorio.json e relatorio.xlsx (vigente × candidata e recomendação MANTER | TROCAR | INVESTIGAR, limiares em src/recalibragem_politica.csv). `promove` copia os candidatos dos
componentes escolhidos (EDF e escala só juntas) para src/ e saida/historico/ e registra a trilha em src/recalibragens_log.csv.
Componentes: cada um (COMPONENTES) diz que arquivos gera, para onde vão na promoção, como é gerado, sua sanidade e a que bloco de avaliação (BLOCOS) pertence. Um componente novo
é uma entrada em cada dicionário. Um componente sem insumos (`disponivel`) fica fora da candidata."""
import argparse, dataclasses, datetime as dt, glob, hashlib, json, os, re, shutil, sys
import numpy as np, pandas as pd
from scipy.stats import beta, binomtest

SRC = os.path.dirname(os.path.abspath(__file__))
if SRC not in sys.path: sys.path.insert(0, SRC)
import edf, matrizes as mz, migracao as mg, versao_edf
from aplicacoes import calibra_spread as cs

COLUNAS_LOG = ['data_candidata', 'data_promocao', 'componente', 'responsavel', 'justificativa', 'recomendacao_do_relatorio', 'contra_recomendacao', 'hash_arquivos', 'versao_anterior']
APELIDOS = {'edf': 'edf', 'escala': 'escala_rating', 'escala_rating': 'escala_rating', 'spread_qp': 'spread_qp'}      # nome na linha de comando -> componente
JUNTOS = ('edf', 'escala_rating')      # a PD por rating é calibrada sobre a EDF que gera os ratings
AVISO_JUNTOS = 'EDF e escala são promovidas juntas'
MARCOS = ((1, 15), (4, 15), (7, 15), (10, 15))      # a primeira rodada depois de cada um gera a candidata

class Ambiente:
    """Caminhos do repositório (os testes apontam para uma cópia sintética)."""
    def __init__(self, base=os.path.dirname(SRC)):
        self.base = base; self.src = os.path.join(base, 'src'); self.hist = os.path.join(base, 'saida', 'historico'); self.saida = os.path.join(base, 'saida', 'recalibragem')
        self.work = os.path.join(base, 'work'); self.log = os.path.join(self.src, 'recalibragens_log.csv')

def politica(amb):
    f = os.path.join(amb.src, 'recalibragem_politica.csv'); f = f if os.path.exists(f) else os.path.join(SRC, 'recalibragem_politica.csv')
    return {r.parametro: float(r.valor) for r in pd.read_csv(f).itertuples()}

def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()[:16] if os.path.exists(path) else ''

def candidatas(amb):
    return sorted(d for d in (os.path.basename(p) for p in glob.glob(os.path.join(amb.saida, '*'))) if re.fullmatch(r'\d{4}-\d{2}-\d{2}', d) and os.path.exists(os.path.join(amb.saida, d, 'relatorio.json')))

def marco_anterior(data):
    """Último marco trimestral (15/01, 15/04, 15/07, 15/10) estritamente anterior a `data`."""
    d = dt.date.fromisoformat(data); return max(m for a in (d.year - 1, d.year) for m in (dt.date(a, mm, dd) for mm, dd in MARCOS) if m < d).isoformat()

def devida(amb, data):
    m = marco_anterior(data); return not any(c > m for c in candidatas(amb))

# ------------------------------------------------------------------ construção do painel
def constroi_painel(amb, data, pasta_tmp, nproc=1):
    """A lógica do run_painel.py sem gravar em saida/historico: devolve (painel com default_12m, escores do painel, defaults, data-base dos eventos). Os trimestres vão até o último fim de
    trimestre <= data; o cache de preços só é incrementado quando não alcança esse trimestre."""
    import kmv_painel as kp
    rodadas = [re.search(r'(\d{4}-\d{2}-\d{2})', os.path.basename(f)).group(1) for f in glob.glob(os.path.join(amb.hist, 'resultado_????-??-??.csv'))]
    data_base = max(d for d in rodadas if d <= data)
    fim = (pd.Timestamp(data) + pd.offsets.QuarterEnd(0))
    if fim > pd.Timestamp(data): fim -= pd.offsets.QuarterEnd(1)
    fim = str(fim.date()); kp.ULTIMO_T = fim; datas = kp.datas_trimestrais(fim=fim)
    pasta = os.path.join(amb.base, 'raw', 'precos_hist'); ib = os.path.join(pasta, '_BVSP.parquet')
    velho = not os.path.exists(ib) or pd.read_parquet(ib, columns=['date']).date.max() < pd.Timestamp(fim)
    ate = (pd.Timestamp(fim) + pd.Timedelta(days=5)).strftime('%Y-%m-%d')
    if velho: kp.baixa_indice(pasta, ate)
    kp.baixa_precos_hist(kp.carrega_universo(amb.base), pasta, ate, atualiza=velho)
    shutil.rmtree(pasta_tmp, ignore_errors=True)
    P0 = kp.roda_painel(amb.base, datas, pasta_tmp, nproc=nproc)
    ev = os.path.join(amb.hist, 'eventos_credito.csv'); D = mz.defaults_eventos(ev); D = D[D.data <= pd.Timestamp(data_base)]
    EP = kp.episodios_abertos(ev); P, _ = kp.monta_amostra(P0, D, EP[EP.data <= pd.Timestamp(data_base)], data_base)
    return P, pd.read_parquet(os.path.join(amb.hist, 'escores_painel.parquet')), D, data_base

# ------------------------------------------------------------------ componentes
def gera_edf(ctx):
    J, T = edf.calibra(ctx['P'], ctx['E'], data_estimacao=ctx['data']); d = ctx['dir']
    json.dump(J, open(os.path.join(d, 'edf_calibragem.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    for nome, chave in (('curva', 'curva'), ('isotonica', 'isotonica'), ('decis_A', 'decis_teste_A'), ('decis_B', 'decis_teste_B')): T[chave].to_csv(os.path.join(d, f'edf_calibragem_{nome}.csv'), index=False)
    open(os.path.join(d, 'edf_calibragem.txt'), 'w', encoding='utf-8').write(edf.relatorio(J, T) + '\n')
    ctx['P'].to_parquet(os.path.join(d, 'kmv_painel.parquet'), index=False); ctx['J'] = J

def gera_escala(ctx):
    d = ctx['dir']; destino = os.path.join(d, 'escala_mestra.csv'); vig = os.path.join(ctx['amb'].src, 'escala_mestra.csv')
    R = mg.migracao(ctx['P'], ctx['D'], escala=mg.carrega_escala(vig), cal=ctx['J'])
    shutil.copyfile(vig, destino); mg.grava_escala(R, destino); mg.grava(R, d)

def sanidade_edf(pasta, pol):
    J = json.load(open(os.path.join(pasta, 'edf_calibragem.json'), encoding='utf-8')); a = J['modelos']['A']['auc']
    return [] if a >= pol['auc_minima'] else [f'AUC da candidata {a:.3f} abaixo de {pol["auc_minima"]:.2f}']

def insumos_spread(amb, data):
    """Insumos da reestimativa de α e β: debêntures de cada dia do histórico ANBIMA (últimos spread_janela_dias até `data`), com os emissores da última rodada até `data` fixos (como na
    estabilidade). None sem α/β vigentes, histórico ou rodada."""
    from aplicacoes import curvas as cv, debentures as db, historico
    vig = os.path.join(amb.src, VIGENTE_QP)
    if not os.path.exists(vig): return None
    H = historico.carrega(amb.base); ds = sorted(d for d in H if d <= pd.Timestamp(data))[-int(politica(amb)['spread_janela_dias']):]
    rodadas = sorted(d for d in (re.search(r'(\d{4}-\d{2}-\d{2})', os.path.basename(f)).group(1) for f in glob.glob(os.path.join(amb.hist, 'resultado_????-??-??.csv')))
                     if d <= data and all(os.path.exists(os.path.join(amb.hist, f'{n}_{d}.{e}')) for n, e in (('params', 'json'), ('grupos', 'csv'))))
    if not ds or not rodadas: return None
    base = rodadas[-1]
    R = pd.read_csv(os.path.join(amb.hist, f'resultado_{base}.csv'), dtype={'cnpj': str}); r = json.load(open(os.path.join(amb.hist, f'params_{base}.json'), encoding='utf-8'))['r_continuo']
    E = cv.efetivos(cv.emissores(R, base, os.path.join(amb.hist, 'eventos_credito.csv')), pd.read_csv(os.path.join(amb.hist, f'grupos_{base}.csv'), dtype=str))
    snd = db.baixa_dados(amb.base, base)[1]; Gs, rot = cv.gerador_do_painel(amb.base)
    porte = None; f = os.path.join(amb.src, 'aplicacoes', 'calibragem_spread.json')
    if os.path.exists(f):
        p = json.load(open(f, encoding='utf-8')).get('porte')
        if p: porte = dict(gamma=p['gamma'], media=p['media_lnE'], lnE={c: float(np.log(v)) for c, v in pd.Series(R.E.values, index=R.cnpj).dropna().groupby(level=0).first().items() if v > 0})
    return dict(dias={d: db.monta(H[d][0], snd, H[d][1], E) for d in ds}, E=E, r=r, lgd=cv.carrega_lgd(), z=cv.z_efetiva(Gs, rot), porte=porte, data_emissores=base)

def gera_spread(ctx):
    """Reestima α e β (pooled, ℓ por dia) na janela e nas três subjanelas; grava o candidato a spread_qp_vigente.json."""
    I = ctx['spread']; pol = ctx['pol']; V = cs.le_vigente(os.path.join(ctx['amb'].src, VIGENTE_QP))
    bases = cs.bases_dos_dias(I['dias'], I['E'], I['r'], I['lgd'], I['z'], I.get('porte')); ds = sorted(bases)
    v = (V['alpha'], V['beta']); c = cs.estima_pooled(bases, [v, (v[0] - 0.5, v[1]), (v[0] + 0.5, v[1]), (-1.5, 0.6), (0.0, 1.0)])
    n = int(pol['spread_subjanela_dias']); subs = []
    if len(ds) >= 3 * n:
        for i in range(3):
            trecho = ds[len(ds) - (3 - i) * n:len(ds) - (2 - i) * n]; b = {d: bases[d] for d in trecho}
            a, bt = cs.estima_pooled(b, [c, v]); m = sum(len(x) for x, _ in b.values())
            subs.append(dict(subjanela=i + 1, inicio=f'{trecho[0]:%Y-%m-%d}', fim=f'{trecho[-1]:%Y-%m-%d}', dias=len(trecho), alpha=a, beta=bt, erro_log=float(np.sqrt(cs.sse_pooled(b, a, bt) / m))))
    papeis = pd.concat([x for x, _ in bases.values()])
    J = dict(data_estimacao=ctx['data'], periodo=[f'{ds[0]:%Y-%m-%d}', f'{ds[-1]:%Y-%m-%d}'], alpha=c[0], beta=c[1],
             origem=f'recalibragem.py candidata: {len(ds)} dias úteis do histórico ANBIMA, pooled', erro_log=float(np.sqrt(cs.sse_pooled(bases, *c) / len(papeis))),
             n_papeis=int(len(papeis)), n_emissores=int(papeis.cnpj_kmv.nunique()), dias=len(ds))
    json.dump(J, open(os.path.join(ctx['dir'], 'spread_qp_vigente.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    ctx['qp'] = dict(vigente=V, candidata=J, bases=bases, subjanelas=pd.DataFrame(subs, columns=['subjanela', 'inicio', 'fim', 'dias', 'alpha', 'beta', 'erro_log']))

def sanidade_spread(pasta, pol):
    J = json.load(open(os.path.join(pasta, 'spread_qp_vigente.json'), encoding='utf-8')); a, b = J['alpha'], J['beta']
    if not (np.isfinite(a) and np.isfinite(b) and b > 0): return [f'α = {a}, β = {b}: β precisa ser positivo']
    return [f'α = {a:.3f}, β = {b:.3f} no limite da busca'] if cs.no_limite_qp(a, b) else []

def monotonica(x): return bool(np.all(np.diff(np.asarray(x, dtype=float)) > 0))

def sanidade_escala(pasta, pol):
    e = pd.read_csv(os.path.join(pasta, 'escala_mestra.csv'))
    return [f'{c} por rating não é estritamente crescente: {[float(v) for v in e[c]]}' for c in ('pd_grau', 'pd_grau_suav') if not monotonica(e[c])]

_HIST = lambda n: [('hist', n)]
VIGENTE_QP = 'aplicacoes/spread_qp_vigente.json'
COMPONENTES = {
    'edf': dict(bloco='pd', gera=gera_edf, sanidade=sanidade_edf, principal='edf_calibragem.json',
                arquivos={'edf_calibragem.json': [('src', 'edf_calibragem.json'), ('hist', 'edf_calibragem.json')],
                          **{n: _HIST(n) for n in ('edf_calibragem.txt', 'edf_calibragem_curva.csv', 'edf_calibragem_isotonica.csv', 'edf_calibragem_decis_A.csv', 'edf_calibragem_decis_B.csv', 'kmv_painel.parquet')}}),
    'escala_rating': dict(bloco='pd', gera=gera_escala, sanidade=sanidade_escala, principal='escala_mestra.csv',
                          arquivos={'escala_mestra.csv': [('src', 'escala_mestra.csv')],
                                    **{n: _HIST(n) for n in ('migracao_edf_cohort.csv', 'migracao_edf_hazard.csv', 'migracao_edf_suav_cohort.csv', 'migracao_edf_suav_hazard.csv',
                                                             'pd_acumulada_migracao.csv', 'migracao_edf_comparacao.csv')}}),
    'spread_qp': dict(bloco='spread', gera=gera_spread, sanidade=sanidade_spread, principal=VIGENTE_QP, disponivel=lambda ctx: ctx['spread'] is not None,
                      arquivos={'spread_qp_vigente.json': [('src', VIGENTE_QP)]}),
}

# ------------------------------------------------------------------ estatísticas
def jeffreys(k, n, nivel=0.95):
    """Intervalo de Jeffreys (quantis da Beta(k+½, n−k+½); limite 0 em k = 0 e 1 em k = n)."""
    a = (1 - nivel) / 2
    return (0.0 if k == 0 else float(beta.ppf(a, k + 0.5, n - k + 0.5))), (1.0 if k == n else float(beta.ppf(1 - a, k + 0.5, n - k + 0.5)))

def log_loss(y, p):
    y = np.asarray(y, float); p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12); return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))

def teste_calibragem(y, p, grau, pd_grau, nivel):
    """Binomial por rating (PD do rating × taxa observada) e total (EDF média × taxa): reprova a PD fora do intervalo de Jeffreys. pd_grau: Série rating -> PD."""
    X = pd.DataFrame(dict(y=np.asarray(y, float), p=np.asarray(p, float), grau=np.asarray(grau)))
    linhas = [(g, x, float(pd_grau[g])) for g, x in X.groupby('grau')] + ([('total', X, float(X.p.mean()))] if len(X) else [])
    out = []
    for g, x, prev in linhas:
        k, n = int(x.y.sum()), len(x); lo, hi = jeffreys(k, n, nivel)
        out.append(dict(grau=g, n=n, defaults=k, PD=prev, taxa_observada=k / n, jeffreys_inf=lo, jeffreys_sup=hi, p_binomial=float(binomtest(k, n, min(max(prev, 0.0), 1.0)).pvalue), passou=bool(lo <= prev <= hi)))
    return pd.DataFrame(out, columns=['grau', 'n', 'defaults', 'PD', 'taxa_observada', 'jeffreys_inf', 'jeffreys_sup', 'p_binomial', 'passou'])

def psi(dev, atual, n=10):
    """Population stability index com as faixas nos decis da amostra de desenvolvimento; None sem observações."""
    dev = np.asarray(dev, float); atual = np.asarray(atual, float)
    if not len(dev) or not len(atual): return None
    cortes = np.unique(np.quantile(dev, np.linspace(0, 1, n + 1))[1:-1])
    f = lambda x: np.clip(np.bincount(np.searchsorted(cortes, x), minlength=len(cortes) + 1) / len(x), 1e-4, None)
    a, b = f(dev), f(atual); return float(np.sum((b - a) * np.log(b / a)))

def decide(crit, pol):
    """Regra de recomendação. crit: vigente_falha, candidata_falha, melhora, significativa, material (bool) e defaults_novos (int). Retorna (MANTER | TROCAR | INVESTIGAR, motivo)."""
    n, minimo = crit['defaults_novos'], int(pol['defaults_novos_minimo'])
    if n < minimo: return 'MANTER', f'{n} defaults novos desde a última calibragem, abaixo do mínimo de {minimo}'
    if crit['vigente_falha'] and crit['candidata_falha']: return 'INVESTIGAR', 'vigente e candidata falham nos testes da janela fora da amostra'
    if crit['vigente_falha'] and not crit['candidata_falha'] and crit['melhora']: return 'TROCAR', 'a vigente falha, a candidata passa e melhora fora do tempo'
    if crit['significativa'] and crit['material'] and crit['melhora']: return 'TROCAR', 'mudança significativa e material, e a candidata melhora fora do tempo'
    return 'MANTER', 'não há falha da vigente superada pela candidata nem mudança significativa e material com melhora fora do tempo'

# ------------------------------------------------------------------ avaliação do bloco de PD (EDF + rating)
def _eds(cal, dd): return edf.prob(cal['modelos']['A'], pd.DataFrame(dict(DD=np.asarray(dd, float), zem=np.nan)))

def ultima_rodada(amb, data):
    """(data, DataFrame cnpj, DD) das companhias analisadas na última rodada até `data`; (None, None) sem rodada."""
    ds = sorted(d for d in (re.search(r'(\d{4}-\d{2}-\d{2})', os.path.basename(f)).group(1) for f in glob.glob(os.path.join(amb.hist, 'resultado_????-??-??.csv'))) if d <= data)
    if not ds: return None, None
    R = pd.read_csv(os.path.join(amb.hist, f'resultado_{ds[-1]}.csv'), dtype={'cnpj': str}); return ds[-1], R[(R.status == 'analisada') & R.DD.notna()][['cnpj', 'DD']]

def provisao_simulada(amb, data, calibragens, painel):
    """Provisão total da carteira simulada sob cada calibragem. A carteira é sorteada uma vez (com a primeira); só a PD de mercado muda: EDF pelo DD da rodada, do painel e das observações
    mensais, com hazard constante (as curvas de crédito gravadas dependem da calibragem vigente e ficam fora dos dois lados)."""
    from provisao import ecl, layout, pd as pdm, simulada
    B0 = pdm.carrega_base(amb.hist, data); P = ecl.carrega_params(); dr, R = ultima_rodada(amb, data)
    dd = R.assign(cnpj=pdm.cnpj14(R.cnpj).values).drop_duplicates('cnpj').set_index('cnpj').DD.reindex(B0.edf.index)
    def serie(X, cal): return pd.DataFrame(dict(cnpj=pdm.cnpj14(X.cnpj).values, data=pd.to_datetime(X.data).values.astype('datetime64[ns]'), EDF=_eds(cal, X.DD))).drop_duplicates(['cnpj', 'data']).sort_values('data').reset_index(drop=True)
    fm = os.path.join(amb.hist, versao_edf.arquivo(pdm.ARQUIVO_MENSAL, versao_edf.de(R))); M = pd.read_parquet(fm)[['cnpj', 'data', 'DD']] if os.path.exists(fm) else pd.DataFrame(columns=['cnpj', 'data', 'DD'])
    ant = []
    for f in glob.glob(os.path.join(amb.hist, 'resultado_????-??-??.csv')):
        d = pd.Timestamp(re.search(r'(\d{4}-\d{2}-\d{2})', os.path.basename(f)).group(1))
        if d <= pd.Timestamp(B0.data) - pd.Timedelta(days=7):
            A = pd.read_csv(f, dtype={'cnpj': str})
            if versao_edf.de(A) == versao_edf.de(R): ant.append(A[(A.status == 'analisada') & A.DD.notna()][['cnpj', 'DD']].assign(data=d))
    antigas = [a for a in ant if a.data.iloc[0] <= pd.Timestamp(B0.data) - pd.Timedelta(days=25)]
    M = pd.concat([x for x in [M] + antigas if len(x)], ignore_index=True) if len(M) or antigas else M
    M = M[pd.to_datetime(M.data) < pd.Timestamp(B0.data)]; semana = max(ant, key=lambda a: a.data.iloc[0]) if ant else None
    Pp = painel[(painel.status == 'analisada') & painel.DD.notna()]
    ops, out = None, []
    for cal in calibragens:
        e = pd.Series(_eds(cal, dd), index=B0.edf.index)
        e_ant = pd.Series(_eds(cal, semana.DD), index=pdm.cnpj14(semana.cnpj).values) if semana is not None else B0.edf_ant
        B = dataclasses.replace(B0, edf=e, grau=pd.Series(mg.edf_para_grau(e.values, mg.carrega_escala(os.path.join(amb.src, 'escala_mestra.csv'))), index=e.index),
                                curvas={}, edf_ant=e_ant[~e_ant.index.duplicated()], painel=serie(Pp, cal), mensal=serie(M, cal) if len(M) else pdm.Base().mensal)
        if ops is None: ops, _ = layout.valida(simulada.gera(B), B.data)
        out.append(float(ecl.calcula(ops, B, P).provisao.sum()))
    return out

def avalia_pd(ctx):
    """Indicadores, tabelas e critérios vigente × candidata do bloco de PD. Retorna dict(resumo, tabelas, criterios, recomendacao, motivo)."""
    amb, pol, d, data = ctx['amb'], ctx['pol'], ctx['dir'], ctx['data']
    Jv = json.load(open(os.path.join(amb.src, 'edf_calibragem.json'), encoding='utf-8')); Jc = ctx['J']; cals = dict(vigente=Jv, candidata=Jc)
    escalas = dict(vigente=mg.carrega_escala(os.path.join(amb.src, 'escala_mestra.csv')), candidata=mg.carrega_escala(os.path.join(d, 'escala_mestra.csv')))
    PDg = {k: e.set_index('grau').pd_grau for k, e in escalas.items()}
    P = ctx['P']; A = edf.amostra(P, ctx['E']); fim_v = pd.Timestamp(Jv['periodo'][1])
    W = A[A.data > fim_v]; lado = {}
    for k in cals:
        p = _eds(cals[k], W.DD); g = mg.edf_para_grau(p, escalas[k]); y = W.y.values
        T = teste_calibragem(y, p, g, PDg[k], pol['jeffreys_nivel'])
        auc = mz.auc(y.astype(bool), p) if len(W) else float('nan')
        lado[k] = dict(T=T, auc=auc, brier=edf.brier(y, p) if len(W) else float('nan'))
    # "melhora fora do tempo": holdout dos últimos N trimestres completos (com rótulo) do painel; a candidata de teste é estimada só com o que vem antes
    trimestres = np.sort(A.data.unique())[-int(pol['holdout_trimestres']):]; h0, h1 = pd.Timestamp(trimestres[0]), pd.Timestamp(trimestres[-1])
    H = A[A.data >= h0]; Jt, _ = edf.calibra(P[pd.to_datetime(P.data) < h0], ctx['E'], data_estimacao=data)
    ho = {}
    for k, cal in (('vigente', Jv), ('teste', Jt)):
        p = _eds(cal, H.DD); ho[k] = dict(brier=edf.brier(H.y.values, p), log_loss=log_loss(H.y.values, p), edf_media=float(np.mean(p)),
                                     p_binomial=float(binomtest(int(H.y.sum()), len(H), float(np.mean(p))).pvalue))
    favorece = bool(fim_v >= h0)      # a vigente foi treinada em parte do holdout: para ela a avaliação não é fora do tempo
    periodo_ho = f'{h0:%Y-%m-%d} a {h1:%Y-%m-%d}'
    # defaults que entram nos rótulos da candidata e não entravam nos da vigente
    fim_c = pd.Timestamp(Jc['periodo'][1]); D = ctx['D']; cob_v, cob_c = fim_v + pd.DateOffset(months=12), fim_c + pd.DateOffset(months=12)
    novos = D[(D.data > cob_v) & (D.data <= cob_c) & D.cnpj.isin(P[P.status == 'analisada'].cnpj)]
    # estabilidade: DD posterior ao fim do painel vigente (não precisa de rótulo) contra a amostra de desenvolvimento
    fv = os.path.join(amb.hist, versao_edf.arquivo('kmv_painel.parquet')); Pv = pd.read_parquet(fv) if os.path.exists(fv) else P
    dev = Pv[(Pv.status == 'analisada') & Pv.DD.notna() & (pd.to_datetime(Pv.data) <= fim_v)].DD
    post = P[(P.status == 'analisada') & P.DD.notna() & (pd.to_datetime(P.data) > fim_v)].DD
    ps = psi(dev, post)
    # última rodada: migração de rating, EDF mediana
    dr, R = ultima_rodada(amb, data); mud = d_med = med_v = med_c = None; matriz = pd.DataFrame(); n_mud = n_cia = 0
    if R is not None and len(R):
        ev, ec = _eds(Jv, R.DD), _eds(Jc, R.DD); gv, gc = mg.edf_para_grau(ev, escalas['vigente']), mg.edf_para_grau(ec, escalas['candidata'])
        n_cia, n_mud = len(R), int((gv != gc).sum()); mud = n_mud / n_cia; med_v, med_c = float(np.median(ev)), float(np.median(ec)); d_med = med_c / med_v - 1
        matriz = pd.crosstab(pd.Series(gv, name='vigente'), pd.Series(gc, name='candidata')).reset_index()
    prov = [None, None]; aviso_prov = ''
    if dr is not None:
        try: prov = provisao_simulada(amb, data, [Jv, Jc], Pv)
        except Exception as ex: aviso_prov = f'provisão simulada não calculada: {repr(ex)[:160]}'
    d_prov = prov[1] / prov[0] - 1 if prov[0] else None
    # critérios
    C = []
    def crit(nome, valor, limiar, ok, texto=None):
        C.append(dict(criterio=nome, valor=None if valor is None or (isinstance(valor, float) and np.isnan(valor)) else valor, limiar=limiar,
                      resultado=texto or ('sem dados' if ok is None else 'passou' if ok else 'falhou')))
        return ok
    ref_auc = Jv['modelos']['A']['auc']; falha = {}
    for k in cals:
        T = lado[k]['T']; tot = T[T.grau == 'total']; rep = int((~T[T.grau != 'total'].passou.astype(bool)).sum())
        c1 = crit(f'{k}: calibragem total (binomial, Jeffreys)', None if tot.empty else float(tot.taxa_observada.iloc[0]), 'sem dados' if tot.empty else f'PD {tot.PD.iloc[0]:.4f} em [{tot.jeffreys_inf.iloc[0]:.4f}; {tot.jeffreys_sup.iloc[0]:.4f}]',
                  None if tot.empty else bool(tot.passou.iloc[0]))
        c2 = crit(f'{k}: ratings reprovados (binomial, Jeffreys)', None if tot.empty else rep, f'<= {int(pol["graus_reprovados_maximo"])}', None if tot.empty else rep <= pol['graus_reprovados_maximo'])
        c3 = None
        if k == 'vigente':      # adequação da vigente; a AUC não compara versões (com o DD como única variável, as duas ordenam igual)
            a = lado[k]['auc']; piso = max(pol['auc_minima'], ref_auc - pol['auc_queda_maxima'])
            c3 = crit(f'{k}: AUC na janela', a, f'>= {pol["auc_minima"]:.2f} e queda <= {pol["auc_queda_maxima"]:.2f} contra {ref_auc:.3f} (>= {piso:.3f})', None if np.isnan(a) else bool(a >= piso))
        falha[k] = any(x is False for x in (c1, c2, c3))
    crit('PSI do DD (janela × desenvolvimento) [informativo]', ps, f'atenção > {pol["psi_atencao"]:.2f}; relevante > {pol["psi_critico"]:.2f}', None,
         'sem dados' if ps is None else 'falhou' if ps > pol['psi_critico'] else 'atenção' if ps > pol['psi_atencao'] else 'passou')
    nota = f'no holdout {periodo_ho}' + ('; comparação favorece a vigente' if favorece else '')
    menor = []
    for c, n in (('brier', 'Brier'), ('log_loss', 'log-loss')):
        dif = ho['teste'][c] - ho['vigente'][c]; menor.append(bool(dif < 0)); crit(f'holdout: Δ {n} (candidata de teste − vigente)', dif, f'< 0 {nota}', menor[-1])
    melhora = all(menor)
    crit('candidata melhora fora do tempo (Brier e log-loss menores)', None, f'as duas diferenças < 0 {nota}', melhora, 'sim' if melhora else 'não')
    mA, mc = Jv['modelos']['A'], Jc['modelos']['A']; wald = abs(mc['coef'][1] - mA['coef'][1]) / mA['erro_padrao'][1]
    signif = bool(wald > pol['wald_b_critico']); crit('mudança significativa: |Δb|/EP', float(wald), f'> {pol["wald_b_critico"]:.2f}', signif, 'sim' if signif else 'não')
    mats = []
    for nome, v, lim in (('materialidade: companhias que mudam de rating', mud, pol['materialidade_mudanca_rating']), ('materialidade: Δ relativo da EDF mediana', d_med, pol['materialidade_edf_mediana']),
                         ('materialidade: Δ provisão da base simulada', d_prov, pol['materialidade_provisao'])):
        m = None if v is None else bool(abs(v) > lim); mats.append(bool(m)); crit(nome, v, f'|valor| > {lim:.0%}', m, 'sem dados' if m is None else 'sim' if m else 'não')
    n_novos = len(novos); crit('defaults novos desde a última calibragem', n_novos, f'>= {int(pol["defaults_novos_minimo"])}', n_novos >= pol['defaults_novos_minimo'])
    rec, motivo = decide(dict(vigente_falha=falha['vigente'], candidata_falha=falha['candidata'], melhora=bool(melhora), significativa=signif, material=any(mats), defaults_novos=n_novos), pol)
    # tabelas vigente × candidata
    L = []
    def linha(nome, f):
        L.append(dict(indicador=nome, vigente=f('vigente', cals['vigente']), candidata=f('candidata', cals['candidata'])))
    linha('data da estimação', lambda k, J: J['data_estimacao'])
    linha('período do painel', lambda k, J: f'{J["periodo"][0]} a {J["periodo"][1]}')
    for c, n in (('n', 'observações'), ('defaults', 'observações com default em 12 meses'), ('companhias', 'companhias'), ('companhias_default', 'companhias com default')): linha(n, lambda k, J, c=c: J[c])
    for i, n in ((0, 'a'), (1, 'b')):
        linha(n, lambda k, J, i=i: J['modelos']['A']['coef'][i]); linha(f'erro-padrão de {n}', lambda k, J, i=i: J['modelos']['A']['erro_padrao'][i])
    linha('AUC dentro do tempo', lambda k, J: J['modelos']['A']['auc']); linha('Brier dentro do tempo', lambda k, J: J['modelos']['A']['brier'])
    linha('AUC fora do tempo (treino até 2019)', lambda k, J: J['fora_do_tempo']['A']['auc']); linha('Brier fora do tempo (treino até 2019)', lambda k, J: J['fora_do_tempo']['A']['brier'])
    linha('observações na janela posterior ao painel vigente', lambda k, J: len(W))
    linha('AUC na janela', lambda k, J: None if np.isnan(lado[k]['auc']) else lado[k]['auc']); linha('Brier na janela', lambda k, J: None if np.isnan(lado[k]['brier']) else lado[k]['brier'])
    linha('holdout (últimos trimestres completos)', lambda k, J: periodo_ho)
    linha('observações e defaults no holdout', lambda k, J: f'{len(H)} e {int(H.y.sum())}')
    linha('observações no treino da versão avaliada no holdout', lambda k, J: J['n'] if k == 'vigente' else Jt['n'])
    for c, n in (('brier', 'Brier no holdout'), ('log_loss', 'log-loss no holdout'), ('edf_media', 'EDF média no holdout'), ('p_binomial', 'p-valor binomial (EDF média × taxa observada)')):
        linha(f'{n} (vigente × candidata de teste)', lambda k, J, c=c: ho['vigente' if k == 'vigente' else 'teste'][c])
    linha('taxa observada de default no holdout', lambda k, J: float(H.y.mean()))
    linha('comparação no holdout', lambda k, J: ('comparação favorece a vigente' if favorece else 'fora da amostra') if k == 'vigente' else 'fora da amostra')
    linha(f'EDF mediana (rodada {dr})', lambda k, J: med_v if k == 'vigente' else med_c)
    linha('provisão da base simulada (R$)', lambda k, J: prov[0] if k == 'vigente' else prov[1])
    linha('PD por rating estritamente crescente', lambda k, J: 'sim' if monotonica(PDg[k]) else 'NÃO')
    decis = pd.concat([edf.decis(A.y, _eds(cals[k], A.DD)).assign(versao=k, amostra='painel da candidata') for k in cals] +
                      ([edf.decis(W.y, _eds(cals[k], W.DD)).assign(versao=k, amostra='janela posterior') for k in cals] if len(W) >= 10 else []), ignore_index=True)
    ev_, ec_ = escalas['vigente'].set_index('grau'), escalas['candidata'].set_index('grau')
    graus = pd.DataFrame(dict(grau=ev_.index, pd_vigente=ev_.pd_grau.values, pd_candidata=ec_.pd_grau.reindex(ev_.index).values, pd_suav_vigente=ev_.pd_grau_suav.values,
                              pd_suav_candidata=ec_.pd_grau_suav.reindex(ev_.index).values))
    binom = pd.concat([lado[k]['T'].assign(versao=k) for k in cals], ignore_index=True)
    avisos = ['A candidata final usa a janela posterior na estimação (desempenho dentro da amostra); o critério "melhora fora do tempo" usa uma candidata de teste estimada antes do holdout.',
              'Os rótulos de 12 meses dos últimos trimestres de treino alcançam o holdout.',
              'O binomial supõe observações independentes; trimestres da mesma companhia com janelas sobrepostas não são, e o teste reprova com mais facilidade do que o nível indica.',
              'A provisão simulada usa hazard constante na EDF (sem as curvas de crédito gravadas) nos dois lados: mede o efeito da calibragem DD→EDF, não o da matriz de migração.'] + ([aviso_prov] if aviso_prov else [])
    if favorece: avisos.insert(0, f'Comparação favorece a vigente: o treino dela vai até {fim_v:%Y-%m-%d} e cobre parte do holdout ({periodo_ho}); o critério só passa se a candidata de teste vencer mesmo assim.')
    return dict(resumo=pd.DataFrame(L), criterios=pd.DataFrame(C), recomendacao=rec, motivo=motivo, avisos=avisos,
                tabelas=dict(PD_por_rating=graus, Decis=decis, Migracao_rating=matriz, Binomial=binom),
                extras=dict(companhias_ultima_rodada=n_cia, companhias_mudam_rating=n_mud, defaults_novos=n_novos, psi=ps, data_ultima_rodada=dr, holdout=[f'{h0:%Y-%m-%d}', f'{h1:%Y-%m-%d}'], favorece_vigente=favorece))

def decide_spread(melhora, estavel, pol):
    """TROCAR só com redução suficiente do erro e α, β estáveis. melhora: redução relativa do erro do log; estavel: True, False ou None (sem as três subjanelas)."""
    m = pol['spread_melhora_erro_minima']
    if melhora < m - 1e-12: return 'MANTER', f'o erro do log da candidata é {melhora:.1%} menor que o da vigente, abaixo do mínimo de {m:.0%}'
    if estavel: return 'TROCAR', f'erro do log {melhora:.1%} menor e α, β estáveis nas três subjanelas'
    return 'INVESTIGAR', f'erro do log {melhora:.1%} menor, mas ' + ('não há histórico para as três subjanelas' if estavel is None else 'α ou β instáveis entre as subjanelas')

def avalia_spread(ctx):
    """Vigente × candidata de α e β na janela: ℓ reestimado em cada dia nas duas, como na rodada diária."""
    pol, Q, I = ctx['pol'], ctx['qp'], ctx['spread']; V, J, bases, S = Q['vigente'], Q['candidata'], Q['bases'], Q['subjanelas']
    lado = {}; por_dia = {}
    for k, q in (('vigente', (V['alpha'], V['beta'])), ('candidata', (J['alpha'], J['beta']))):
        X = []; sse = n = 0
        for d, (x, _) in bases.items():
            C = cs.estima(x, I['E'], I['r'], I['lgd'], I['z'], porte=I.get('porte'), fixo=q); X.append(cs.aplica(x, I['E'], I['r'], I['lgd'], I['z'], C, I.get('porte')))
            sse += C['erro_log'] ** 2 * C['n_papeis']; n += C['n_papeis']; por_dia.setdefault(d, dict(data=f'{d:%Y-%m-%d}', n=C['n_papeis']))[f'erro_log_{k}'] = C['erro_log']
        M = cs.metricas(pd.concat(X, ignore_index=True))
        lado[k] = dict(erro_log=float(np.sqrt(sse / n)), erro_abs=M['erro_abs_medio_bps'], spearman=M['spearman'])
    melhora = 1 - lado['candidata']['erro_log'] / lado['vigente']['erro_log']
    C_ = []
    def crit(nome, valor, limiar, resultado): C_.append(dict(criterio=nome, valor=valor, limiar=limiar, resultado=resultado))
    mm = pol['spread_melhora_erro_minima']; crit('redução do erro do log (candidata contra vigente, na janela)', melhora, f'>= {mm:.0%}', 'passou' if melhora >= mm - 1e-12 else 'falhou')
    estavel = None if len(S) < 3 else True
    for p, nome in (('alpha', 'α'), ('beta', 'β')):
        lim = pol[f'spread_estab_{p}']; desvio = float((S[p] - J[p]).abs().max()) if len(S) == 3 else None
        crit(f'estabilidade de {nome}: maior desvio das subjanelas', desvio, f'<= {lim}', 'sem dados' if desvio is None else 'passou' if desvio <= lim else 'falhou')
        if desvio is not None and desvio > lim: estavel = False
    rec, motivo = decide_spread(melhora, estavel, pol)
    L = [dict(indicador=n, vigente=a, candidata=b) for n, a, b in (
        ('data da estimação', V['data_estimacao'], J['data_estimacao']), ('α', V['alpha'], J['alpha']), ('β', V['beta'], J['beta']),
        ('erro do log na janela', lado['vigente']['erro_log'], lado['candidata']['erro_log']), ('erro absoluto médio na janela (bps)', lado['vigente']['erro_abs'], lado['candidata']['erro_abs']),
        ('Spearman na janela', lado['vigente']['spearman'], lado['candidata']['spearman']))]
    avisos = [f'A candidata é estimada na própria janela em que é comparada (dentro da amostra); o mínimo de {mm:.0%} de redução compensa em parte.',
              f'Emissores (EDF, V, DP, σ) fixos na rodada de {I.get("data_emissores", ctx["data"])}: a janela isola spreads e curva.']
    if J['dias'] < pol['spread_janela_dias']: avisos.append(f'O histórico tem {J["dias"]} dias úteis, menos que a janela de {int(pol["spread_janela_dias"])}.')
    return dict(resumo=pd.DataFrame(L), criterios=pd.DataFrame(C_), recomendacao=rec, motivo=motivo, avisos=avisos, tabelas=dict(Subjanelas=S, Dias=pd.DataFrame(por_dia.values())),
                extras=dict(dias_na_janela=J['dias'], periodo=J['periodo'], papeis_dia=J['n_papeis']))

BLOCOS = {'pd': avalia_pd, 'spread': avalia_spread}

# ------------------------------------------------------------------ candidata
def _json(x):
    if isinstance(x, pd.DataFrame): return json.loads(x.to_json(orient='records', force_ascii=False, double_precision=15))
    if isinstance(x, np.generic): return x.item()
    raise TypeError(type(x))

def candidata(amb, data=None, nproc=1, painel=None, spread=None):
    """Gera a candidata em saida/recalibragem/<data>/. painel: (P, E, D) prontos (testes); sem ele, reconstrói. spread: insumos_spread prontos (testes). Não grava nada fora dessa pasta (e de work/ e do cache raw/)."""
    data = data or dt.date.today().isoformat(); d = os.path.join(amb.saida, data); os.makedirs(d, exist_ok=True)
    if painel is None: P, E, D, data_base = constroi_painel(amb, data, os.path.join(amb.work, 'recalibragem', data, 'kmv_painel'), nproc)
    else: (P, E, D), data_base = painel, data
    ctx = dict(amb=amb, pol=politica(amb), data=data, dir=d, P=P, E=E, D=D, spread=spread if spread is not None else insumos_spread(amb, data))
    ativos = {n: c for n, c in COMPONENTES.items() if c.get('disponivel', lambda ctx: True)(ctx)}
    for n in set(COMPONENTES) - set(ativos): print(f'{n}: sem insumos; fica fora desta candidata.')
    for c in ativos.values(): c['gera'](ctx)
    blocos = {b: BLOCOS[b](ctx) for b in dict.fromkeys(c['bloco'] for c in ativos.values())}
    comps = {n: dict(bloco=c['bloco'], recomendacao=blocos[c['bloco']]['recomendacao'], sanidade=c['sanidade'](d, ctx['pol']),
                     arquivos={a: sha(os.path.join(d, a)) for a in c['arquivos']}) for n, c in ativos.items()}
    ordem = ('INVESTIGAR', 'TROCAR', 'MANTER'); geral = min((b['recomendacao'] for b in blocos.values()), key=ordem.index)
    J = dict(data_candidata=data, data_base_eventos=data_base, recomendacao=geral, componentes=comps, politica=ctx['pol'],
             blocos={k: dict(recomendacao=b['recomendacao'], motivo=b['motivo'], criterios=b['criterios'], resumo=b['resumo'], avisos=b['avisos'], extras=b['extras'], **b['tabelas']) for k, b in blocos.items()})
    json.dump(J, open(os.path.join(d, 'relatorio.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False, default=_json)
    with pd.ExcelWriter(os.path.join(d, 'relatorio.xlsx'), engine='openpyxl') as w:
        for k, b in blocos.items():
            suf = '' if len(blocos) == 1 else f'_{k}'
            pd.DataFrame(dict(item=['recomendação', 'motivo'] + ['aviso'] * len(b['avisos']) + [f'sanidade ({n})' for n in comps],
                              valor=[b['recomendacao'], b['motivo']] + b['avisos'] + ['; '.join(c['sanidade']) or 'ok' for c in comps.values()])).to_excel(w, sheet_name=f'Recomendacao{suf}', index=False)
            b['resumo'].to_excel(w, sheet_name=f'Vigente_x_candidata{suf}', index=False); b['criterios'].to_excel(w, sheet_name=f'Criterios{suf}', index=False)
            for n, t in b['tabelas'].items(): t.to_excel(w, sheet_name=f'{n}{suf}'[:31], index=False)
        pd.DataFrame(ctx['pol'].items(), columns=['parametro', 'valor']).to_excel(w, sheet_name='Politica', index=False)
    for k, b in blocos.items():
        print(b['resumo'].to_string(index=False)); print(); print(b['criterios'].to_string(index=False)); print(f'\nRecomendação ({k}): {b["recomendacao"]} — {b["motivo"]}')
    print(f'candidata gravada em {d}; os arquivos vigentes não foram alterados.')
    return J

# ------------------------------------------------------------------ promoção e status
def le_log(amb):
    return pd.read_csv(amb.log, dtype=str, keep_default_na=False) if os.path.exists(amb.log) else pd.DataFrame(columns=COLUNAS_LOG)

def promove(amb, data, responsavel, justificativa, contra=False, componentes=None):
    """Copia para os vigentes só os arquivos dos componentes pedidos e registra uma linha de trilha por componente. Todas as recusas acontecem antes da primeira cópia."""
    if not (responsavel or '').strip() or not (justificativa or '').strip(): raise SystemExit('Recusado: informe --responsavel e --justificativa.')
    d = os.path.join(amb.saida, data); f = os.path.join(d, 'relatorio.json')
    if not os.path.exists(f): raise SystemExit(f'Recusado: não há candidata em {d}.')
    J = json.load(open(f, encoding='utf-8')); pol = politica(amb); problemas = []; contrarios = {}
    lista = '; '.join(f'{n}: {c["recomendacao"]}' for n, c in J['componentes'].items())
    if not componentes: raise SystemExit(f'Recusado: informe --componente (repetível). Componentes da candidata {data}: {lista}.')
    pedidos = list(dict.fromkeys(APELIDOS.get(n, n) for n in componentes)); fora = [n for n in pedidos if n not in J['componentes']]
    if fora: raise SystemExit(f'Recusado: a candidata {data} não tem {", ".join(fora)}. Componentes: {lista}.')
    if 0 < len(set(JUNTOS) & set(pedidos)) < len(JUNTOS):
        raise SystemExit(f'Recusado: {AVISO_JUNTOS} (--componente edf --componente escala, da mesma candidata): a PD por rating é calibrada sobre a EDF que gera os ratings.')
    escolhidos = {n: J['componentes'][n] for n in pedidos}
    for n, c in escolhidos.items():
        comp = COMPONENTES[n]
        mudou = [a for a, h in c['arquivos'].items() if sha(os.path.join(d, a)) != h]
        if mudou: problemas.append(f'{n}: arquivos ausentes ou alterados depois do relatório: {", ".join(mudou)}')
        else: problemas += [f'{n}: {p}' for p in comp['sanidade'](d, pol)]
        if c['recomendacao'] != 'TROCAR': contrarios.setdefault(c['recomendacao'], []).append(n)
    if problemas: raise SystemExit('Recusado (sanidade): ' + ' | '.join(problemas))
    if contrarios and not contra: raise SystemExit('Recusado: o relatório recomenda ' + '; '.join(f'{r} ({", ".join(ns)})' for r, ns in contrarios.items()) + '. Para promover assim mesmo, use --contra-recomendacao.')
    linhas = []; agora = dt.datetime.now().isoformat(timespec='seconds'); pasta = dict(src=amb.src, hist=amb.hist)
    for n, c in escolhidos.items():
        comp = COMPONENTES[n]; vig = os.path.join(amb.src, comp['principal']); anterior = f'{comp["principal"]}:{sha(vig)}'
        if comp['principal'].endswith('.json') and os.path.exists(vig): anterior = f'{json.load(open(vig, encoding="utf-8"))["data_estimacao"]} {anterior}'
        for a, destinos in comp['arquivos'].items():
            for onde, nome in destinos:
                destino = os.path.join(pasta[onde], nome); os.makedirs(os.path.dirname(destino), exist_ok=True); shutil.copyfile(os.path.join(d, a), destino)
        linhas.append(dict(data_candidata=data, data_promocao=agora, componente=n, responsavel=responsavel.strip(), justificativa=justificativa.strip(), recomendacao_do_relatorio=c['recomendacao'],
                           contra_recomendacao='não' if c['recomendacao'] == 'TROCAR' else 'sim', hash_arquivos=';'.join(f'{a}:{h}' for a, h in c['arquivos'].items()), versao_anterior=anterior))
    pd.concat([le_log(amb), pd.DataFrame(linhas)], ignore_index=True)[COLUNAS_LOG].to_csv(amb.log, index=False, lineterminator='\n')
    print(f'candidata {data} promovida ({", ".join(escolhidos)}); trilha em {amb.log}. Falta fazer o commit.')
    return linhas

def versoes_vigentes(amb):
    """Uma linha por componente com a versão vigente: data, responsável e justificativa da última promoção; sem promoção, a data e a origem gravadas no próprio arquivo."""
    L = le_log(amb); out = []
    for n, c in COMPONENTES.items():
        vig = os.path.join(amb.src, c['principal']); J = json.load(open(vig, encoding='utf-8')) if c['principal'].endswith('.json') and os.path.exists(vig) else {}
        u = L[L.componente == n]; u = u.iloc[-1] if len(u) else None
        out.append(dict(componente=n, arquivo=c['principal'], estimada_em=J.get('data_estimacao', u.data_candidata if u is not None else ''), promovida_em=u.data_promocao if u is not None else '',
                        responsavel=u.responsavel if u is not None else '', justificativa=u.justificativa if u is not None else J.get('origem', 'versão inicial, sem promoção registrada'),
                        alpha=J.get('alpha'), beta=J.get('beta')))
    return out

def status(amb, hoje=None):
    hoje = hoje or dt.date.today().isoformat(); L = le_log(amb); C = candidatas(amb)
    for n, c in COMPONENTES.items():
        vig = os.path.join(amb.src, c['principal']); v = f'{c["principal"]} {sha(vig) or "ausente"}'
        if c['principal'].endswith('.json') and os.path.exists(vig):
            J = json.load(open(vig, encoding='utf-8')); v += f', estimada em {J["data_estimacao"]}, painel {J["periodo"][0]} a {J["periodo"][1]}'
        u = L[L.componente == n]
        v += f'; promovida em {u.data_promocao.iloc[-1]} por {u.responsavel.iloc[-1]}' if len(u) else '; sem promoção registrada'
        print(f'vigente [{n}]: {v}')
    pend = []
    if C:
        J = json.load(open(os.path.join(amb.saida, C[-1], 'relatorio.json'), encoding='utf-8'))
        feitos = sorted(set(L[L.data_candidata == C[-1]].componente))
        print(f'última candidata: {C[-1]} ({"promovidos: " + ", ".join(feitos) if feitos else "não promovida"}); recomendação: {J["recomendacao"]}')
        for k, b in J['blocos'].items(): print(f'  {k}: {b["recomendacao"]} — {b["motivo"]}')
        abertos = [f'{n} {c["recomendacao"]}' for n, c in J['componentes'].items() if n not in feitos and c['recomendacao'] != 'MANTER']
        if abertos: pend.append(f'decidir sobre a candidata {C[-1]} ({", ".join(abertos)})')
        pend += [f'candidata {C[-1]}, {n}: {p}' for n, c in J['componentes'].items() for p in c['sanidade']]
    else: print('última candidata: nenhuma')
    if devida(amb, hoje): pend.append(f'gerar a candidata do marco {marco_anterior(hoje)}')
    print(f'{AVISO_JUNTOS} (--componente edf --componente escala); spread_qp é independente.')
    print('pendências: ' + ('; '.join(pend) if pend else 'nenhuma'))
    return pend

def main(argv=None):
    try: sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception: pass
    ap = argparse.ArgumentParser(description='Recalibragem com aprovação'); sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('candidata'); c.add_argument('--data'); c.add_argument('--se-devida', action='store_true'); c.add_argument('--nproc', type=int, default=min(4, os.cpu_count() or 1))
    p = sub.add_parser('promove'); p.add_argument('data'); p.add_argument('--responsavel'); p.add_argument('--justificativa'); p.add_argument('--contra-recomendacao', action='store_true')
    p.add_argument('--componente', action='append', choices=['edf', 'escala', 'spread_qp'], help='repetível; edf e escala só juntas')
    sub.add_parser('status')
    a = ap.parse_args(argv); amb = Ambiente()
    if a.cmd == 'candidata':
        data = dt.date.fromisoformat(a.data).isoformat() if a.data else dt.date.today().isoformat()
        if a.se_devida and not devida(amb, data): print(f'recalibragem: já há candidata depois do marco {marco_anterior(data)}; nada a fazer.'); return
        candidata(amb, data, a.nproc)
    elif a.cmd == 'promove': promove(amb, a.data, a.responsavel, a.justificativa, a.contra_recomendacao, a.componente)
    else: status(amb)

if __name__ == '__main__': main()
