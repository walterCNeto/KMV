"""Consistência de preços em mercados líquidos (nada de crédito novo: só o motor de preço, a curva e a marcação).
  debêntures: PU do fluxo (preco.py) à taxa indicativa × PU da ANBIMA, com a escada antes × depois de cada correção e a causa dos erros grandes;
  backtest: esconde cada papel não incentivado e o marca por (a) outros papéis do emissor, (b) comparáveis e (c) modelo (PD implícita + ℓ);
  PLA (estilo FRTB): P&L diário só de risco (sem juros/correção do dia e sem os eventos), observado × explicado por reavaliação completa (curva e spread do dia seguinte), com a
  versão por sensibilidades (DV01·Δcurva + CS01·Δspread do emissor) para comparação; o semáforo só vale com 60 dias de histórico."""
import os
import numpy as np, pandas as pd
from scipy.stats import ks_2samp, spearmanr
from aplicacoes import calibra_spread as cal, debentures as db, historico, juros, preco, titulos

BP = 1e-4
META_DEB = (1.0, 3.0)                  # mediana e p90 do |erro| em bps
META_TITULOS = titulos.TOL_BP          # |erro| máximo em bps
PLA_SPEARMAN = (0.80, 0.70)            # FRTB (Basileia, MAR32): verde >= 0,80; vermelho < 0,70
PLA_KS = (0.09, 0.12)                  # verde <= 0,09; vermelho > 0,12 (limites calibrados para 250 observações)
PLA_MIN_DIAS = 60                      # com menos dias de histórico o PLA fica "em acompanhamento"
INDEXADORES = ('DI+', '%DI', 'IPCA+', 'PRE')
PASSOS = (('anterior', 'motor anterior', ()), ('cdi', '+ CDI realizado sem preencher feriados', ()), ('arred', '+ arredondamentos do fator DI', ('arred',)),
          ('incorp', '+ incorporação de juros', ('incorp',)), ('taxa_agenda', '+ taxa de emissão pela agenda', ('taxa_agenda',)), ('ipca', '+ IPCA do índice/projeção ANBIMA', ('ipca',)),
          ('vne', '+ amortização sobre o VNE corrigido', ('vne',)),
          ('periodicidade', '+ periodicidade de juros pela agenda', ('periodicidade',)), ('repac', '+ preço até a repactuação', ('repac',)), ('vna', '+ VNA implícito no PU par quando o SND diverge', ('vna',)),
          ('ff', '+ projeção do DI flat-forward 252', ()))

# ------------------------------------------------------------------ insumos de um dia
def insumos(base, snd, agenda, cdi, ipca, log=print):
    """Insumos por dia do histórico: {data: dict(taxas, curva, var_ipca)}. SND e agenda são os da data-base (o SND não publica o cadastro passado; o VNA passado vem do PU par)."""
    H = historico.carrega(base); f = os.path.join(base, 'saida', 'historico', titulos.ARQ_VNA)
    V = pd.read_parquet(f) if os.path.exists(f) else pd.DataFrame(columns=['data', 'titulo', 'indice'])
    var = V[V.titulo == 'NTN-B'].set_index('data').indice.sort_index() / 100
    out = {}
    for d, (taxas, curva) in H.items():
        if 'pu' not in taxas or taxas.pu.isna().all(): continue
        ant = var[var.index <= f'{d:%Y-%m-%d}']
        out[d] = dict(taxas=taxas, curva=curva, var_ipca=float(ant.iloc[-1] if len(ant) else var.iloc[0]) if len(var) else None)
    return out

def cdi_com_feriados(cdi):
    """A série como a contingência anterior a montava (dias de semana preenchidos, feriados incluídos): só para medir o antes."""
    return cdi.reindex(cdi.index.union(pd.bdate_range(cdi.index.min(), cdi.index.max()))).ffill()

# ------------------------------------------------------------------ debêntures
def evento(x, inst, agenda, dur_anb, dur):
    """Evento extraordinário do papel ('' se não há): sai da meta."""
    if inst['repactuacao']: return 'repactuação (a ANBIMA precifica até ela)'
    if agenda.evento.str.upper().str.contains('EXTRAORD|RESGATE|REPACT').any(): return 'amortização extraordinária ou resgate na agenda'
    if np.isfinite(dur_anb) and dur_anb > 0 and dur_anb < 0.6 * dur: return 'resgate antecipado anunciado (duration da ANBIMA muito menor que a do contrato)'
    return ''

def _bp(F, curva, idx, y, pu_alvo, pu_calc, dur):
    """|taxa que reproduz o PU da ANBIMA − taxa indicativa| em bps (no %DI, em taxa efetiva anual equivalente)."""
    z = preco.taxa_implicita(F, curva, idx, pu_alvo)
    if not np.isfinite(z): return (pu_calc / pu_alvo - 1) / max(dur, 1 / 12) / BP
    if idx != '%DI': return (y - z) / BP
    d = (1 + float(curva.pre(max(dur, 1 / 252)))) ** (1 / 252) - 1
    return ((1 + d * y) ** 252 - (1 + d * z) ** 252) / BP

def monta_instrumento(x, s, ag, data, dia, cdi, ipca, curva=None, ajustes=preco.AJUSTES):
    """(instrumento, fluxo) de uma linha da ANBIMA (x), do SND (s) e da agenda, com a data do cadastro do SND."""
    par = x.pu / x.pct_par * 100 if x.pct_par > 0 else np.nan
    rp = pd.to_datetime(x.vencimento, format='%d/%m/%Y', errors='coerce')
    curva = curva or dia['curva']
    inst = preco.instrumento(s, ag, x.indexador, data, curva, cdi, ipca, dia['var_ipca'], par, rp, ajustes)
    F = preco.fluxos(inst, data, curva)
    if not len(F): raise ValueError('sem fluxo futuro')
    return inst, F

def causa(r, s):
    """Causa do erro de um papel acima de 10 bp."""
    if r['evento']: return r['evento']
    if np.isfinite(r['dur_anbima']) and r['dur_anbima'] > 0 and abs(r['duration'] / r['dur_anbima'] - 1) > 0.02:
        base_ = 'VNA do SND inconsistente e ' if r['vna_fonte'] != 'SND' else ''
        return base_ + 'cronograma da agenda diverge do usado pela ANBIMA (durations diferentes)'
    if r['vna_fonte'] != 'SND': return 'VNA e juros do SND inconsistentes com o PU par; termos do fluxo (taxa ou amortização) divergem da escritura'
    if abs(r['erro_par_bp']) <= 1: return 'PU par confere, mas o PU incorpora prêmio ou taxa que não está no SND nem na agenda (prêmio de resgate ou alteração de spread)'
    return 'juro corrido diverge'

def reprecifica(dia, snd, agenda, data, cdi, ipca, ajustes=preco.AJUSTES, ff=True):
    """Uma linha por debênture com taxa indicativa: PU calculado × ANBIMA, erro em bps, erro do PU par, fonte do VNA, evento e causa."""
    S = snd.drop_duplicates('papel').set_index('papel'); A = {k: g for k, g in agenda.groupby('papel')}
    curva = juros.flat_forward(dia['curva']) if ff else dia['curva']; linhas = []
    for x in dia['taxas'].itertuples():
        if x.indexador not in INDEXADORES or not (np.isfinite(x.taxa_indicativa) and x.pu > 0) or x.papel not in S.index or x.papel not in A: continue
        s = S.loc[x.papel]; y = x.taxa_indicativa / 100
        try: inst, F = monta_instrumento(x, s, A[x.papel], data, dia, cdi, ipca, curva, ajustes)
        except ValueError: continue
        D = preco.df_mercado(curva, x.indexador, y, F.t.values); pu = float(np.sum(F.total.values * D)); dur = float(np.sum(F.t.values * F.total.values * D) / pu)
        r = dict(papel=x.papel, indexador=x.indexador, incentivada=bool(s.incentivada), taxa=x.taxa_indicativa, duration=dur, dur_anbima=x.duration_anos, pu_anbima=x.pu, pu_calculado=pu,
                 erro_bp=_bp(F, curva, x.indexador, y, x.pu, pu, dur), erro_par_bp=inst['erro_par'] / BP, vna_fonte=inst['vna_fonte'],
                 evento=evento(x, inst, A[x.papel], x.duration_anos, dur))
        r['causa'] = causa(r, s) if abs(r['erro_bp']) > 10 else ''
        linhas.append(r)
    return pd.DataFrame(linhas)

def resumo(R, grupo='indexador'):
    """n, mediana, p90 e % até 1, 3 e 10 bp do |erro|, sem os papéis com evento extraordinário."""
    def f(x):
        e = x.erro_bp.abs()
        return dict(n=len(x), mediana_bp=e.median(), p90_bp=e.quantile(.9), ate_1bp_pct=100 * (e <= 1).mean(), ate_3bp_pct=100 * (e <= 3).mean(), ate_10bp_pct=100 * (e <= 10).mean(),
                    acima_10bp=int((e > 10).sum()), vna_do_par=int((x.vna_fonte != 'SND').sum()))
    u = R[R.evento == '']
    T = pd.DataFrame([dict({grupo: k}, **f(v)) for k, v in u.groupby(grupo)] + [dict({grupo: 'todos'}, **f(u))])
    T['semaforo'] = [semaforo_deb(m, p) for m, p in zip(T.mediana_bp, T.p90_bp)]
    return T

def semaforo_deb(mediana, p90):
    """verde: meta cumprida; amarelo: mediana até 2× e p90 até 10 bp; vermelho: o resto."""
    if mediana <= META_DEB[0] and p90 <= META_DEB[1]: return 'verde'
    return 'amarelo' if mediana <= 2 * META_DEB[0] and p90 <= 10 else 'vermelho'

def semaforo_titulos(erro_max): return 'verde' if erro_max <= META_TITULOS else 'amarelo' if erro_max <= 1 else 'vermelho'

def escada(dia, snd, agenda, data, cdi, ipca):
    """Erro por indexador com as correções acumuladas, uma a uma (os papéis com evento no motor final ficam fora em todos os passos)."""
    fora = None; linhas = []; acum = set(); res = {}
    for chave, nome, liga in PASSOS:
        acum |= set(liga)
        res[chave] = (nome, reprecifica(dia, snd, agenda, data, cdi_com_feriados(cdi) if chave == 'anterior' else cdi, ipca, frozenset(acum), chave == 'ff'))
    final = res[PASSOS[-1][0]][1]; fora = set(final.papel[final.evento != ''])
    for chave, nome, _ in PASSOS:
        R = res[chave][1]; R = R.assign(evento=np.where(R.papel.isin(fora), 'evento', ''))
        linhas += [dict(passo=nome, **x) for x in resumo(R).to_dict('records')]
    return pd.DataFrame(linhas)

# ------------------------------------------------------------------ backtest de marcação fora da amostra
def universo(d, R):
    """Debêntures não incentivadas com taxa, spread calculável, sem evento extraordinário e emissor fora de default. d: debentures.monta; R: reprecifica."""
    ok = set(R.papel[R.evento == ''])
    u = d[d.papel.isin(ok) & ~d.incentivada.astype(bool) & ~d.em_default.astype(bool) & d.spread_mercado.notna() & (d.duration_anos > 0) & (d.cnpj_emissor.str.len() == 14)].copy()
    u['grupo'] = u.indexador.map(cal.GRUPOS); u['raiz'] = u.cnpj_emissor.str[:8]; u['spread_bps'] = u.spread_mercado / BP
    return u

def por_emissor(u):
    """(a): spread dos outros papéis do emissor no mesmo indexador, interpolado na duration (constante fora do intervalo)."""
    out = pd.Series(np.nan, index=u.index)
    for _, g in u.groupby(['raiz', 'grupo']):
        for i, x in g.iterrows():
            o = g.drop(i)
            if len(o):
                m = o.groupby('duration_anos').spread_bps.mean()
                out[i] = float(np.interp(x.duration_anos, m.index.values, m.values))
    return out

def por_comparaveis(u):
    """(b): mediana do spread dos papéis de outros emissores com o mesmo setor, indexador e grau."""
    out = pd.Series(np.nan, index=u.index)
    for _, g in u[u.setor.notna() & u.grau.notna()].groupby(['setor', 'grupo', 'grau']):
        for i, x in g.iterrows():
            o = g.spread_bps[g.raiz != x.raiz]
            if len(o): out[i] = float(o.median())
    return out

def por_modelo(u, d, E, r, lgd, z_func, porte=None, k=10, semente=4966, aplica_em=None, fixo=None):
    """(c): PD implícita + ℓ, calibrados sem os emissores do bloco (validação cruzada em k blocos de emissores). aplica_em: papéis a prever, se além dos de d (CRI/CRA)."""
    out = pd.Series(np.nan, index=u.index)
    emissores = sorted(set(u.raiz)); bloco = dict(zip(np.random.default_rng(semente).permutation(emissores), np.arange(len(emissores)) % k))
    raiz = d.cnpj_emissor.str[:8]; alvo = d if aplica_em is None else aplica_em; raiz_alvo = alvo.cnpj_emissor.str[:8]
    for b in range(k):
        fora = {e for e, j in bloco.items() if j == b}
        C = cal.estima(d[~raiz.isin(fora)], E, r, lgd, z_func, porte=porte, fixo=fixo)
        x = cal.aplica(alvo[raiz_alvo.isin(fora)], E, r, lgd, z_func, C, porte)
        v = x.set_index('papel').spread_modelo_bps
        m = u.raiz.isin(fora); out[m] = u.papel[m].map(v)
    return out

METODOS = {'emissor': '(a) mesmo emissor', 'comparaveis': '(b) comparáveis', 'modelo': '(c) modelo'}
FAIXAS_PAPEIS = ((1, '1'), (3, '2-3'), (6, '4-6'), (10 ** 9, '7+'))

TERCIS = ('1º tercil (menor)', '2º tercil', '3º tercil (maior)')

def faixa_papeis(k): return next(nome for lim, nome in FAIXAS_PAPEIS if k <= lim)

def cortes_valor(v):
    """Cortes dos tercis do valor de mercado (v: um valor por papel do universo do backtest)."""
    v = pd.Series(v, dtype=float).dropna()
    return tuple(v.quantile([1 / 3, 2 / 3])) if len(v) else (np.nan, np.nan)

def faixa_valor(v, cortes):
    if not np.isfinite(v): return 'sem ações'
    return TERCIS[0] if v <= cortes[0] else TERCIS[1] if v <= cortes[1] else TERCIS[2]

def backtest(d, R, E, r, lgd, z_func, valor_mercado, porte=None, fixo=None):
    """(por papel, resumo). Erro = spread previsto − spread da ANBIMA (bps). Liquidez: nº de papéis do emissor com taxa e tercil do valor de mercado do emissor."""
    u = universo(d, R)
    u['pred_emissor'] = por_emissor(u); u['pred_comparaveis'] = por_comparaveis(u); u['pred_modelo'] = por_modelo(u, d, E, r, lgd, z_func, porte, fixo=fixo)
    n = d[d.cnpj_emissor.str.len() == 14].groupby(d.cnpj_emissor.str[:8]).papel.size()
    u['papeis_emissor'] = u.raiz.map(n).astype(int)
    u['faixa_papeis'] = [faixa_papeis(k) for k in u.papeis_emissor]
    vm = u.cnpj_kmv.map(valor_mercado); cortes = cortes_valor(vm)
    u['faixa_valor'] = [faixa_valor(v, cortes) for v in vm]
    for m in METODOS: u[f'erro_{m}'] = u[f'pred_{m}'] - u.spread_bps
    linhas = []
    comum = u[[f'erro_{m}' for m in METODOS]].notna().all(axis=1)
    for corte, col in (('total', None), ('papéis do emissor', 'faixa_papeis'), ('valor de mercado', 'faixa_valor')):
        for faixa_, g in ([('todos', u)] if col is None else u.groupby(col)):
            for amostra, x in (('cobertura própria', g), ('amostra comum', g[comum.reindex(g.index)])):
                for m, nome in METODOS.items():
                    e = x[f'erro_{m}'].dropna()
                    if len(e): linhas.append(dict(corte=corte, faixa=faixa_, amostra=amostra, metodo=nome, n=len(e), cobertura_pct=100 * len(e) / len(x), mediana_abs_bp=e.abs().median(),
                                                  p90_abs_bp=e.abs().quantile(.9), vies_mediano_bp=e.median()))
    cols = ['papel', 'emissor', 'cnpj_emissor', 'setor', 'grau', 'indexador', 'duration_anos', 'papeis_emissor', 'faixa_papeis', 'faixa_valor', 'spread_bps'] + [f'{p}_{m}' for p in ('pred', 'erro') for m in METODOS]
    return u[cols].reset_index(drop=True), pd.DataFrame(linhas)

# ------------------------------------------------------------------ explicação de P&L
def _taxa_rf_bps(curva, idx, t): return float(preco.taxa_rf(curva, preco.familia(idx), max(t, 1 / 252))) / BP

def pla_dia(d0, d1, t0, t1, snd, agenda, cdi, ipca, excluir=(), fora=()):
    """Uma linha por papel com PU nos dois dias. Os dois lados são só risco:
    carry = PV(estado de d1, curva e taxa de d0) − PV(estado de d0, idem): juros e correção do dia, líquidos dos cupons e amortizações pagos (por isso os pares com evento entram);
    observado = ΔPU da ANBIMA − carry; explicado = PV(estado de d1, curva de d1, spread de d0 + Δspread) − PV(estado de d1, curva e taxa de d0).
    Δspread: mediana dos outros papéis do emissor (sem eles, do indexador). Sensibilidades: −DV01·Δcurva − CS01·Δspread, do mesmo instrumento (no IPCA+ e no prefixado a taxa de
    mercado é curva + spread e as duas sensibilidades são a mesma). agenda: inclui os eventos já pagos no histórico (debentures.agenda_com_pagos); fora: pares (papel, data) sem P&L
    comparável (pares_fora)."""
    S = snd.drop_duplicates('papel').set_index('papel'); A = {k: g for k, g in agenda.groupby('papel')}
    a, b = t0['taxas'].set_index('papel'), t1['taxas'].set_index('papel')
    c0 = juros.flat_forward(t0['curva']); c1 = juros.flat_forward(t1['curva'])
    spread = lambda T, curva: pd.Series({p: db.spread_credito(i, y, T_, curva) / BP for p, i, y, T_ in zip(T.index, T.indexador, T.taxa_indicativa, T.duration_anos)}, dtype=float)
    comuns = [p for p in a.index.intersection(b.index) if p in S.index and p in A and p not in excluir]
    s0 = spread(a.loc[comuns], c0); ds = (spread(b.loc[comuns], c1) - s0).dropna()
    raiz = S.cnpj_emissor.str[:8].reindex(ds.index); idx = a.indexador.reindex(ds.index)
    linha = lambda x, p: next(x.to_frame().T.rename_axis('papel').reset_index().itertuples())
    linhas = []
    for p in ds.index:
        x0 = a.loc[p]; x1 = b.loc[p]; i = x0.indexador
        if i not in INDEXADORES or not (x0.pu > 0 and x1.pu > 0 and x0.duration_anos > 0 and x0.pct_par > 0 and x1.pct_par > 0): continue
        if any(q == p and d0 < dt <= d1 for q, dt in fora): continue
        pagou = bool(((A[p].data > d0) & (A[p].data <= d1)).any())
        if not pagou and (x1.pu / x1.pct_par) / (x0.pu / x0.pct_par) - 1 < -0.002: continue      # o PU par caiu sem evento na agenda
        try:
            inst0, F0 = monta_instrumento(linha(x0, p), S.loc[p], A[p], d0, t0, cdi, ipca, c0)
            inst1, _ = monta_instrumento(linha(x1, p), S.loc[p], A[p], d1, t1, cdi, ipca, c1)
        except ValueError: continue
        if inst0['repactuacao'] or inst1['repactuacao']: continue
        F = preco.fluxos(inst1, d1, c0); F1 = preco.fluxos(inst1, d1, c1)
        y = x0.taxa_indicativa / 100; pv = preco.pv_mercado(F, c0, i, y); carry = pv - preco.pv_mercado(F0, c0, i, y)
        outros = ds[(raiz == raiz[p]) & (ds.index != p)]
        fonte = 'emissor' if len(outros) else 'indexador'
        if not len(outros): outros = ds[(idx == i) & (ds.index != p)]
        d_spread = float(outros.median()) if len(outros) else 0.0
        T = x0.duration_anos
        y1 = db.taxa_de_spread(i, (s0[p] + d_spread) * BP, T, c1) / 100
        completa = preco.pv_mercado(F1, c1, i, y1) - pv
        d_ = 0.01 if i == '%DI' else BP
        cs01 = pv - preco.pv_mercado(F, c0, i, y + d_)
        if i == '%DI':      # +1 bp de spread efetivo ~ esta variação do percentual do DI
            dia_ = (1 + float(c0.pre(T))) ** (1 / 252) - 1; cs01 *= BP / (((1 + dia_ * (y + d_)) ** 252 - (1 + dia_ * y) ** 252))
        if i in ('IPCA+', 'PRE'): dv01 = cs01
        else:
            c_ = preco.deslocada(c0); F_ = preco.fluxos(inst1, d1, c_); dv01 = pv - preco.pv_mercado(F_, c_, i, y)
        d_curva = _taxa_rf_bps(c1, i, T) - _taxa_rf_bps(c0, i, T)
        linhas.append(dict(data=f'{d1:%Y-%m-%d}', papel=p, indexador=i, pu0=x0.pu, delta_pu=x1.pu - x0.pu, carry=carry, evento=pagou, empate=bool(abs(x1.taxa_indicativa - x0.taxa_indicativa) < 5e-5),
                           dv01=dv01, cs01=cs01, delta_curva_bp=d_curva, delta_spread_bp=d_spread, fonte_spread=fonte, explicado_completo=completa,
                           explicado_sens=-dv01 * d_curva - cs01 * d_spread))
    T = pd.DataFrame(linhas)
    if len(T):
        for col, v in (('hpl_bp', T.delta_pu - T.carry), ('rtpl_bp', T.explicado_completo), ('rtpl_sens_bp', T.explicado_sens)): T[col] = v / T.pu0 / BP
    return T

def zona(spearman, ks):
    zs = 'verde' if spearman >= PLA_SPEARMAN[0] else 'vermelho' if spearman < PLA_SPEARMAN[1] else 'amarelo'
    zk = 'verde' if ks <= PLA_KS[0] else 'vermelho' if ks > PLA_KS[1] else 'amarelo'
    return max((zs, zk), key=['verde', 'amarelo', 'vermelho'].index)

def estatisticas(h, r, dias=PLA_MIN_DIAS):
    """Spearman, KS e zona (FRTB) entre P&L observado e explicado. dias: dias de histórico; abaixo do mínimo não há zona, só acompanhamento."""
    if len(h) < 3 or np.ptp(h) == 0 or np.ptp(r) == 0: return dict(n=len(h), spearman=np.nan, ks=np.nan, zona='')
    s = float(spearmanr(h, r)[0]); k = float(ks_2samp(h, r, method='asymp').statistic)
    return dict(n=len(h), spearman=s, ks=k, zona=zona(s, k) if dias >= PLA_MIN_DIAS else 'em acompanhamento')

PLA_METODOS = (('reavaliação completa', 'rtpl_bp', 'explicado_completo'), ('sensibilidades', 'rtpl_sens_bp', 'explicado_sens'))
PLA_CORTES = (('total', None), ('indexador', 'indexador'), ('papéis do emissor', 'faixa_papeis'), ('valor de mercado', 'faixa_valor'))

def pla_resumo(P, dias):
    """Por corte (total, indexador, liquidez), método do explicado e amostra (todos os pares ou sem os de taxa indicativa inalterada); carteira (1 unidade de cada) e mediana por papel."""
    linhas = []
    for metodo, rb, re_ in PLA_METODOS:
        for corte, col in PLA_CORTES:
            if col is not None and col not in P: continue
            for grupo, g in ([('todos', P)] if col is None else P.groupby(col)):
                for amostra, x in (('todos os pares', g), ('sem empates', g[~g.empate])):
                    linhas.append(dict(nivel='papel-dia', corte=corte, grupo=grupo, metodo=metodo, amostra=amostra, empates_pct=100 * float(g.empate.mean()),
                                       **estatisticas(x.hpl_bp.values, x[rb].values, dias), mediana_abs_residuo_bp=float((x.hpl_bp - x[rb]).abs().median()) if len(x) else np.nan))
        port = P.groupby('data')[['delta_pu', 'carry', re_]].sum()
        linhas.append(dict(nivel='carteira (1 unidade de cada), R$', corte='total', grupo='todos', metodo=metodo, amostra='todos os pares', empates_pct=100 * float(P.empate.mean()),
                           **estatisticas((port.delta_pu - port.carry).values, port[re_].values, dias), mediana_abs_residuo_bp=np.nan))
        por = [estatisticas(g.hpl_bp.values, g[rb].values, dias) for _, g in P.groupby('papel') if len(g) >= 4]
        por = [x for x in por if np.isfinite(x['spearman'])]
        if por:
            linhas.append(dict(nivel=f'mediana por papel (4+ dias)', corte='total', grupo='todos', metodo=metodo, amostra='todos os pares', empates_pct=100 * float(P.empate.mean()), n=len(por),
                               spearman=float(np.median([x['spearman'] for x in por])), ks=float(np.median([x['ks'] for x in por])), zona='', mediana_abs_residuo_bp=np.nan))
    return pd.DataFrame(linhas)

def pares_fora(pagos):
    """(papel, data) com pagamento que o fluxo não projeta (prêmio, resgate) ou não liquidado."""
    x = pagos[~pagos.liquidado | pagos.evento.str.upper().str.startswith(('PRÊMIO', 'RESGATE', 'PARTICIPA', 'EVENTO'))]
    return set(zip(x.papel, x.data))

def pla(base, dias, snd, agenda, cdi, ipca, excluir=(), liquidez=None, fora=()):
    """(por papel-dia, resumo). dias: saída de insumos(). excluir: papéis que o motor não reproduz (evento ou erro > 10 bp). liquidez: DataFrame por papel (faixa_papeis, faixa_valor)."""
    ds = sorted(dias); P = [pla_dia(a, b, dias[a], dias[b], snd, agenda, cdi, ipca, excluir, fora) for a, b in zip(ds[:-1], ds[1:])]
    P = [x for x in P if len(x)]; P = pd.concat(P, ignore_index=True) if P else pd.DataFrame()
    if not len(P): return P, pd.DataFrame()
    if liquidez is not None:
        for c in ('faixa_papeis', 'faixa_valor'): P[c] = P.papel.map(liquidez[c]).fillna('fora da data-base')
    return P, pla_resumo(P, len(ds))
