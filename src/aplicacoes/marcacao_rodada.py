"""Rodada da marcação (chamada por run_aplicacoes.py): monta os insumos de cada papel na data-base, converte os negócios em spread, repete o leave-one-out com a hierarquia
(gera a tabela de erros), marca os papéis e grava em saida/historico/:
  marcacao_<data>.csv, marcacao_distribuicao_<data>.csv e laudos_marcacao_<data>.txt; marcacao_insumos_/fluxos_/negocios_/curva_<data>.parquet (lidos pela calculadora do app);
  backtest_hierarquia_<data>.csv e backtest_hierarquia_resumo_<data>.csv; e src/aplicacoes/tolerancias_marcacao.csv."""
import os
import numpy as np, pandas as pd
from aplicacoes import calibra_spread as cal, consistencia as cons, cri_cra, debentures as db, juros, marcacao as mc, preco

JANELA_NEGOCIOS = 20      # dias úteis convertidos em spread (teto do n da calculadora)
NOMINAL_SEM_VNA = 1000.0
ARQUIVOS = ('marcacao_insumos', 'marcacao_fluxos', 'marcacao_negocios', 'marcacao_curva')

# ------------------------------------------------------------------ papéis
def _emissores(E):
    por_raiz = {}
    for x in E.itertuples(): por_raiz.setdefault(mc.raiz(x.cnpj), x)
    return por_raiz

def _linha_deb(x, snd, A, data, dia, curva, cdi, ipca):
    """(instrumento, fluxo) de uma debênture na data; ValueError sem cadastro ou fluxo."""
    if x.indexador not in mc.IDX: raise ValueError('indexador não precificado')
    if x.papel not in snd.index or x.papel not in A: raise ValueError('sem cadastro ou agenda no SND')
    return cons.monta_instrumento(x, snd.loc[x.papel], A[x.papel], data, dia, cdi, ipca, curva)

def papeis_debentures(d, Rd, snd, agenda, data, dia, curva, cdi, ipca, lgd):
    S = snd.drop_duplicates('papel').set_index('papel'); A = {k: g for k, g in agenda.groupby('papel')}
    ev = Rd.set_index('papel').evento.to_dict(); linhas, fluxos = [], {}
    for x in d.drop_duplicates('papel').itertuples():
        esp = x.especie if isinstance(x.especie, str) else 'quirografaria'
        r = dict(papel=x.papel, tipo='debênture', emissor=x.emissor, cnpj=x.cnpj_emissor, indexador=x.indexador, incentivada=bool(x.incentivada), especie=esp, lgd=lgd[esp], vencimento=x.vencimento,
                 taxa_indicativa=x.taxa_indicativa, pu_anbima=x.pu, duration=x.duration_anos, pu_par=np.nan, evento=ev.get(x.papel, ''), flags=[])
        try:
            inst, F = _linha_deb(x, S, A, data, dia, curva, cdi, ipca)
            r['pu_par'] = inst['saldo'] * inst['acumulado']; fluxos[x.papel] = F
            if not r['duration'] > 0: r['duration'] = mc.duration(F, curva, x.indexador)
        except (ValueError, KeyError) as e: r['flags'].append(str(e).strip("'"))
        if r['evento']: r['flags'].append(r['evento'])
        linhas.append(r)
    return linhas, fluxos

def papeis_cri_cra(t, data, curva, lgd, cpr=mc.CPR):
    linhas, fluxos = [], {}
    for x in t.drop_duplicates('papel').itertuples():
        idx = x.indexador; flags = []
        y = x.taxa_indicativa
        pu_par = x.pu / x.pct_par * 100 if x.pu > 0 and x.pct_par > 0 else np.nan
        pulverizado = not str(x.devedor).strip() or 'PULVERIZ' in str(x.devedor).upper()
        r = dict(papel=x.papel, tipo='CRI/CRA', emissor=x.devedor, cnpj=x.cnpj_emissor if isinstance(x.cnpj_emissor, str) else '', indexador=idx, incentivada=True, especie='quirografaria',
                 lgd=lgd['quirografaria'], vencimento=f'{x.vencimento:%d/%m/%Y}' if pd.notna(x.vencimento) else '', taxa_indicativa=y, pu_anbima=x.pu, duration=x.duration_anos, pu_par=pu_par,
                 evento='', flags=flags, sem_vna=False, indice=str(x.indice).strip())
        try:
            if idx not in mc.IDX: raise ValueError('indexador não precificado' if str(x.indice).strip() else 'indexador não cadastrado')
            if x.pu > 0 and x.duration_anos > 0 and np.isfinite(y) and not pulverizado:
                F = preco.bullet(x.pu, x.duration_anos, idx, data, curva, y / 100); flags.append('fluxo equivalente na duration (sem cronograma público)')
            else:
                if pd.isna(x.vencimento): raise ValueError('sem vencimento')
                if not np.isfinite(pu_par):      # o PU negociado não tem como virar taxa: os negócios do papel ficam de fora
                    r['pu_par'] = pu_par = NOMINAL_SEM_VNA; r['sem_vna'] = True; flags.append('sem VNA público: PU sobre nominal de 1.000, negócios não convertidos')
                p, c = mc.termos(x.indice, idx)
                F = mc.cronograma(pu_par, data, x.vencimento, idx, curva, c, p, cpr if pulverizado else 0.0, amortiza=pulverizado, meses=1 if pulverizado else 6)
                flags.append(f'cronograma sintético mensal com CPR {100 * cpr:.0f}% a.a.' if pulverizado else 'cronograma sintético semestral (bullet)')
            fluxos[x.papel] = F
            if not r['duration'] > 0: r['duration'] = mc.duration(F, curva, idx)
        except (ValueError, KeyError) as e: flags.append(str(e).strip("'"))
        linhas.append(r)
    return linhas, fluxos

def completa(linhas, E, curva, r, lgd, z, C, porte, valor):
    """Junta o emissor (setor, grau, default), o spread indicativo, o spread do modelo e a faixa de liquidez. valor: {cnpj do KMV: valor de mercado}."""
    P = pd.DataFrame(linhas); por_raiz = _emissores(E)
    P['raiz'] = P.cnpj.map(mc.raiz).where(lambda s: s.str.len() == 8, '')
    e = P.raiz.map(por_raiz.get)
    for col, atr, vazio in (('cnpj_kmv', 'cnpj', None), ('setor', 'setor', None), ('grau', 'grau', None), ('em_default', 'em_default', False)):
        P[col] = [getattr(v, atr) if v is not None else vazio for v in e]
    P['em_default'] = P.em_default.astype(bool); P['classe'] = [mc.classe(i) for i in P.incentivada]; P['grupo'] = P.indexador.map(cal.GRUPOS)
    P['spread_ind'] = [1e4 * db.spread_credito(i, y, t, curva) if i in mc.IDX else np.nan for i, y, t in zip(P.indexador, P.taxa_indicativa, P.duration)]
    m = P.cnpj_kmv.notna() & P.grupo.notna() & (P.duration > 0)
    x = P[m].rename(columns={'duration': 'duration_anos'}).assign(spread_mercado=lambda t: (t.spread_ind / 1e4).fillna(0.01))
    P['s_modelo'] = np.nan
    if len(x): P.loc[m, 's_modelo'] = cal.aplica(x, E, r, lgd, z, C, porte).spread_modelo_bps.values
    n = P[P.raiz != ''].groupby('raiz').size()
    P['papeis_emissor'] = P.raiz.map(n).fillna(1).astype(int)
    P['faixa_papeis'] = [cons.faixa_papeis(k) for k in P.papeis_emissor]
    P['valor_mercado'] = pd.to_numeric(P.cnpj_kmv.map(valor), errors='coerce')
    ok = universo_mask(P) & (P.classe == 'tributado')
    cortes = cons.cortes_valor(P.valor_mercado[ok])
    P['faixa_valor'] = [cons.faixa_valor(v, cortes) for v in P.valor_mercado]
    return P

def universo_mask(P):
    """Papéis que servem de comparação (e de teste no backtest): com spread indicativo, sem evento extraordinário, emissor identificado e fora de default."""
    return P.spread_ind.notna() & (P.evento == '') & ~P.em_default & (P.duration > 0) & (P.raiz != '') & P.grupo.notna()

def pares(P):
    """spread de mesmo emissor e dos comparáveis de cada papel (o próprio papel escondido)."""
    U = P[universo_mask(P)]; A, B = [], []
    for alvo in P.to_dict('records'):
        ok = alvo['grupo'] == alvo['grupo'] and alvo['duration'] > 0      # sem indexador ou duration não há par
        A.append(mc.mesmo_emissor(U, alvo) if ok else (np.nan, 0, np.nan)); B.append(mc.comparaveis(U, alvo) if ok else (np.nan, 0, np.nan))
    P = P.copy()
    P[['s_emissor', 'n_emissor', 'd_emissor']] = pd.DataFrame(A, index=P.index); P[['s_comp', 'n_comp', 'd_comp']] = pd.DataFrame(B, index=P.index)
    return P

# ------------------------------------------------------------------ negócios em spread
def negocios_em_spread(N, P, fluxos, d, snd, agenda, data, dias, cri_hist, cdi, ipca, janela=JANELA_NEGOCIOS):
    """Cada linha de negócios (papel, dia) vira spread: o fluxo do papel no dia do negócio (curva e VNA daquele dia; sem a curva do dia, a mais próxima) resolvido no PU negociado.
    Devolve também os spreads indicativos de cada dia do histórico: (negocios, indicativas)."""
    N = N[(N.data >= f'{mc.inicio_janela(data, janela):%Y-%m-%d}') & (N.data <= data) & N.papel.isin(set(P.papel)) & (N.pu_medio > 0)].copy()
    S = snd.drop_duplicates('papel').set_index('papel'); A = {k: g for k, g in agenda.groupby('papel')}
    base = d.drop_duplicates('papel').set_index('papel'); I = P.set_index('papel'); ds = sorted(dias)
    curvas = {k: juros.flat_forward(v['curva']) for k, v in dias.items()}
    proximo = lambda t: min(ds, key=lambda k: abs((k - t).days))
    taxas = {k: v['taxas'].drop_duplicates('papel').set_index('papel') for k, v in dias.items()}
    cri_hist = cri_hist.drop_duplicates(['data', 'papel']).set_index(['data', 'papel']) if cri_hist is not None else None
    s = np.full(len(N), np.nan); ind = []; pos = {k: i for i, k in enumerate(N.index)}
    linha = lambda x, p: next(x.to_frame().T.rename_axis('papel').reset_index().itertuples())
    for (papel, dia_), g in N.groupby(['papel', 'data']):
        p = I.loc[papel]
        if p.get('sem_vna') == True or p.get('em_default') == True: continue      # default não usa spread
        t = pd.Timestamp(dia_); k = t if t in curvas else proximo(t); c = curvas[k]; F = None
        try:
            if p.tipo == 'debênture':
                x = taxas[t].loc[papel] if t in taxas and papel in taxas[t].index else base.loc[papel].copy()
                if t not in taxas or papel not in taxas[t].index: x['pu'] = np.nan; x['pct_par'] = np.nan
                _, F = _linha_deb(linha(x, papel), S, A, t, dias[k], c, cdi, ipca)
            elif cri_hist is not None and (dia_, papel) in cri_hist.index:
                x = cri_hist.loc[(dia_, papel)]
                if x.pu > 0 and x.duration_anos > 0 and np.isfinite(x.taxa_indicativa): F = preco.bullet(x.pu, x.duration_anos, p.indexador, t, c, x.taxa_indicativa / 100)
            if F is None: F = fluxos[papel]
        except (ValueError, KeyError): continue
        if p.indexador not in mc.IDX or not p.duration > 0: continue
        for i, pu in zip(g.index, g.pu_medio): s[pos[i]] = mc.spread_de_pu(F, c, p.indexador, pu, p.duration)
        if t in taxas:      # indicativa do próprio dia, para medir o erro
            if p.tipo == 'debênture' and papel in taxas[t].index: y = taxas[t].loc[papel].taxa_indicativa
            elif p.tipo != 'debênture' and cri_hist is not None and (dia_, papel) in cri_hist.index: y = cri_hist.loc[(dia_, papel)].taxa_indicativa
            else: y = np.nan
            if np.isfinite(y): ind.append(dict(papel=papel, data=dia_, spread_ind=1e4 * db.spread_credito(p.indexador, y, p.duration, c)))
    N['spread_bps'] = s
    default = set(I.index[I.em_default == True]) if 'em_default' in I else set()      # ficam sem spread: valem pelo PU
    return N[N.spread_bps.notna() | N.papel.isin(default)].reset_index(drop=True), pd.DataFrame(ind, columns=['papel', 'data', 'spread_ind'])

def erros_negocios(N, ind, P, n=mc.N_DIAS, filtro_bp=mc.FILTRO_BP, min_negocios=mc.MIN_NEGOCIOS):
    """Erros dos degraus 1 e 2 contra o que o mercado mostrou: (1) média filtrada dos negócios da janela terminada em cada dia do histórico − indicativa do dia; (2) média dos
    negócios do dia, sem filtro, − indicativa do dia."""
    I = P.set_index('papel'); G = {k: g for k, g in N.groupby('papel')}; E = []
    for x in ind.itertuples():
        g = G[x.papel]; p = I.loc[x.papel]; base = dict(classe=p.classe, faixa_papeis=p.faixa_papeis, faixa_valor=p.faixa_valor, papel=x.papel, data=x.data)
        hoje = g[g.data == x.data]
        E.append(dict(base, metodo='indicativa', erro_bp=x.spread_ind - mc.agrega_negocios(hoje[hoje.volume > 0])[0]))
        w = mc.filtra_negocios(g[(g.data >= f'{mc.inicio_janela(x.data, n):%Y-%m-%d}') & (g.data <= x.data)], x.spread_ind, filtro_bp)
        s, _, k, _ = mc.agrega_negocios(w)
        if k >= min_negocios: E.append(dict(base, metodo='negocios', erro_bp=s - x.spread_ind))
    return pd.DataFrame(E, columns=['classe', 'metodo', 'faixa_papeis', 'faixa_valor', 'papel', 'data', 'erro_bp'])

# ------------------------------------------------------------------ backtest da hierarquia
BT_METODOS = {'emissor': '(a) mesmo emissor', 'comp_orig': '(b) comparáveis sem filtro', 'comp': '(b) comparáveis com filtro', 'modelo': '(c) modelo', 'comb': '(4) combinação b + c',
              'curva': '(6) curva de spread', 'curva_emissor': '(6) curva, sem o próprio emissor', 'hier': 'hierarquia a partir do degrau 3'}

def base_curva(P, N, data):
    """Papéis marcados nos degraus 1 a 3 (sem default nem evento extraordinário): a base da curva de spread do degrau 6."""
    G = {k: g for k, g in N.groupby('papel')}; vazia = mc.carrega_tolerancias(''); linhas = []
    for x in P.to_dict('records'):
        if x['em_default'] or x['evento'] or not isinstance(x['grupo'], str) or not x['duration'] > 0: continue
        h = mc.hierarquia(x, G.get(x['papel']), vazia, data)
        if h['degrau'] in ('1', '2', '3') and np.isfinite(h['spread_bps']):
            linhas.append(dict({k: x[k] for k in ('papel', 'raiz', 'grupo', 'classe', 'grau', 'setor', 'duration')}, faixa_duration=mc.faixa_duration(x['duration']), spread_bps=h['spread_bps']))
    return pd.DataFrame(linhas, columns=mc.COLUNAS_CURVA)

def backtest(P, d, E, r, lgd, z, porte=None, curva_spread=None):
    """Leave-one-out a partir do degrau 3 (o próprio papel fica escondido: sem negócios e sem indicativa). (por papel, tabela de erros dos métodos).
    Os pesos da combinação de cada papel saem dos erros dos OUTROS emissores."""
    u = P[universo_mask(P)].copy()
    cols = ['papel', 'cnpj_emissor', 'cnpj_kmv', 'especie', 'incentivada', 'indexador', 'duration_anos', 'spread_mercado']
    alvo = u.assign(cnpj_emissor=u.cnpj, duration_anos=u.duration, spread_mercado=u.spread_ind / 1e4)
    alvo = alvo[alvo.cnpj_kmv.notna()][cols]
    base = d.copy(); base['cnpj_emissor'] = base.cnpj_emissor.fillna('')
    um = u.assign(cnpj_emissor=u.cnpj)
    u['pred_modelo'] = cons.por_modelo(um.assign(raiz=um.raiz), base, E, r, lgd, z, porte, aplica_em=alvo)
    U = P[universo_mask(P)]
    u['pred_emissor'] = [mc.mesmo_emissor(U, x)[0] for x in u.to_dict('records')]
    u['pred_comp'] = [mc.comparaveis(U, x)[0] for x in u.to_dict('records')]
    u['pred_comp_orig'] = [mc.comparaveis(U, x, filtro=False)[0] for x in u.to_dict('records')]
    u['pred_curva'] = [mc.spread_curva(curva_spread, x)[0] for x in u.to_dict('records')]
    u['pred_curva_emissor'] = [mc.spread_curva(curva_spread, x, sem_emissor=True)[0] for x in u.to_dict('records')]
    for m in ('emissor', 'comp', 'comp_orig', 'modelo', 'curva', 'curva_emissor'): u[f'erro_{m}'] = u[f'pred_{m}'] - u.spread_ind

    comum = u.erro_comp.notna() & u.erro_modelo.notna()
    longo = lambda T, m, col: T[['classe', 'faixa_papeis', 'faixa_valor']].assign(metodo=m, erro_bp=T[col])
    for col in ('peso_comp', 'peso_modelo'): u[col] = np.nan
    for rz, g in u.groupby('raiz'):      # pesos sem o próprio emissor
        o = u[comum & (u.raiz != rz)]
        T = mc.tabela_erros(pd.concat([longo(o, 'comparaveis_comum', 'erro_comp'), longo(o, 'modelo_comum', 'erro_modelo')], ignore_index=True))
        for i, x in g.iterrows():
            b, c = (mc.linha_faixa(T, x.classe, m, x.faixa_papeis, x.faixa_valor) for m in ('comparaveis_comum', 'modelo_comum'))
            u.loc[i, ['peso_comp', 'peso_modelo']] = mc.pesos(np.nan if b is None else b.mse, np.nan if c is None else c.mse, np.isfinite(x.pred_comp), np.isfinite(x.pred_modelo))
    comb = u.peso_comp * u.pred_comp.fillna(0) + u.peso_modelo * u.pred_modelo.fillna(0)
    u['pred_comb'] = comb.where(u.pred_comp.notna() | u.pred_modelo.notna())
    u['pred_hier'] = u.pred_emissor.fillna(u.pred_comb).fillna(u.pred_curva)
    u['degrau'] = np.select([u.pred_emissor.notna(), u.pred_comp.notna(), u.pred_modelo.notna(), u.pred_curva.notna()], ['3', '4', '5', '6'], '')
    for m in ('comb', 'hier'): u[f'erro_{m}'] = u[f'pred_{m}'] - u.spread_ind

    partes = [longo(u, 'emissor', 'erro_emissor'), longo(u, 'comparaveis', 'erro_comp'), longo(u, 'modelo', 'erro_modelo'), longo(u[u.pred_comp.notna()], 'combinacao', 'erro_comb'),
              longo(u[comum], 'comparaveis_comum', 'erro_comp'), longo(u[comum], 'modelo_comum', 'erro_modelo'), longo(u, 'curva', 'erro_curva')]
    cols = ['papel', 'tipo', 'emissor', 'cnpj', 'raiz', 'classe', 'indexador', 'duration', 'grau', 'setor', 'papeis_emissor', 'faixa_papeis', 'faixa_valor', 'spread_ind', 'degrau', 'peso_comp',
            'peso_modelo'] + [f'{p}_{m}' for p in ('pred', 'erro') for m in BT_METODOS]
    return u[cols].reset_index(drop=True), pd.concat(partes, ignore_index=True)

def backtest_resumo(B):
    """Mediana e p90 do |erro| por método, por degrau da hierarquia e por faixa de liquidez, na cobertura de cada método e na amostra comum a (b) com filtro e (c)."""
    linhas = []
    for cls, Bc in B.groupby('classe'):
        amostras = (('cobertura própria', Bc), ('comum (b com filtro e c)', Bc[Bc.erro_comp.notna() & Bc.erro_modelo.notna()]))
        for amostra, x in amostras:
            for corte, col in (('total', None), ('degrau', 'degrau'), ('papéis do emissor', 'faixa_papeis'), ('valor de mercado', 'faixa_valor')):
                for faixa_, g in ([('todos', x)] if col is None else x.groupby(col)):
                    for m, nome in BT_METODOS.items():
                        e = g[f'erro_{m}'].dropna().abs()
                        if len(e): linhas.append(dict(classe=cls, amostra=amostra, corte=corte, faixa=str(faixa_), metodo=nome, n=len(e), mediana_abs_bp=e.median(), p90_abs_bp=e.quantile(.9)))
    return pd.DataFrame(linhas)

# ------------------------------------------------------------------ marcação
COLUNAS = ['data', 'papel', 'tipo', 'emissor', 'cnpj', 'indexador', 'classe', 'vencimento', 'duration', 'grau', 'setor', 'degrau', 'nivel_cpc46', 'metodo', 'peso_comparaveis', 'peso_modelo', 'n_negocios',
           'dias_com_negocio', 'volume_janela', 'pct_intragrupo', 'celula_curva', 'n_celula', 'sem_vna',
           'n_comparaveis', 'n_emissor', 'dispersao_bps', 'spread_bps', 'taxa_pct', 'taxa_pct_di', 'taxa_di_mais', 'pu', 'pu_par', 'pct_par', 'p90_bps', 'pu_min', 'pu_max', 'faixa_pu',
           'pu_modelo', 'dif_modelo_pu', 'dif_modelo_bps', 'faixa_papeis', 'faixa_valor', 'flags']

def marca_todos(P, fluxos, N, T, data, curva, **par):
    G = {k: g for k, g in N.groupby('papel')}; linhas = []
    for x in P.to_dict('records'):
        m = mc.marca(x, fluxos.get(x['papel']), curva, G.get(x['papel']), T, data, **par)
        r = dict(x, data=data, **m); flags = list(x['flags']) if isinstance(x['flags'], list) else [x['flags']] if x['flags'] else []
        if m['aviso']: flags.append(m['aviso'])
        r['flags'] = '; '.join(flags); linhas.append(r)
    out = pd.DataFrame(linhas).reindex(columns=COLUNAS)
    out['nivel_cpc46'] = out.nivel_cpc46.astype('Int64'); out['sem_vna'] = out.sem_vna == True
    return out

def distribuicao(M):
    """Papéis por degrau (método) e por nível do CPC 46, com os totais."""
    niv = M.nivel_cpc46.map(lambda v: 'sem nível' if pd.isna(v) else f'nível {int(v)}')
    t = pd.crosstab(M.metodo, niv, margins=True, margins_name='total')
    return t.rename_axis(columns=None).reset_index().rename(columns={'metodo': 'degrau'})

def roda(base, hist, data, d, Rd, snd, agenda, dias, cri, N, E, r, lgd, z, C, porte, valor, cdi, ipca, tolerancias=mc.TOLERANCIAS):
    """Tudo de uma data-base. agenda: com os eventos desde o início da janela de negócios. Devolve dict(marcacao, insumos, backtest, resumo, tolerancias, negocios)."""
    dia = dias[pd.Timestamp(data)]; curva = juros.flat_forward(dia['curva'])
    l1, f1 = papeis_debentures(d, Rd, snd, agenda, data, dia, curva, cdi, ipca, lgd)
    l2, f2 = papeis_cri_cra(cri, data, curva, lgd) if cri is not None else ([], {})
    fluxos = {**f2, **f1}
    P = completa(l1 + [x for x in l2 if x['papel'] not in {y['papel'] for y in l1}], E, curva, r, lgd, z, C, porte, valor)
    P = pares(P)
    f = os.path.join(hist, cri_cra.HISTORICO); cri_hist = pd.read_parquet(f) if os.path.exists(f) else None
    if N is not None: N, ind = negocios_em_spread(N, P, fluxos, d, snd, agenda, data, dias, cri_hist, cdi, ipca)
    else: N, ind = pd.DataFrame(columns=['papel', 'data', 'spread_bps', 'volume', 'n_negocios']), pd.DataFrame(columns=['papel', 'data', 'spread_ind'])
    CS = base_curva(P, N, data)
    B, erros = backtest(P, d, E, r, lgd, z, porte, CS)
    T = mc.tabela_erros(pd.concat([erros, erros_negocios(N, ind, P)[erros.columns]], ignore_index=True))
    T.round(6).to_csv(tolerancias, index=False)
    M = marca_todos(P, fluxos, N, T, data, curva, curva_spread=CS)
    out = lambda nome, ext: os.path.join(hist, f'{nome}_{data}.{ext}')
    M.to_csv(out('marcacao', 'csv'), index=False)
    with open(out('laudos_marcacao', 'txt'), 'w', encoding='utf-8') as h: h.write('\n\n'.join(mc.laudo(x) for x in M.to_dict('records')) + '\n')
    P.assign(flags=['; '.join(v) for v in P['flags']]).to_parquet(out('marcacao_insumos', 'parquet'), index=False)
    F = pd.concat([v[['data', 't', 'saldo_antes', 'juros', 'amortizacao', 'total']].assign(papel=k) for k, v in fluxos.items()], ignore_index=True)
    F.to_parquet(out('marcacao_fluxos', 'parquet'), index=False)
    N.to_parquet(out('marcacao_negocios', 'parquet'), index=False)
    CS.to_parquet(out('marcacao_curva', 'parquet'), index=False)
    distribuicao(M).to_csv(out('marcacao_distribuicao', 'csv'), index=False)
    BR = backtest_resumo(B); B.to_csv(out('backtest_hierarquia', 'csv'), index=False); BR.to_csv(out('backtest_hierarquia_resumo', 'csv'), index=False)
    return dict(marcacao=M, insumos=P, backtest=B, resumo=BR, tolerancias=T, negocios=N, curva_spread=CS)

def relatorio(o, p, tab, carteira_ids=None):
    """Seções do relatório: backtest da hierarquia, exemplos e distribuição por degrau e nível CPC 46."""
    BR, M, B = o['resumo'], o['marcacao'], o['backtest']
    p('\n== 12. Backtest da hierarquia (leave-one-out a partir do degrau 3; |erro| em bps de spread) ==')
    for cls in BR.classe.unique():
        p(f'{cls}: {int((B.classe == cls).sum())} papéis; degraus {B[B.classe == cls].degrau.value_counts().sort_index().to_dict()}')
        for amostra in BR.amostra.unique():
            p(f'  amostra: {amostra}'); tab(BR[(BR.classe == cls) & (BR.amostra == amostra) & (BR.corte == 'total')][['metodo', 'n', 'mediana_abs_bp', 'p90_abs_bp']])
        for corte in ('degrau', 'papéis do emissor', 'valor de mercado'):
            p(f'  por {corte} (cobertura própria):'); tab(BR[(BR.classe == cls) & (BR.amostra == 'cobertura própria') & (BR.corte == corte)][['faixa', 'metodo', 'n', 'mediana_abs_bp', 'p90_abs_bp']])
    p('\n== 13. Marcação a mercado ==')
    conv = o['negocios'].dropna(subset=['spread_bps']); p(f'{len(M)} papéis; negócios convertidos em spread: {len(conv)} linhas de {conv.papel.nunique()} papéis')
    T = o['tolerancias']; p('p90 do |erro| por método (todas as faixas; degraus 1 e 2 contra a indicativa e os negócios):')
    tab(T[(T.faixa_papeis == 'todas') & (T.faixa_valor == 'todas')])
    p('Distribuição por degrau e nível CPC 46 (todos os papéis):'); tab(distribuicao(M))
    if carteira_ids is not None:
        c = M[M.papel.isin(carteira_ids)]
        p(f'Carteira consolidada ({len(c)} títulos):'); tab(distribuicao(c))
    p('10 exemplos:'); tab(exemplos(M)[['papel', 'tipo', 'indexador', 'taxa_pct', 'taxa_pct_di', 'pu', 'pct_par', 'metodo', 'nivel_cpc46', 'p90_bps', 'faixa_pu', 'dif_modelo_bps']])

def exemplos(M, n=10):
    """Debêntures, CRA e CRI cobrindo os degraus e indexadores, o de mais negócios primeiro em cada grupo."""
    x = M[M.degrau != ''].sort_values(['n_negocios', 'papel'], ascending=[False, True])
    seg = np.where(x.tipo == 'debênture', 'debênture', np.where(x.papel.str.startswith('CRA'), 'CRA', 'CRI'))
    x = x.assign(seg=seg)
    g = x.groupby(['degrau', 'seg'], sort=True).head(1)
    g = pd.concat([g[g.seg != 'debênture'].groupby('seg').head(2), g[g.seg == 'debênture']])      # CRA e CRI sempre presentes
    resto = x[~x.papel.isin(g.papel)].groupby(['seg', 'indexador']).head(1)
    return pd.concat([g, resto]).head(n).drop(columns='seg').sort_values(['tipo', 'degrau'], ascending=[False, True])
