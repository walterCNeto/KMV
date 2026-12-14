"""Rodada da marcação (chamada por run_aplicacoes.py): monta os insumos de cada papel na data-base, converte os negócios em spread, repete o leave-one-out com a hierarquia
(gera a tabela de erros), marca os papéis e grava em saida/historico/:
  marcacao_<data>.csv, marcacao_distribuicao_<data>.csv e laudos_marcacao_<data>.txt; marcacao_insumos_/fluxos_/negocios_/curva_<data>.parquet (lidos pela calculadora do app);
  backtest_hierarquia_<data>.csv, backtest_hierarquia_resumo_<data>.csv e backtest_intragrupo_<data>.csv; e src/aplicacoes/tolerancias_marcacao.csv."""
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
                 taxa_indicativa=x.taxa_indicativa, pu_anbima=x.pu, duration=x.duration_anos, pu_par=np.nan, evento=ev.get(x.papel, ''), flags=[],
                 especie_snd=x.especie if isinstance(x.especie, str) else '')      # sem o preenchimento de `especie`: só herda recuperação quem tem espécie no SND
        try:
            inst, F = _linha_deb(x, S, A, data, dia, curva, cdi, ipca)
            r['pu_par'] = inst['saldo'] * inst['acumulado']; fluxos[x.papel] = F
            if not r['duration'] > 0: r['duration'] = mc.duration(F, curva, x.indexador)
        except (ValueError, KeyError) as e: r['flags'].append(str(e).strip("'"))
        if r['evento']: r['flags'].append(r['evento'])
        linhas.append(r)
    return linhas, fluxos

def papeis_cri_cra(t, data, curva, lgd, cpr=mc.CPR, cadastro=None):
    """cadastro (índice papel: indexador, taxa_emissao, vencimento, fonte): para os de 'Índice / Correção' em branco (cadastro_cri_cra.py)."""
    linhas, fluxos = [], {}
    for x in t.drop_duplicates('papel').itertuples():
        idx = x.indexador; flags = []
        y = x.taxa_indicativa; reg = None
        if idx == 'outro' and not str(x.indice).strip() and cadastro is not None and x.papel in cadastro.index:
            reg = cadastro.loc[x.papel]; idx = reg.indexador
            flags.append(f'índice em branco na ANBIMA: {idx} {reg.taxa_emissao:g}{"% do DI" if idx == "%DI" else "% a.a."} pelo {reg.fonte}')
            if idx != 'PRE': y = np.nan      # a taxa da ANBIMA desses papéis é um rendimento nominal: não é spread sobre o DI nem sobre o IPCA
        pu_par = x.pu / x.pct_par * 100 if x.pu > 0 and x.pct_par > 0 else np.nan
        pulverizado = not str(x.devedor).strip() or 'PULVERIZ' in str(x.devedor).upper()
        r = dict(papel=x.papel, tipo='CRI/CRA', emissor=x.devedor, cnpj=x.cnpj_emissor if isinstance(x.cnpj_emissor, str) else '', indexador=idx, incentivada=True, especie='quirografaria',
                 lgd=lgd['quirografaria'], vencimento=f'{x.vencimento:%d/%m/%Y}' if pd.notna(x.vencimento) else '', taxa_indicativa=y, pu_anbima=x.pu, duration=x.duration_anos, pu_par=pu_par,
                 evento='', flags=flags, especie_snd='', sem_vna=False, indice=str(x.indice).strip(), sem_indicativa=reg is not None and idx != 'PRE')
        try:
            if idx not in mc.IDX: raise ValueError('indexador não precificado' if str(x.indice).strip() else 'indexador não cadastrado')
            if x.pu > 0 and x.duration_anos > 0 and np.isfinite(y) and not pulverizado:
                F = preco.bullet(x.pu, x.duration_anos, idx, data, curva, y / 100); flags.append('fluxo equivalente na duration (sem cronograma público)')
            else:
                if pd.isna(x.vencimento): raise ValueError('sem vencimento')
                if not np.isfinite(pu_par):      # o PU negociado não tem como virar taxa: os negócios do papel ficam de fora
                    r['pu_par'] = pu_par = NOMINAL_SEM_VNA; r['sem_vna'] = True; flags.append('sem VNA público: PU sobre nominal de 1.000, negócios não convertidos')
                p, c = mc.termos(x.indice, idx) if reg is None else (reg.taxa_emissao / 100, 0.0) if idx == '%DI' else (1.0, reg.taxa_emissao / 100)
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
            elif cri_hist is not None and (dia_, papel) in cri_hist.index and p.get('sem_indicativa') != True:
                x = cri_hist.loc[(dia_, papel)]
                if x.pu > 0 and x.duration_anos > 0 and np.isfinite(x.taxa_indicativa): F = preco.bullet(x.pu, x.duration_anos, p.indexador, t, c, x.taxa_indicativa / 100)
            if F is None: F = fluxos[papel]
        except (ValueError, KeyError): continue
        if p.indexador not in mc.IDX or not p.duration > 0: continue
        for i, pu in zip(g.index, g.pu_medio): s[pos[i]] = mc.spread_de_pu(F, c, p.indexador, pu, p.duration)
        if t in taxas:      # indicativa do próprio dia, para medir o erro
            if p.tipo == 'debênture' and papel in taxas[t].index: y = taxas[t].loc[papel].taxa_indicativa
            elif p.tipo != 'debênture' and cri_hist is not None and (dia_, papel) in cri_hist.index and p.get('sem_indicativa') != True: y = cri_hist.loc[(dia_, papel)].taxa_indicativa
            else: y = np.nan
            if np.isfinite(y): ind.append(dict(papel=papel, data=dia_, spread_ind=1e4 * db.spread_credito(p.indexador, y, p.duration, c)))
    N['spread_bps'] = s
    default = set(I.index[I.em_default == True]) if 'em_default' in I else set()      # ficam sem spread: valem pelo PU
    return N[N.spread_bps.notna() | N.papel.isin(default)].reset_index(drop=True), pd.DataFrame(ind, columns=['papel', 'data', 'spread_ind'])

def erros_negocios(N, ind, P, n=mc.N_DIAS, filtro_bp=mc.FILTRO_BP, min_negocios=mc.MIN_NEGOCIOS):
    """Erros dos degraus 1 e 2 contra o que o mercado mostrou: (1) média filtrada dos negócios da janela terminada em cada dia do histórico − indicativa do dia; (2) média dos
    negócios do dia, sem filtro, − indicativa do dia; (2b) como (1), só com os intragrupo e o filtro em torno da mediana deles. (1) usa só os extragrupo."""
    I = P.set_index('papel'); G = {k: g for k, g in N.groupby('papel')}; E = []
    for x in ind.itertuples():
        g = G[x.papel]; p = I.loc[x.papel]; base = dict(classe=p.classe, faixa_papeis=p.faixa_papeis, faixa_valor=p.faixa_valor, papel=x.papel, data=x.data)
        hoje = g[g.data == x.data]
        E.append(dict(base, metodo='indicativa', erro_bp=x.spread_ind - mc.agrega_negocios(hoje[hoje.volume > 0])[0]))
        j = g[(g.data >= f'{mc.inicio_janela(x.data, n):%Y-%m-%d}') & (g.data <= x.data)]
        lados = [('negocios', j[j.classe == 'EXTRAGRUPO'] if 'classe' in j else j, x.spread_ind)]
        if 'classe' in j: lados.append(('intragrupo', j[j.classe == 'INTRAGRUPO'], None))
        for metodo, w, ref in lados:
            s, _, k, _ = mc.agrega_negocios(mc.filtra_negocios(w, ref, filtro_bp))
            if k >= min_negocios: E.append(dict(base, metodo=metodo, erro_bp=s - x.spread_ind))
    return pd.DataFrame(E, columns=['classe', 'metodo', 'faixa_papeis', 'faixa_valor', 'papel', 'data', 'erro_bp'])

# ------------------------------------------------------------------ backtest intragrupo × extragrupo × indicativa
def indicativas(P, dias, cri_hist):
    """Spread indicativo de cada papel em cada dia do histórico ANBIMA, tenha negociado ou não."""
    I = P[P.indexador.isin(mc.IDX) & (P.duration > 0)].drop_duplicates('papel').set_index('papel'); linhas = []
    for k, v in dias.items():
        dia = f'{k:%Y-%m-%d}'; c = juros.flat_forward(v['curva']); y = v['taxas'].drop_duplicates('papel').set_index('papel').taxa_indicativa
        if cri_hist is not None and len(cri_hist):
            z = cri_hist[cri_hist.data == dia].drop_duplicates('papel').set_index('papel').taxa_indicativa
            y = pd.concat([y, z[~z.index.isin(y.index) & z.index.isin(I.index[I.get('sem_indicativa', False) != True])]])
        for papel, taxa in y.items():
            if papel in I.index and np.isfinite(taxa):
                linhas.append(dict(papel=papel, data=dia, spread_ind=1e4 * db.spread_credito(I.indexador[papel], taxa, I.duration[papel], c)))
    return pd.DataFrame(linhas, columns=['papel', 'data', 'spread_ind'])

PRECOS = {'extra': '(i) só negócios extragrupo', 'intra': '(ii) só negócios intragrupo', 'ind': '(iii) indicativa ANBIMA da véspera', 'ind_dia': '(iii b) indicativa ANBIMA do próprio dia',
          'todos': '(iv) todos os negócios (regra anterior do degrau 1)'}

def backtest_intragrupo(N, ind, P, datas, n=mc.N_DIAS, filtro_bp=mc.FILTRO_BP, min_negocios=mc.MIN_NEGOCIOS):
    """Que preço acerta o negócio seguinte entre partes independentes? Para cada papel e dia t com negócios extragrupo, o dia t é escondido e o alvo é a média (por volume) dos
    extragrupo de t; prevê-se com (i) os extragrupo, (ii) os intragrupo e (iv) todos os dos n dias úteis até t−1 (filtro contra a indicativa de t−1 e mínimo de negócios) e (iii) a indicativa.
    Segunda leitura, como na faixa do degrau 1: média da janela até t, sem filtro, contra a indicativa de t. datas: dias do histórico ANBIMA. (por papel-dia)."""
    U = P[~P.em_default.astype(bool) & (P.evento == '') & (P.sem_vna != True)].drop_duplicates('papel').set_index('papel')
    ds = sorted(f'{pd.Timestamp(d):%Y-%m-%d}' for d in datas); ant = dict(zip(ds[1:], ds[:-1])); I = ind.set_index(['papel', 'data']).spread_ind.to_dict(); linhas = []
    N = N[N.spread_bps.notna() & (N.volume > 0) & N.papel.isin(U.index)]
    for papel, g in N.groupby('papel'):
        p = U.loc[papel]; lados = {'extra': g[g.classe == 'EXTRAGRUPO'], 'intra': g[g.classe == 'INTRAGRUPO'], 'todos': g}
        def media(x, ref):
            s, _, k, _ = mc.agrega_negocios(x if ref is None else mc.filtra_negocios(x, ref, filtro_bp))
            return s if k >= (1 if ref is None else min_negocios) else np.nan
        entre_ = lambda x, a, b: x[(x.data >= a) & (x.data <= b)]
        for t in sorted(set(lados['extra'].data)):
            base = dict(papel=papel, data=t, classe=p.classe)
            vespera = f'{pd.Timestamp(t) - pd.offsets.BDay(1):%Y-%m-%d}'; ini = f'{mc.inicio_janela(vespera, n):%Y-%m-%d}'
            ref = I.get((papel, ant.get(t)), np.nan); r = dict(base, alvo='negócio extragrupo do dia', real=mc.agrega_negocios(lados['extra'][lados['extra'].data == t])[0])
            for k, x in lados.items(): r[k] = media(entre_(x, ini, vespera), ref)
            r['ind'], r['ind_dia'] = ref, I.get((papel, t), np.nan); linhas.append(r)
        ini_de = lambda t: f'{mc.inicio_janela(t, n):%Y-%m-%d}'
        for t in ds:
            if (papel, t) not in I: continue
            r = dict(papel=papel, data=t, classe=p.classe, alvo='indicativa do dia', real=I[(papel, t)])
            for k, x in lados.items(): r[k] = media(entre_(x, ini_de(t), t), None)
            linhas.append(r)
    return pd.DataFrame(linhas, columns=['papel', 'data', 'classe', 'alvo', 'real', *PRECOS])

def resumo_intra(B):
    """Mediana e p90 de |preço − alvo| (bps) e viés mediano, por tratamento fiscal, na cobertura de cada preço e na amostra comum aos preços comparáveis."""
    linhas = []
    for (alvo, cls), g in B.groupby(['alvo', 'classe']):
        metodos = [k for k in PRECOS if g[k].notna().any()]
        for amostra, x in (('cobertura própria', g), ('comum', g.dropna(subset=metodos))):
            for k in metodos:
                e = (x[k] - x.real).dropna()
                if len(e): linhas.append(dict(alvo=alvo, classe=cls, amostra=amostra, preco=PRECOS[k], papeis=int(x.papel[x[k].notna()].nunique()), n=len(e),
                                              mediana_abs_bp=float(e.abs().median()), p90_abs_bp=float(e.abs().quantile(.9)), vies_mediano_bp=float(e.median())))
    return pd.DataFrame(linhas, columns=['alvo', 'classe', 'amostra', 'preco', 'papeis', 'n', 'mediana_abs_bp', 'p90_abs_bp', 'vies_mediano_bp'])

def intragrupo_por_tipo(N, data, n=mc.N_DIAS):
    """Volume na janela e fração intragrupo por tipo (DEB, CRI, CRA), sobre os negócios coletados."""
    if N is None or 'tipo' not in N: return pd.DataFrame(columns=['tipo', 'volume', 'pct_intragrupo'])
    x = N[(N.data >= f'{mc.inicio_janela(data, n):%Y-%m-%d}') & (N.data <= f'{pd.Timestamp(data):%Y-%m-%d}')]
    v = x.groupby('tipo').volume.sum(); i = x[x.classe == 'INTRAGRUPO'].groupby('tipo').volume.sum().reindex(v.index).fillna(0)
    return pd.DataFrame(dict(tipo=v.index, volume=v.values, pct_intragrupo=100 * i.values / v.values))

def recuperacoes(P, N, data):
    """Para os papéis em default: o % do PU par que cada um negociou e, para todos, o dos outros papéis do emissor da mesma espécie."""
    G = {k: g for k, g in N.groupby('papel')}; P = P.copy()
    v = [mc.pct_par_negociado(G.get(x.papel), x.pu_par, data) if x.em_default else (np.nan, 0.0) for x in P.itertuples()]
    P['pct_default'] = [a for a, _ in v]; P['vol_default'] = [b for _, b in v]
    w = [mc.recuperacao_emissor(P, x.raiz, x.papel, x.especie_snd) if x.em_default else (np.nan, '') for x in P.itertuples()]
    P['pct_par_emissor'] = [a for a, _ in w]; P['papeis_default'] = [b for _, b in w]
    return P

# ------------------------------------------------------------------ backtest da hierarquia
BT_METODOS = {'emissor': '(a) mesmo emissor', 'comp_orig': '(b) comparáveis sem filtro', 'comp': '(b) comparáveis com filtro', 'modelo': '(c) modelo', 'comb': '(4) combinação b + c',
              'curva': '(6) curva de spread', 'curva_emissor': '(6) curva, sem o próprio emissor', 'hier': 'hierarquia a partir do degrau 3'}

def base_curva(P, N, data):
    """Papéis marcados nos degraus 1 a 3, inclusive o 2b (sem default nem evento extraordinário): a base da curva de spread do degrau 6."""
    G = {k: g for k, g in N.groupby('papel')}; vazia = mc.carrega_tolerancias(''); linhas = []
    for x in P.to_dict('records'):
        if x['em_default'] or x['evento'] or not isinstance(x['grupo'], str) or not x['duration'] > 0: continue
        h = mc.hierarquia(x, G.get(x['papel']), vazia, data)
        if h['degrau'] in ('1', '2', '2b', '3') and np.isfinite(h['spread_bps']):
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
COLUNAS = ['data', 'papel', 'tipo', 'emissor', 'cnpj', 'indexador', 'classe', 'vencimento', 'duration', 'grau', 'setor', 'degrau', 'nivel_cpc46', 'nivel_cpc46_com_intragrupo', 'metodo', 'peso_comparaveis', 'peso_modelo', 'n_negocios',
           'dias_com_negocio', 'volume_janela', 'dias_extra', 'volume_extra', 'pct_intragrupo', 'celula_curva', 'n_celula', 'sem_vna',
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
    for c in ('nivel_cpc46', 'nivel_cpc46_com_intragrupo'): out[c] = out[c].astype('Int64')
    out['sem_vna'] = out.sem_vna == True
    return out

def distribuicao(M):
    """Papéis por degrau (método) e por nível do CPC 46, com os totais."""
    niv = M.nivel_cpc46.map(lambda v: 'sem nível' if pd.isna(v) else f'nível {int(v)}')
    t = pd.crosstab(M.metodo, niv, margins=True, margins_name='total')
    return t.rename_axis(columns=None).reset_index().rename(columns={'metodo': 'degrau'})

def excecoes_cadastro(M, N, data, n=mc.N_DIAS):
    """CRI/CRA que ficaram sem indexador, com o volume negociado na janela (N: negócios coletados), do maior para o menor."""
    c = M[M.metodo == mc.SEM_MARCACAO + 'indexador não cadastrado'][['papel', 'emissor']]
    if N is None: x = pd.DataFrame(columns=['papel', 'data', 'volume', 'classe'])
    else: x = N[(N.data >= f'{mc.inicio_janela(data, n):%Y-%m-%d}') & (N.data <= f'{pd.Timestamp(data):%Y-%m-%d}') & N.papel.isin(set(c.papel))]
    v = x.groupby('papel').volume.sum(); i = x[x.classe == 'INTRAGRUPO'].groupby('papel').volume.sum() if 'classe' in x else v.iloc[:0]
    c = c.assign(volume=c.papel.map(v).fillna(0.0).astype(float), intra=c.papel.map(i).fillna(0.0).astype(float))
    c['pct_intragrupo'] = 100 * c.intra / c.volume.where(c.volume > 0)
    return c.drop(columns='intra').sort_values(['volume', 'papel'], ascending=[False, True]).reset_index(drop=True)

def roda(base, hist, data, d, Rd, snd, agenda, dias, cri, N, E, r, lgd, z, C, porte, valor, cdi, ipca, tolerancias=mc.TOLERANCIAS, cadastro=None):
    """Tudo de uma data-base. agenda: com os eventos desde o início da janela de negócios. Devolve dict(marcacao, insumos, backtest, resumo, tolerancias, negocios)."""
    dia = dias[pd.Timestamp(data)]; curva = juros.flat_forward(dia['curva'])
    l1, f1 = papeis_debentures(d, Rd, snd, agenda, data, dia, curva, cdi, ipca, lgd)
    l2, f2 = papeis_cri_cra(cri, data, curva, lgd, cadastro=cadastro) if cri is not None else ([], {})
    intra = intragrupo_por_tipo(N, data); coletados = N
    fluxos = {**f2, **f1}
    P = completa(l1 + [x for x in l2 if x['papel'] not in {y['papel'] for y in l1}], E, curva, r, lgd, z, C, porte, valor)
    P = pares(P)
    f = os.path.join(base, 'saida', 'historico', cri_cra.HISTORICO)      # insumo: sempre do repositório, mesmo com a saída em outra pasta
    cri_hist = pd.read_parquet(f) if os.path.exists(f) else None
    if N is not None: N, ind = negocios_em_spread(N, P, fluxos, d, snd, agenda, data, dias, cri_hist, cdi, ipca)
    else: N, ind = pd.DataFrame(columns=['papel', 'data', 'spread_bps', 'volume', 'n_negocios']), pd.DataFrame(columns=['papel', 'data', 'spread_ind'])
    P = recuperacoes(P, N, data)
    BI = backtest_intragrupo(N, indicativas(P, dias, cri_hist), P, dias) if 'classe' in N else backtest_intragrupo(N.assign(classe=''), ind, P, dias)
    CS = base_curva(P, N, data)
    B, erros = backtest(P, d, E, r, lgd, z, porte, CS)
    T = mc.tabela_erros(pd.concat([erros, erros_negocios(N, ind, P)[erros.columns]], ignore_index=True))
    T.round(6).to_csv(tolerancias, index=False)
    M = marca_todos(P, fluxos, N, T, data, curva, curva_spread=CS)
    out = lambda nome, ext: os.path.join(hist, f'{nome}_{data}.{ext}')
    M.to_csv(out('marcacao', 'csv'), index=False)
    RI = resumo_intra(BI); exc = excecoes_cadastro(M, coletados, data)
    with open(out('laudos_marcacao', 'txt'), 'w', encoding='utf-8') as h:
        h.write('\n\n'.join([mc.resumo_laudos(M, intra, RI, exc)] + [mc.laudo(x, RI) for x in M.to_dict('records')]) + '\n')
    RI.to_csv(out('backtest_intragrupo', 'csv'), index=False)
    P.assign(flags=['; '.join(v) for v in P['flags']]).to_parquet(out('marcacao_insumos', 'parquet'), index=False)
    F = pd.concat([v[['data', 't', 'saldo_antes', 'juros', 'amortizacao', 'total']].assign(papel=k) for k, v in fluxos.items()], ignore_index=True)
    F.to_parquet(out('marcacao_fluxos', 'parquet'), index=False)
    N.to_parquet(out('marcacao_negocios', 'parquet'), index=False)
    CS.to_parquet(out('marcacao_curva', 'parquet'), index=False)
    distribuicao(M).to_csv(out('marcacao_distribuicao', 'csv'), index=False)
    BR = backtest_resumo(B); B.to_csv(out('backtest_hierarquia', 'csv'), index=False); BR.to_csv(out('backtest_hierarquia_resumo', 'csv'), index=False)
    return dict(marcacao=M, insumos=P, backtest=B, resumo=BR, tolerancias=T, negocios=N, curva_spread=CS, intragrupo=RI, intragrupo_tipo=intra, excecoes=exc)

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
    p('Preço intragrupo × extragrupo × indicativa (|erro| em bps de spread):'); tab(o['intragrupo'])
    p('Fração intragrupo do volume na janela, por tipo:'); tab(o['intragrupo_tipo'])
    p(f'Exceções: {len(o["excecoes"])} CRI/CRA sem indexador, por volume na janela:'); tab(o['excecoes'])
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
