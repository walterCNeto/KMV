"""Balanços e DRE da CVM (ITR/DFP) para os escores contábeis: de-para de contas (src/escores_contas.csv), tabela larga por companhia × balanço,
DRE em 12 meses (TTM) e consulta point-in-time (um balanço só vale a partir do DT_RECEB). Só funções sobre DataFrames; a leitura dos CSVs fica em build_cvm.py."""
import os, unicodedata
import numpy as np, pandas as pd

CONTAS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'escores_contas.csv')
PLANO_PADRAO, PLANO_FIN = 'padrao', 'financeiro'
# contas guardadas na leitura: as de 1º nível e estas, de níveis inferiores
CONTAS_EXTRAS = {'BPA': {'1.01.04', '1.02.01'}, 'BPP': {'2.03.04', '2.03.05'}, 'DRE': set()}
COLS_LONGO = ['doc', 'cnpj', 'dt_refer', 'versao', 'tipo', 'dem', 'ordem', 'dt_ini', 'dt_fim', 'cd', 'ds', 'valor']
FLUXOS = {'RECEITA': 'receita_ttm', 'EBIT': 'ebit_ttm', 'EBT': 'ebt_ttm', 'LL': 'll_ttm'}

def norm(s):
    """Minúsculas sem acentos (para casar descrições de contas)."""
    return unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower().strip() if isinstance(s, str) else ''

def de_para(path=CONTAS):
    return pd.read_csv(path, sep=';', dtype=str)

def mantem_conta(dem, cd):
    return cd.count('.') <= 1 or cd in CONTAS_EXTRAS[dem]

def _casa(L, c):
    """Linhas de L (com coluna dsn) que são a conta do de-para `c`: código (ou 1º nível '2.NN' para 'nivel1') e descrição."""
    cdm = L.cd.str.fullmatch(r'[23]\.\d\d') if c.cd_conta == 'nivel1' else (L.cd == c.cd_conta)
    return L[(L.dem == c.demonstracao) & cdm & L.dsn.str.contains(c.descricao_regex, regex=True)]

def _prepara(L):
    L = L.copy()
    L['dsn'] = L.ds.map({d: norm(d) for d in L.ds.unique()})
    for c in ('dt_refer', 'dt_ini', 'dt_fim'): L[c] = pd.to_datetime(L[c])
    L['valor'] = L.valor.astype(float); L['versao'] = L.versao.astype(int)
    return L

CHAVE = ['doc', 'cnpj', 'dt_refer', 'tipo']

def contas_balanco(L, tab):
    """Pivot das contas de BPA/BPP (ordem ÚLTIMO) por balanço, e o plano de cada um ('padrao' ou 'financeiro')."""
    S = L[L.dem.isin(['BPA', 'BPP']) & (L.ordem == 'ULT')]
    # plano padrão: 1.01 = Ativo Circulante, 2.01 = Passivo Circulante, 2.02 = Passivo Não Circulante e 2.03 = Patrimônio Líquido; o resto (plano das
    # instituições financeiras, plano antigo dos bancos com "Passivo Exigível a Longo Prazo" e PL em 2.05) é tratado como plano financeiro
    ok = [(('BPA', '1.01'), lambda x: x == 'ativo circulante'), (('BPP', '2.01'), lambda x: x == 'passivo circulante'),
          (('BPP', '2.02'), lambda x: x == 'passivo nao circulante'), (('BPP', '2.03'), lambda x: x.startswith('patrimonio liquido'))]
    pad = None
    for (dem, cd), f in ok:
        k = S[(S.dem == dem) & (S.cd == cd) & S.dsn.map(f)][CHAVE].drop_duplicates()
        pad = k if pad is None else pad.merge(k, on=CHAVE)
    pad = pad.assign(plano=PLANO_PADRAO)
    base = S[CHAVE].drop_duplicates().merge(pad, on=CHAVE, how='left'); base['plano'] = base.plano.fillna(PLANO_FIN)
    P = []
    for plano in (PLANO_PADRAO, PLANO_FIN):
        Sp = S.merge(base[base.plano == plano][CHAVE], on=CHAVE)
        for _, c in tab[(tab.plano == plano) & tab.demonstracao.isin(['BPA', 'BPP'])].iterrows():
            P.append(_casa(Sp, c).drop_duplicates(CHAVE)[CHAVE + ['valor']].assign(comp=c.componente))
    P = pd.concat(P) if P else pd.DataFrame(columns=CHAVE + ['valor', 'comp'])
    W = base.merge(P.pivot_table(index=CHAVE, columns='comp', values='valor', aggfunc='first').reset_index(), on=CHAVE, how='left')
    for k in ('AT', 'AC', 'EST', 'RLP', 'PC', 'PNC', 'PL', 'RES_LUCROS', 'LUC_ACUM'):
        if k not in W: W[k] = np.nan
    both = W[['RES_LUCROS', 'LUC_ACUM']]
    W['LUCROS_RET'] = np.where(both.notna().any(axis=1), both.fillna(0).sum(axis=1), np.nan)  # lucros retidos = reservas de lucros + lucros/prejuízos acumulados
    return W

def _por_ordem(R, ordem, nome):
    """Para cada balanço e componente: o período mais longo (YTD) da ordem dada, e o de ~3 meses (trimestre) se houver."""
    x = R[R.ordem == ordem].copy(); x['m'] = ((x.dt_fim - x.dt_ini).dt.days / 30.44).round().astype(int)
    x = x.sort_values(CHAVE + ['comp', 'm', 'cd'])  # empate de duração: vale a conta de maior código
    ytd = x.drop_duplicates(CHAVE + ['comp'], keep='last').rename(columns={'valor': nome, 'm': nome + '_meses', 'dt_ini': nome + '_ini'})
    ytd = ytd[CHAVE + ['comp', nome, nome + '_meses', nome + '_ini']]
    tri = x[(x.m >= 2) & (x.m <= 4)].drop_duplicates(CHAVE + ['comp'], keep='last').rename(columns={'valor': 'tri'})[CHAVE + ['comp', 'tri']]
    return ytd, tri

def dre_balanco(L, tab, plano_de):
    """YTD, YTD do ano anterior (PENÚLTIMO) e trimestre de cada fluxo da DRE por balanço (formato largo: um bloco de colunas por componente)."""
    R = L[L.dem == 'DRE'].merge(plano_de, on=CHAVE)
    partes = []
    for plano in (PLANO_PADRAO, PLANO_FIN):
        for _, c in tab[(tab.plano == plano) & (tab.demonstracao == 'DRE')].iterrows():
            partes.append(_casa(R[R.plano == plano], c).assign(comp=c.componente))
    R = pd.concat(partes) if partes else R.iloc[:0].assign(comp=None)
    u, t = _por_ordem(R, 'ULT', 'ytd'); a, _ = _por_ordem(R, 'PEN', 'ytd_ant')
    D = u.merge(a[CHAVE + ['comp', 'ytd_ant']], on=CHAVE + ['comp'], how='left').merge(t, on=CHAVE + ['comp'], how='left')
    return D

def ttm_serie(ytd, meses_ytd, ytd_ant, fy_anterior):
    """DRE em 12 meses: DFP do exercício anterior + acumulado atual − acumulado do mesmo período do ano anterior; se o acumulado já cobre 12 meses (DFP),
    é o próprio valor. NaN se faltar algum termo."""
    out = fy_anterior + ytd - ytd_ant
    return pd.Series(np.where(meses_ytd == 12, ytd, out), index=ytd.index)

def monta_larga(L, H, tab=None):
    """Tabela larga, uma linha por (doc, cnpj, dt_refer) na última versão: contas do balanço, DRE TTM, LL do trimestre e dt_receb.
    L: linhas longas (COLS_LONGO); H: cabeçalho (doc, cnpj, dt_refer, versao, dt_receb e, se houver, qt_on, qt_pn)."""
    tab = de_para() if tab is None else tab
    H = H.copy(); H['versao'] = H.versao.astype(int); H['dt_refer'] = pd.to_datetime(H.dt_refer)
    H = H[H.versao == H.groupby(['doc', 'cnpj', 'dt_refer']).versao.transform('max')].drop_duplicates(['doc', 'cnpj', 'dt_refer'])
    L = _prepara(L).merge(H[['doc', 'cnpj', 'dt_refer', 'versao', 'dt_receb']], on=['doc', 'cnpj', 'dt_refer', 'versao'])
    con = L[(L.dem == 'BPA') & (L.tipo == 'con')][['doc', 'cnpj', 'dt_refer']].drop_duplicates().assign(_con=True)  # consolidado quando existe; senão individual
    L = L.merge(con, on=['doc', 'cnpj', 'dt_refer'], how='left'); L = L[L.tipo == np.where(L._con.notna(), 'con', 'ind')].drop(columns='_con')
    W = contas_balanco(L, tab)
    D = dre_balanco(L, tab, W[CHAVE + ['plano']])
    # DRE do exercício anterior (DFP, 12 meses) e do mesmo ITR do ano anterior (reserva do PENÚLTIMO)
    ini = D.groupby(CHAVE).ytd_ini.min().rename('ini').reset_index()
    for comp, nome in FLUXOS.items():
        d = D[D.comp == comp][CHAVE + ['ytd', 'ytd_meses', 'ytd_ant', 'tri']]
        W = W.merge(d.rename(columns={'ytd': f'_{nome}_ytd', 'ytd_meses': f'_{nome}_m', 'ytd_ant': f'_{nome}_ant', 'tri': f'_{nome}_tri'}), on=CHAVE, how='left')
    W = W.merge(ini, on=CHAVE, how='left')
    W['fy_dt'] = W.ini - pd.Timedelta(days=1); W['ano_ant'] = W.dt_refer - pd.DateOffset(years=1)
    for comp, nome in FLUXOS.items():
        anual = W[(W.doc == 'DFP') & (W[f'_{nome}_m'] == 12)][['cnpj', 'tipo', 'dt_refer', f'_{nome}_ytd']].rename(columns={'dt_refer': 'fy_dt', f'_{nome}_ytd': f'_{nome}_fy'})
        W = W.merge(anual, on=['cnpj', 'tipo', 'fy_dt'], how='left')
        itr_ant = W[W.doc == 'ITR'][['cnpj', 'tipo', 'dt_refer', f'_{nome}_ytd']].rename(columns={'dt_refer': 'ano_ant', f'_{nome}_ytd': f'_{nome}_itr_ant'})
        W = W.merge(itr_ant, on=['cnpj', 'tipo', 'ano_ant'], how='left')
        ant = W[f'_{nome}_ant'].fillna(W[f'_{nome}_itr_ant'])
        W[nome] = ttm_serie(W[f'_{nome}_ytd'], W[f'_{nome}_m'], ant, W[f'_{nome}_fy'])
    # LL do trimestre: linha de ~3 meses do ITR (Q1 = acumulado); DFP = anual − acumulado de 9 meses do ITR de 3 meses antes
    nove = W[(W.doc == 'ITR') & (W._ll_ttm_m == 9)][['cnpj', 'tipo', 'dt_refer', '_ll_ttm_ytd']].rename(columns={'_ll_ttm_ytd': '_ll9'})
    W['t3'] = W.dt_refer - pd.DateOffset(months=3) + pd.offsets.MonthEnd(0)
    W = W.merge(nove.rename(columns={'dt_refer': 't3'}), on=['cnpj', 'tipo', 't3'], how='left')
    W['ll_trim'] = np.where(W.doc == 'DFP', W._ll_ttm_ytd - W._ll9, W._ll_ttm_tri)
    W['ll_ytd'] = W._ll_ttm_ytd
    W = W.merge(H[['doc', 'cnpj', 'dt_refer', 'dt_receb', 'versao'] + [c for c in ('qt_on', 'qt_pn') if c in H]], on=['doc', 'cnpj', 'dt_refer'], how='left')
    W['dt_receb'] = pd.to_datetime(W.dt_receb)
    W['motivo_ttm'] = np.where(W.ll_ttm.notna(), None, np.where(W._ll_ttm_ytd.isna(), 'sem DRE no balanço',
                              np.where(W._ll_ttm_fy.isna() & (W._ll_ttm_m != 12), 'sem DFP do exercício anterior', 'sem acumulado do ano anterior')))
    cols = ['cnpj', 'doc', 'dt_refer', 'dt_receb', 'versao', 'tipo', 'plano', 'AT', 'AC', 'EST', 'RLP', 'PC', 'PNC', 'PL', 'RES_LUCROS', 'LUC_ACUM', 'LUCROS_RET',
            'receita_ttm', 'ebit_ttm', 'ebt_ttm', 'll_ttm', 'll_trim', 'll_ytd', 'motivo_ttm'] + [c for c in ('qt_on', 'qt_pn') if c in W]
    return W[cols].sort_values(['cnpj', 'dt_refer', 'doc']).reset_index(drop=True)

def ate_data(W, data):
    """Point-in-time: só os balanços com dt_receb <= data; por companhia, o de dt_refer mais recente entre eles."""
    d = W[pd.to_datetime(W.dt_receb) <= pd.Timestamp(data)]
    return d.sort_values(['cnpj', 'dt_refer', 'dt_receb']).drop_duplicates('cnpj', keep='last')
