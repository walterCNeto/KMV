"""PD de 12 meses e curva lifetime por operação, cruzamento de entidade com o KMV e PD na originação.
Cruzamento (coluna casamento): exato (CNPJ de 14 dígitos) → raiz (8 dígitos: filiais) → grupo (controladora com ações, pelo mapa de grupo econômico do KMV) → nenhum.
Prioridade da PD (parâmetro prioridade_pd): "interna" = modelo do banco, depois EDF; "mercado" = EDF, depois modelo do banco. Sem as duas: mediana da EDF do setor × grau (ou só do grau)
e, em último caso, mediana da amostra (PD de último recurso, com flag). Tomador sem CNPJ: só PD interna ou último recurso.
SICR compara duas PDs DA MESMA SÉRIE: a EDF do KMV (originação no painel trimestral, atual na rodada da data-base: mesmo método e mesma calibragem) ou, sem ela, a PD do modelo do banco
(pd_originacao informada × pd_interna_12m). Nunca uma contra a outra.
SICR de mercado relativo ao setor: (EDF da companhia / mediana EDF do setor) atual sobre a mesma razão na originação; equivale a comparar a EDF atual com a da originação corrigida pelo movimento do setor.
Curvas: PD acumulada (P) nos vértices VERT; entre vértices, hazard constante (log-linear na sobrevivência)."""
import glob, os, re, unicodedata
from dataclasses import dataclass, field
import numpy as np, pandas as pd
import cnpj
from . import layout

VERT = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10], float)
MIN_PARES = 3          # pares mínimos para a mediana do setor × grau (e do setor, no SICR relativo)
ARQUIVO_MENSAL = 'kmv_mensal.parquet'   # observações mensais (provisao/painel_mensal.py)
TOLERANCIA_MENSAL = 20      # dias: idade máxima da observação em relação a data-base − k meses
FONTE_KMV, FONTE_SUPORTE, FONTE_INTERNA, FONTE_SETGRAU, FONTE_GRAU, FONTE_NENHUMA = ('EDF KMV (curvas de crédito)', 'EDF da controladora (suporte de grupo)', 'PD interna (modelo do banco)',
    'mediana EDF setor × rating', 'mediana EDF do rating', 'PD de último recurso (mediana da amostra)')
CASAMENTOS = ('exato', 'raiz', 'grupo', 'nenhum')
PRIORIDADES = ('interna', 'mercado')

def cnpj14(s): return cnpj.limpa_serie(pd.Series(s)).str.zfill(14).where(lambda x: x.str.strip('0') != '', '')
def chave_setor(s): return re.sub(r'[^a-z0-9]', '', unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower())

@dataclass
class Base:
    """Insumos do KMV numa data. edf: Série cnpj14 -> EDF; curvas: cnpj14 -> PD acumulada em VERT; eventos: cnpj14 -> motivo do evento formal; painel: histórico (cnpj, data, EDF)."""
    data: str = ''
    edf: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    setor: pd.Series = field(default_factory=lambda: pd.Series(dtype=object))
    grau: pd.Series = field(default_factory=lambda: pd.Series(dtype=object))
    nomes: dict = field(default_factory=dict)
    curvas: dict = field(default_factory=dict)
    controladores: dict = field(default_factory=dict)     # cnpj14 do emissor sem ações ou subsidiária -> cnpj14 da controladora no KMV
    nomes_grupo: dict = field(default_factory=dict)
    suporte: dict = field(default_factory=dict)           # cnpj14 do emissor -> 'forte' | 'moderado'
    falidas: set = field(default_factory=set)             # situação do emissor FALIDA no cadastro da CVM
    cita_falencia: set = field(default_factory=set)       # fato relevante com categoria falência na janela do episódio: só alerta (a categoria não distingue falência decretada)
    edf_ant: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))   # EDF da rodada de uma semana antes
    data_ant: str = ''
    eventos: dict = field(default_factory=dict)
    painel: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=['cnpj', 'data', 'EDF']))
    mensal: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=['cnpj', 'data', 'EDF']))    # observações mensais e rodadas anteriores
    setores: dict = field(default_factory=dict)           # cnpj14 -> setor, incluídas as companhias fora da rodada atual

def curva_de_pd12(pd12):
    """PD acumulada em VERT com hazard constante igual ao da PD de 12 meses."""
    h = -np.log1p(-np.clip(pd12, 1e-9, 1 - 1e-9)); return 1 - np.exp(-h * VERT)

def acumulada(t, cum):
    """PD acumulada em t (anos) por interpolação log-linear da sobrevivência entre os vértices; depois do último vértice, mantém o hazard do último trecho. cum: PD acumulada em VERT."""
    t = np.asarray(t, float); H = -np.log1p(-np.clip(np.asarray(cum, float), 0, 1 - 1e-12)); x = np.r_[0.0, VERT]; y = np.r_[0.0, H]
    h = np.interp(t, x, y); h = np.where(t > x[-1], y[-1] + (y[-1] - y[-2]) / (x[-1] - x[-2]) * (t - x[-1]), h)
    return 1 - np.exp(-h)

def ultima(hist, padrao, antes=None):
    ds = sorted(re.search(r'(\d{4}-\d{2}-\d{2})', os.path.basename(f)).group(1) for f in glob.glob(os.path.join(hist, padrao.format('????-??-??'))) if not os.path.basename(f).startswith('ref_'))
    ds = [d for d in ds if antes is None or d <= antes]; return ds[-1] if ds else None

def carrega_base(hist, data=None):
    """Lê saida/historico/ (somente leitura): resultado_<data>.csv (EDF, setor), curvas_credito_<data>.parquet, eventos formais (IPE, SND, degrau D) e o painel histórico (EDF por trimestre)."""
    import edf as edf_mod, migracao, versao_edf
    data = ultima(hist, 'resultado_{}.csv', data) or ultima(hist, 'resultado_{}.csv')
    if data is None: return Base()
    R = pd.read_csv(os.path.join(hist, f'resultado_{data}.csv'), dtype={'cnpj': str})
    versao = versao_edf.de(R)      # painel, observações mensais e rodadas anteriores: só os da mesma versão da EDF da data-base
    falidas = set(cnpj14(R[R.situacao_emissor == 'FALIDA'].cnpj).values) - {''} if 'situacao_emissor' in R else set()
    setores = {c: s for c, s in zip(cnpj14(R.cnpj).values, R.setor) if c and isinstance(s, str)}
    R = R[(R.status == 'analisada') & R.EDF.notna()].copy(); R['cnpj'] = cnpj14(R.cnpj).values; R = R.drop_duplicates('cnpj')
    B = Base(data=data, edf=R.set_index('cnpj').EDF.astype(float), setor=R.set_index('cnpj').setor, nomes=R.set_index('cnpj').empresa.to_dict(), falidas=falidas, setores=setores)
    B.grau = pd.Series(migracao.edf_para_grau(B.edf.values, migracao.carrega_escala()), index=B.edf.index)
    da = ultima(hist, 'resultado_{}.csv', str((pd.Timestamp(data) - pd.Timedelta(days=7)).date()))
    if da:
        A = pd.read_csv(os.path.join(hist, f'resultado_{da}.csv'), dtype={'cnpj': str})
        if 'EDF' not in A: cal = edf_mod.carrega_calibragem(); A = edf_mod.aplica(A, cal) if cal is not None else A.assign(EDF=np.nan)   # rodadas anteriores à calibragem: EDF pelo DD, mesma régua
        if versao_edf.de(A) != versao: A = A.iloc[:0]
        A = A[(A.status == 'analisada') & A.EDF.notna()]
        B.edf_ant = pd.Series(A.EDF.astype(float).values, index=cnpj14(A.cnpj).values); B.edf_ant = B.edf_ant[~B.edf_ant.index.duplicated()]; B.data_ant = da
    dg = ultima(hist, 'grupos_{}.csv', data)
    if dg:
        G = pd.read_csv(os.path.join(hist, f'grupos_{dg}.csv'), dtype=str); G = G[G.suporte.fillna('nenhum') != 'nenhum']
        e, c = cnpj14(G.cnpj_emissor).values, cnpj14(G.cnpj_controlador).values
        B.controladores = {a: b for a, b in zip(e, c) if a and b}; B.nomes_grupo = dict(zip(e, G.emissor.fillna(''))); B.suporte = dict(zip(e, G.suporte))
    ev = {}
    dc = ultima(hist, 'curvas_credito_{}.parquet', data)
    if dc:
        C = pd.read_parquet(os.path.join(hist, f'curvas_credito_{dc}.parquet')); C['cnpj'] = cnpj14(C.cnpj).values
        for c, g in C.groupby('cnpj'):
            g = g.set_index('T'); B.curvas[c] = np.array([g.cpd_p_efetiva.get(v, np.nan) for v in VERT], float)
            if (g.grau == 'D').any(): ev[c] = 'degrau D (curvas de crédito)'
    f = os.path.join(hist, 'eventos_credito.csv')
    if os.path.exists(f):                                       # episódio de default em curso (IPE) na data da rodada
        import kmv_painel as kp
        EP = kp.episodios_abertos(f); EP['cnpj'] = cnpj14(EP.cnpj).values; ok = EP.cnpj.unique(); em = kp.em_episodio(ok, [data] * len(ok), EP)
        for c in np.asarray(ok)[em]: ev[c] = 'evento formal IPE (episódio de default em curso)'
        E = pd.read_csv(f, dtype=str); d = pd.to_datetime(E.data_entrega); t = pd.Timestamp(data)
        m = E.categorias.fillna('').str.split('|').map(lambda x: 'falencia' in x) & E.situacao.isin(['default', 'continuacao']) & (E.terceiro != 'True') & (d <= t) & (d > t - pd.Timedelta(days=kp.JANELA_EPISODIO))
        B.cita_falencia = set(cnpj14(E[m].cnpj).values) - {''}
    fs, fc = os.path.join(hist, f'default_snd_sem_ipe_{data}.csv'), os.path.join(hist, 'snd_cadastro.parquet')
    if os.path.exists(fs) and os.path.exists(fc):              # default no SND sem fato relevante no IPE: emissor do papel
        S = pd.read_csv(fs); K = pd.read_parquet(fc)[['papel', 'cnpj_emissor']]; K['cnpj'] = cnpj14(K.cnpj_emissor).values
        for c in K[K.papel.isin(S.papel)].cnpj.unique():
            if c: ev[c] = 'evento formal SND (default do papel)'
    fm = os.path.join(hist, f'marcacao_{data}.csv')
    if os.path.exists(fm):
        M = pd.read_csv(fm, dtype={'cnpj': str, 'degrau': str}, usecols=['cnpj', 'degrau']); M['cnpj'] = cnpj14(M.cnpj).values
        for c in M[M.degrau == 'D'].cnpj.unique(): ev.setdefault(c, 'degrau D (marcação a mercado)')
    ev.pop('', None); B.eventos = ev
    fp, cal = os.path.join(hist, versao_edf.arquivo('kmv_painel.parquet', versao)), edf_mod.carrega_calibragem()
    if os.path.exists(fp) and cal is not None:
        P = pd.read_parquet(fp, columns=['cnpj', 'data', 'status', 'DD']); P = P[(P.status == 'analisada') & P.DD.notna()].copy()
        P['EDF'] = edf_mod.prob(cal['modelos']['A'], pd.DataFrame(dict(DD=P.DD.astype(float).values, zem=np.nan)))
        B.painel = pd.DataFrame(dict(cnpj=cnpj14(P.cnpj).values, data=pd.to_datetime(P.data).values.astype('datetime64[ns]'), EDF=P.EDF.values)).sort_values('data').reset_index(drop=True)
    B.mensal = carrega_mensal(hist, data, cal, versao)
    return B

def carrega_mensal(hist, data, cal, versao='atual'):
    """Observações intermediárias anteriores à data-base, na mesma régua: o arquivo mensal (DD → EDF pela calibragem vigente) e as rodadas com pelo menos 25 dias de antecedência."""
    if cal is None: return Base().mensal
    import edf as edf_mod, versao_edf
    L = []; f = os.path.join(hist, versao_edf.arquivo(ARQUIVO_MENSAL, versao))
    if os.path.exists(f):
        M = pd.read_parquet(f); L.append(pd.DataFrame(dict(cnpj=cnpj14(M.cnpj).values, data=pd.to_datetime(M.data), EDF=edf_mod.prob(cal['modelos']['A'], pd.DataFrame(dict(DD=M.DD.astype(float).values, zem=np.nan))))))
    for p in glob.glob(os.path.join(hist, 'resultado_????-??-??.csv')):
        d = pd.Timestamp(re.search(r'(\d{4}-\d{2}-\d{2})', os.path.basename(p)).group(1))
        if d > pd.Timestamp(data) - pd.Timedelta(days=25): continue
        A = pd.read_csv(p, dtype={'cnpj': str})
        if versao_edf.de(A) != versao: continue
        if 'EDF' not in A: A = edf_mod.aplica(A, cal)
        A = A[(A.status == 'analisada') & A.EDF.notna()]; L.append(pd.DataFrame(dict(cnpj=cnpj14(A.cnpj).values, data=d, EDF=A.EDF.astype(float).values)))
    if not L: return Base().mensal
    M = pd.concat(L, ignore_index=True).drop_duplicates(['cnpj', 'data']); M['data'] = M.data.values.astype('datetime64[ns]')
    return M[M.data < pd.Timestamp(data)].sort_values('data').reset_index(drop=True)

def casa(cnpjs, base):
    """DataFrame (casamento, cnpj_kmv, suporte): exato → raiz → grupo → nenhum. cnpj_kmv é a companhia com ações cuja EDF representa o tomador ('' se nenhum);
    emissor e suporte ('forte' | 'moderado') identificam a linha do mapa de grupo, só no casamento por grupo."""
    proprias = set(base.edf.index); raiz, graiz = {}, {}
    for c in sorted(proprias): raiz.setdefault(c[:8], c)
    grupo = {e: c for e, c in base.controladores.items() if c in proprias}
    for e in sorted(grupo): graiz.setdefault(e[:8], e)
    out = []
    for c in cnpj14(cnpjs).values:
        e = ''
        if not c: m, ck = 'nenhum', ''
        elif c in proprias: m, ck = 'exato', c
        elif c[:8] in raiz: m, ck = 'raiz', raiz[c[:8]]
        elif c in grupo or c[:8] in graiz: e = c if c in grupo else graiz[c[:8]]; m, ck = 'grupo', grupo[e]
        else: m, ck = 'nenhum', ''
        out.append((m, ck, e, base.suporte.get(e, 'forte') if e else ''))
    return pd.DataFrame(out, columns=['casamento', 'cnpj_kmv', 'emissor', 'suporte'])

def pd_mercado(c, base):
    """(PD 12m, curva acumulada) da companhia `c` do KMV: a curva de crédito; sem ela, hazard constante na EDF."""
    cum = base.curvas.get(c)
    if cum is None or np.isnan(cum).all(): p = float(base.edf[c]); return p, curva_de_pd12(p)
    cum = np.array(cum, float); ok = ~np.isnan(cum); cum[~ok] = np.interp(VERT[~ok], VERT[ok], cum[ok])
    return float(acumulada(1.0, cum)), cum

def pd_grupo(ck, emissor, suporte, base):
    """(PD 12m, curva) da referência de grupo, pela regra das curvas de crédito (aplicacoes/curvas.py): suporte forte = controladora; moderado = controladora piorada em 1 grau da escala mestra
    (a curva de crédito do próprio emissor, quando existe, já é essa)."""
    if suporte != 'moderado': return pd_mercado(ck, base)
    cum = base.curvas.get(emissor)
    if cum is not None and not np.isnan(cum).all():
        cum = np.array(cum, float); ok = ~np.isnan(cum); cum[~ok] = np.interp(VERT[~ok], VERT[ok], cum[ok]); return float(acumulada(1.0, cum)), cum
    import migracao
    esc = migracao.carrega_escala(); g = migracao.edf_para_grau(np.array([base.edf[ck]]), esc)[0]; i = min(list(esc.grau).index(g) + 1, len(esc) - 1)
    p = max(float(esc.pd_ref.iloc[i]), float(base.edf[ck])); return p, curva_de_pd12(p)

def _observacoes(base):
    """Todas as observações (cnpj, data, EDF) da série: painel trimestral, mensais e a rodada da data-base."""
    hoje = pd.DataFrame(dict(cnpj=base.edf.index.astype(str), data=pd.Timestamp(base.data or pd.Timestamp.today().normalize()), EDF=base.edf.values.astype(float)))
    L = [x[['cnpj', 'data', 'EDF']] for x in (base.painel, base.mensal) if len(x)] + [hoje]
    O = pd.concat(L, ignore_index=True); O['data'] = pd.to_datetime(O.data).values.astype('datetime64[ns]'); O['cnpj'] = O.cnpj.astype(str)
    return O.drop_duplicates(['cnpj', 'data'], keep='last').sort_values('data').reset_index(drop=True)

def _medianas(O, base):
    """({data: mediana da amostra}, {(data, setor): mediana do setor, só com MIN_PARES ou mais})."""
    setores = {**base.setores, **{c: s for c, s in base.setor.items() if isinstance(s, str)}}
    X = O.assign(setor=O.cnpj.map(lambda c: chave_setor(setores[c]) if c in setores else ''))
    g = X[X.setor != ''].groupby(['data', 'setor']).EDF.agg(['median', 'size'])
    return X.groupby('data').EDF.median().to_dict(), g[g['size'] >= MIN_PARES]['median'].to_dict(), {c: chave_setor(s) for c, s in setores.items()}

def serie_sicr(ops, base, persistencia=2, tolerancia_dias=200):
    """Pares de PDs da mesma série para o SICR (índice de `ops`).
    serie_sicr: 'EDF KMV' (originação no painel trimestral até a contratação, atual na rodada da data-base; da companhia casada, no grupo a controladora sem penalidade de grau), 'PD interna'
    (sem painel: pd_originacao informada × pd_interna_12m) ou ''. Colunas: pd_originacao, fonte_pd_originacao, pd_atual_sicr; na série EDF KMV também po_setorial (originação corrigida pelo movimento
    da mediana do setor, ou da amostra: é o denominador da razão relativa), referencia_setorial e, para k = 1..persistencia-1, pd_obs_k e po_setorial_k (observação de k meses antes; NaN se não há)."""
    K = casa(ops.cnpj, base); n = len(ops); db = pd.Timestamp(base.data or pd.Timestamp.today().normalize())
    X = pd.DataFrame(dict(i=np.arange(n), cnpj=K.cnpj_kmv.values, data=pd.to_datetime(ops.data_contratacao).values.astype('datetime64[ns]'))).sort_values('data').astype({'cnpj': str})
    painel = np.full(n, np.nan); quando = np.full(n, np.datetime64('NaT', 'ns'))
    if len(base.painel):
        Q = base.painel.assign(data=base.painel.data.astype('datetime64[ns]'), cnpj=base.painel.cnpj.astype(str)).rename(columns={'data': 'dt_painel'}).sort_values('dt_painel')
        m = pd.merge_asof(X, Q, left_on='data', right_on='dt_painel', by='cnpj', direction='backward')
        ok = (m.EDF.notna() & ((m.data - m.dt_painel).dt.days <= tolerancia_dias)).values
        painel[m.i.values[ok]] = m.EDF.values[ok]; quando[m.i.values[ok]] = m.dt_painel.values[ok]
    atual = np.array([float(base.edf[c]) if c else np.nan for c in K.cnpj_kmv])
    inf = pd.to_numeric(ops.pd_originacao, errors='coerce').values.astype(float); inter = pd.to_numeric(ops.pd_interna_12m, errors='coerce').values.astype(float)
    mkt = ~np.isnan(painel) & ~np.isnan(atual); intr = ~mkt & ~np.isnan(inf) & ~np.isnan(inter)
    fonte = np.where(mkt, np.where(K.casamento.values == 'grupo', 'EDF do painel KMV da controladora', 'EDF do painel KMV'), np.where(np.isnan(inf), '', 'pd_originacao informada'))
    S = pd.DataFrame(dict(pd_originacao=np.where(mkt, painel, inf), fonte_pd_originacao=fonte, pd_atual_sicr=np.where(mkt, atual, np.where(intr, inter, np.nan)),
                          serie_sicr=np.where(mkt, 'EDF KMV', np.where(intr, 'PD interna', ''))), index=ops.index)
    O = _observacoes(base); amostra, setorial, setor_de = _medianas(O, base)
    agora = pd.Timestamp(db).to_datetime64().astype('datetime64[ns]'); chave = lambda d: pd.Timestamp(d)
    obs = {(c, d): v for c, d, v in zip(O.cnpj, O.data, O.EDF)}; datas = {c: g.data.values for c, g in O.groupby('cnpj')}
    cols = {'po_setorial': np.full(n, np.nan), **{f'{a}_{k}': np.full(n, np.nan) for k in range(1, persistencia) for a in ('pd_obs', 'po_setorial')}}; ref = np.array([''] * n, dtype=object)

    def fator(setor, d0, d1):
        """Movimento da mediana de referência entre d0 (originação) e d1: setor se há pares nas duas datas, senão a amostra."""
        a, b = setorial.get((chave(d0), setor)), setorial.get((chave(d1), setor))
        return (b / a, 'setor') if a and b else (amostra[chave(d1)] / amostra[chave(d0)], 'amostra')

    for i in np.flatnonzero(mkt):
        c = K.cnpj_kmv.iloc[i]; setor = setor_de.get(c, ''); d0 = quando[i]
        f, ref[i] = fator(setor, d0, agora); cols['po_setorial'][i] = painel[i] * f
        for k in range(1, persistencia):
            alvo = (db - pd.DateOffset(months=k)).to_datetime64().astype('datetime64[ns]'); d = datas[c]; j = np.searchsorted(d, alvo, side='right') - 1
            if j < 0 or (alvo - d[j]) / np.timedelta64(1, 'D') > TOLERANCIA_MENSAL or d[j] < d0: continue
            cols[f'pd_obs_{k}'][i] = obs[(c, chave(d[j]))]; cols[f'po_setorial_{k}'][i] = painel[i] * fator(setor, d0, d[j])[0]
    return S.assign(referencia_setorial=ref, **cols)

def choque_sistemico(base):
    """Variação da mediana da EDF da amostra: rodada atual × último trimestre do painel e × o trimestre mais próximo de 12 meses antes. Mesmas companhias nas duas datas de cada linha."""
    if not len(base.painel) or not len(base.edf): return pd.DataFrame(columns=['comparacao', 'data_referencia', 'companhias', 'mediana_referencia', 'mediana_atual', 'variacao_pp', 'variacao_relativa'])
    db = pd.Timestamp(base.data); datas = pd.Series(sorted(base.painel.data.unique())); ano = datas.iloc[(datas - (db - pd.DateOffset(months=12))).abs().argmin()]; L = []
    for nome, d in (('último trimestre do painel', datas.iloc[-1]), ('12 meses antes', ano)):
        a = base.painel[base.painel.data == d].drop_duplicates('cnpj').set_index('cnpj').EDF; j = base.edf.to_frame('atual').join(a.rename('ref'), how='inner')
        if not len(j): continue
        r, t = float(j['ref'].median()), float(j.atual.median())
        L.append(dict(comparacao=nome, data_referencia=pd.Timestamp(d).date().isoformat(), companhias=len(j), mediana_referencia=r, mediana_atual=t, variacao_pp=(t - r) * 100, variacao_relativa=t / r - 1))
    return pd.DataFrame(L)

def pd_referencia(ops, base, prioridade='interna'):
    """DataFrame (índice de `ops`): casamento, cnpj_kmv, suporte, pd_usada, fonte_pd, pd_alternativa, fonte_pd_alternativa, pd_mercado (KMV, NaN se não há), pd_interna,
    cum (PD acumulada em VERT da PD usada), ultimo_recurso (bool)."""
    if prioridade not in PRIORIDADES: raise ValueError(f'prioridade_pd deve ser {" ou ".join(PRIORIDADES)} (veio "{prioridade}")')
    c = cnpj14(ops.cnpj).values; K = casa(ops.cnpj, base); st = ops.setor.fillna('').map(chave_setor).values if 'setor' in ops else np.array([''] * len(ops))
    rating = ops.rating_interno.fillna('').astype(str).str.upper().values if 'rating_interno' in ops else np.array([''] * len(ops))
    inter = pd.to_numeric(ops.pd_interna_12m, errors='coerce').values
    ed = base.edf; set_k = base.setor.map(chave_setor) if len(base.setor) else pd.Series(dtype=object); med_all = float(ed.median()) if len(ed) else 0.05
    rows = []
    for k in range(len(ops)):
        casamento, ck = K.casamento.iloc[k], K.cnpj_kmv.iloc[k]; op = []       # (pd, fonte, curva), na ordem de prioridade
        ped = inter[k]; sup = K.suporte.iloc[k]
        pm, cum_m = (pd_grupo(ck, K.emissor.iloc[k], sup, base) if casamento == 'grupo' else pd_mercado(ck, base)) if ck else (np.nan, None)
        if ck: op.append((pm, FONTE_KMV if casamento != 'grupo' else FONTE_SUPORTE + (', 1 rating pior' if sup == 'moderado' else ''), cum_m))
        if not np.isnan(ped): op.insert(0 if prioridade == 'interna' else len(op), (float(ped), FONTE_INTERNA, curva_de_pd12(ped)))
        if not op:
            g = rating[k] if c[k] and rating[k] in layout.GRAUS else ''; p, fonte = np.nan, ''
            if g and st[k]:
                m = ed[(base.grau == g) & (set_k == st[k]).reindex(base.grau.index, fill_value=False)] if len(ed) else ed
                if len(m) >= MIN_PARES: p, fonte = float(m.median()), f'{FONTE_SETGRAU} (n={len(m)})'
            if np.isnan(p) and g:
                m = ed[base.grau == g] if len(ed) else ed
                if len(m) >= MIN_PARES: p, fonte = float(m.median()), f'{FONTE_GRAU} (n={len(m)})'
            if np.isnan(p): p, fonte = med_all, FONTE_NENHUMA
            op.append((p, fonte, curva_de_pd12(p)))
        p, fonte, cum = op[0]; alt = op[1] if len(op) > 1 else (np.nan, '', None)
        rows.append(dict(casamento=casamento, cnpj_kmv=ck, suporte=sup, pd_usada=p, fonte_pd=fonte, pd_alternativa=alt[0], fonte_pd_alternativa=alt[1], pd_mercado=pm, pd_interna=ped, cum=cum,
                         ultimo_recurso=(fonte == FONTE_NENHUMA)))
    return pd.DataFrame(rows, index=ops.index)
