"""PD de 12 meses e curva lifetime por operação, cruzamento de entidade com o KMV e PD na originação.
Cruzamento (coluna casamento): exato (CNPJ de 14 dígitos) → raiz (8 dígitos: filiais) → grupo (controladora com ações, pelo mapa de grupo econômico do KMV) → nenhum.
Prioridade da PD (parâmetro prioridade_pd): "interna" = modelo do banco, depois EDF; "mercado" = EDF, depois modelo do banco. Sem as duas: mediana da EDF do setor × grau (ou só do grau)
e, em último caso, mediana da amostra (PD de último recurso, com flag). Tomador sem CNPJ: só PD interna ou último recurso.
Curvas: PD acumulada (P) nos vértices VERT; entre vértices, hazard constante (log-linear na sobrevivência)."""
import glob, os, re, unicodedata
from dataclasses import dataclass, field
import numpy as np, pandas as pd
from . import layout

VERT = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10], float)
MIN_PARES = 3          # pares mínimos para a mediana do setor × grau
FONTE_KMV, FONTE_SUPORTE, FONTE_INTERNA, FONTE_SETGRAU, FONTE_GRAU, FONTE_NENHUMA = ('EDF KMV (curvas de crédito)', 'EDF da controladora (suporte de grupo)', 'PD interna (modelo do banco)',
    'mediana EDF setor × grau', 'mediana EDF do grau', 'PD de último recurso (mediana da amostra)')
CASAMENTOS = ('exato', 'raiz', 'grupo', 'nenhum')
PRIORIDADES = ('interna', 'mercado')

def cnpj14(s): return pd.Series(s).fillna('').astype(str).str.replace(r'\D', '', regex=True).str.zfill(14).where(lambda x: x.str.strip('0') != '', '')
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
    edf_ant: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))   # EDF da rodada de uma semana antes
    data_ant: str = ''
    eventos: dict = field(default_factory=dict)
    painel: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=['cnpj', 'data', 'EDF']))

def curva_de_pd12(pd12):
    """PD acumulada em VERT com hazard constante igual ao da PD de 12 meses."""
    h = -np.log1p(-np.clip(pd12, 1e-9, 1 - 1e-9)); return 1 - np.exp(-h * VERT)

def acumulada(t, cum):
    """PD acumulada em t (anos) por interpolação log-linear da sobrevivência entre os vértices; depois do último vértice, mantém o hazard do último trecho. cum: PD acumulada em VERT."""
    t = np.asarray(t, float); H = -np.log1p(-np.clip(np.asarray(cum, float), 0, 1 - 1e-12)); x = np.r_[0.0, VERT]; y = np.r_[0.0, H]
    h = np.interp(t, x, y); h = np.where(t > x[-1], y[-1] + (y[-1] - y[-2]) / (x[-1] - x[-2]) * (t - x[-1]), h)
    return 1 - np.exp(-h)

def ultima(hist, padrao, antes=None):
    ds = sorted(re.search(r'(\d{4}-\d{2}-\d{2})', os.path.basename(f)).group(1) for f in glob.glob(os.path.join(hist, padrao.format('*'))) if not os.path.basename(f).startswith('ref_'))
    ds = [d for d in ds if antes is None or d <= antes]; return ds[-1] if ds else None

def carrega_base(hist, data=None):
    """Lê saida/historico/ (somente leitura): resultado_<data>.csv (EDF, setor), curvas_credito_<data>.parquet, eventos formais (IPE, SND, degrau D) e o painel histórico (EDF por trimestre)."""
    import edf as edf_mod, migracao
    data = ultima(hist, 'resultado_{}.csv', data) or ultima(hist, 'resultado_{}.csv')
    if data is None: return Base()
    R = pd.read_csv(os.path.join(hist, f'resultado_{data}.csv'), dtype={'cnpj': str}); R = R[(R.status == 'analisada') & R.EDF.notna()].copy(); R['cnpj'] = cnpj14(R.cnpj).values; R = R.drop_duplicates('cnpj')
    B = Base(data=data, edf=R.set_index('cnpj').EDF.astype(float), setor=R.set_index('cnpj').setor, nomes=R.set_index('cnpj').empresa.to_dict())
    B.grau = pd.Series(migracao.edf_para_grau(B.edf.values, migracao.carrega_escala()), index=B.edf.index)
    da = ultima(hist, 'resultado_{}.csv', str((pd.Timestamp(data) - pd.Timedelta(days=7)).date()))
    if da:
        A = pd.read_csv(os.path.join(hist, f'resultado_{da}.csv'), dtype={'cnpj': str})
        if 'EDF' not in A: cal = edf_mod.carrega_calibragem(); A = edf_mod.aplica(A, cal) if cal is not None else A.assign(EDF=np.nan)   # rodadas anteriores à calibragem: EDF pelo DD, mesma régua
        A = A[(A.status == 'analisada') & A.EDF.notna()]
        B.edf_ant = pd.Series(A.EDF.astype(float).values, index=cnpj14(A.cnpj).values); B.edf_ant = B.edf_ant[~B.edf_ant.index.duplicated()]; B.data_ant = da
    dg = ultima(hist, 'grupos_{}.csv', data)
    if dg:
        G = pd.read_csv(os.path.join(hist, f'grupos_{dg}.csv'), dtype=str); G = G[G.suporte.fillna('nenhum') != 'nenhum']
        e, c = cnpj14(G.cnpj_emissor).values, cnpj14(G.cnpj_controlador).values
        B.controladores = {a: b for a, b in zip(e, c) if a and b}; B.nomes_grupo = dict(zip(e, G.emissor.fillna('')))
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
    fp, cal = os.path.join(hist, 'kmv_painel.parquet'), edf_mod.carrega_calibragem()
    if os.path.exists(fp) and cal is not None:
        P = pd.read_parquet(fp, columns=['cnpj', 'data', 'status', 'DD']); P = P[(P.status == 'analisada') & P.DD.notna()].copy()
        P['EDF'] = edf_mod.prob(cal['modelos']['A'], pd.DataFrame(dict(DD=P.DD.astype(float).values, zem=np.nan)))
        B.painel = pd.DataFrame(dict(cnpj=cnpj14(P.cnpj).values, data=pd.to_datetime(P.data).values.astype('datetime64[ns]'), EDF=P.EDF.values)).sort_values('data').reset_index(drop=True)
    return B

def casa(cnpjs, base):
    """DataFrame (casamento, cnpj_kmv): exato → raiz → grupo → nenhum. cnpj_kmv é a companhia com ações cuja EDF representa o tomador ('' se nenhum)."""
    proprias = set(base.edf.index); raiz, graiz = {}, {}
    for c in sorted(proprias): raiz.setdefault(c[:8], c)
    grupo = {e: c for e, c in base.controladores.items() if c in proprias}
    for e in sorted(grupo): graiz.setdefault(e[:8], grupo[e])
    out = []
    for c in cnpj14(cnpjs).values:
        if not c: out.append(('nenhum', ''))
        elif c in proprias: out.append(('exato', c))
        elif c[:8] in raiz: out.append(('raiz', raiz[c[:8]]))
        elif c in grupo or c[:8] in graiz: out.append(('grupo', grupo.get(c) or graiz[c[:8]]))
        else: out.append(('nenhum', ''))
    return pd.DataFrame(out, columns=['casamento', 'cnpj_kmv'])

def pd_mercado(c, base):
    """(PD 12m, curva acumulada) da companhia `c` do KMV: a curva de crédito; sem ela, hazard constante na EDF."""
    cum = base.curvas.get(c)
    if cum is None or np.isnan(cum).all(): p = float(base.edf[c]); return p, curva_de_pd12(p)
    cum = np.array(cum, float); ok = ~np.isnan(cum); cum[~ok] = np.interp(VERT[~ok], VERT[ok], cum[ok])
    return float(acumulada(1.0, cum)), cum

def pd_originacao(ops, base, tolerancia_dias=200):
    """(PD, fonte) na data_contratacao: EDF do painel do KMV (da companhia casada; no grupo, da controladora) no último trimestre até a contratação (no máximo `tolerancia_dias` antes);
    senão a pd_originacao informada; senão NaN."""
    K = casa(ops.cnpj, base)
    X = pd.DataFrame(dict(i=np.arange(len(ops)), cnpj=K.cnpj_kmv.values, data=pd.to_datetime(ops.data_contratacao).values.astype('datetime64[ns]'))).sort_values('data').astype({'cnpj': str})
    out = np.full(len(ops), np.nan); fonte = np.array([''] * len(ops), dtype=object)
    if len(base.painel):
        P = base.painel.assign(data=base.painel.data.astype('datetime64[ns]'), cnpj=base.painel.cnpj.astype(str)).rename(columns={'data': 'dt_painel'}).sort_values('dt_painel')
        m = pd.merge_asof(X, P, left_on='data', right_on='dt_painel', by='cnpj', direction='backward')
        ok = (m.EDF.notna() & ((m.data - m.dt_painel).dt.days <= tolerancia_dias)).values
        i = m.i.values[ok]; out[i] = m.EDF.values[ok]
        fonte[i] = np.where(K.casamento.values[i] == 'grupo', 'histórico KMV da controladora (EDF do painel trimestral)', 'histórico KMV (EDF do painel trimestral)')
    inf = pd.to_numeric(ops.pd_originacao, errors='coerce').values; usa = np.isnan(out) & ~np.isnan(inf)
    out[usa] = inf[usa]; fonte[usa] = 'pd_originacao informada'
    return out, fonte

def pd_referencia(ops, base, prioridade='interna'):
    """DataFrame (índice de `ops`): casamento, cnpj_kmv, pd_usada, fonte_pd, pd_alternativa, fonte_pd_alternativa, pd_mercado (KMV, NaN se não há), pd_interna,
    cum (PD acumulada em VERT da PD usada), ultimo_recurso (bool)."""
    if prioridade not in PRIORIDADES: raise ValueError(f'prioridade_pd deve ser {" ou ".join(PRIORIDADES)} (veio "{prioridade}")')
    c = cnpj14(ops.cnpj).values; K = casa(ops.cnpj, base); st = ops.setor.fillna('').map(chave_setor).values if 'setor' in ops else np.array([''] * len(ops))
    rating = ops.rating_interno.fillna('').astype(str).str.upper().values if 'rating_interno' in ops else np.array([''] * len(ops))
    inter = pd.to_numeric(ops.pd_interna_12m, errors='coerce').values
    ed = base.edf; set_k = base.setor.map(chave_setor) if len(base.setor) else pd.Series(dtype=object); med_all = float(ed.median()) if len(ed) else 0.05
    rows = []
    for k in range(len(ops)):
        casamento, ck = K.casamento.iloc[k], K.cnpj_kmv.iloc[k]; op = []       # (pd, fonte, curva), na ordem de prioridade
        pm, cum_m = pd_mercado(ck, base) if ck else (np.nan, None); ped = inter[k]
        if ck: op.append((pm, FONTE_SUPORTE if casamento == 'grupo' else FONTE_KMV, cum_m))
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
        rows.append(dict(casamento=casamento, cnpj_kmv=ck, pd_usada=p, fonte_pd=fonte, pd_alternativa=alt[0], fonte_pd_alternativa=alt[1], pd_mercado=pm, pd_interna=ped, cum=cum,
                         ultimo_recurso=(fonte == FONTE_NENHUMA)))
    return pd.DataFrame(rows, index=ops.index)
