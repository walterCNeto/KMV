"""Sinais de alerta por tomador: PD interna contra EDF, eventos formais, spreads dos papéis e escore contábil.
Régua comum: os cortes da escala de rating levam a EDF a rating_mercado e a PD interna a rating_equivalente_interno; gap_notches = mercado − equivalente (positivo = mercado pior).
O gap relativo desconta a mediana do gap no setor dentro da carteira (ou da carteira), o que retira o viés PIT×TTC e o choque sistêmico.
Ao lado dos notches, a razão EDF/PD interna dividida pela mediana do setor (em log) não satura no último rating. S2 e S6 disparam por uma ou outra medida, desde que o mercado esteja de fato pior (S2) ou melhor (S6) que a PD interna.
S4 usa a PD contínua implícita no spread (aplicacoes/pd_implicita.py): neutra ao risco, teto da PD real.
S1 evento formal · S2 divergência de nível persistente · S3 deterioração sem reação · S4 spread implícito · S5 fundamentos · S6 divergência inversa (informativo)."""
import json, os, re
from dataclasses import dataclass, field, fields
import numpy as np, pandas as pd
import cobertura, migracao
import kmv_nucleo as nuc
from provisao import pd as pdm
from aplicacoes import calibra_spread as cs, pd_implicita as pdi_

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARQ_CALIBRAGEM = os.path.join(SRC, 'aplicacoes', 'calibragem_spread.json')
CODIGOS = ('S1', 'S2', 'S3', 'S4', 'S5', 'S6')
NOMES_SINAIS = {'S1': 'Evento formal', 'S2': 'Divergência de nível', 'S3': 'Deterioração sem reação', 'S4': 'Spread implícito', 'S5': 'Fundamentos', 'S6': 'Divergência inversa'}
SEVERIDADES = ('crítico', 'alto', 'moderado', 'informativo', 'sem alerta', 'não avaliado')
NAO_AVALIADO = 'não avaliado'      # sem rating de mercado e sem S1 nem S5: a ausência de sinal não é evidência de concordância
ZONAS = ('distress', 'cinzenta', 'segura')       # zonas do Z″-EM, da pior para a melhor
SEM_PERSISTENCIA = 'S2 sem persistência verificável'
CATEGORIAS = {'pedido_rj': 'pedido de RJ', 'deferimento_rj': 'deferimento de RJ', 'plano_rj_aprovado_homologado': 'plano de RJ', 'encerramento_rj': 'encerramento de RJ', 'rec_extrajudicial': 'recuperação extrajudicial',
              'falencia': 'falência', 'pedido_falencia_credor': 'pedido de falência', 'chapter_11': 'Chapter 11', 'vencimento_antecipado': 'vencimento antecipado', 'inadimplemento': 'inadimplemento'}
COLUNAS_SAIDA = ['cnpj', 'razao_social', 'casamento', 'setor', 'rating_interno', 'pd_interna_12m', 'rating_equivalente_interno', 'edf', 'rating_mercado', 'flag_mercado', 'gap_notches', 'gap_setor', 'gap_relativo', 'razao_edf_pd', 'razao_relativa',
                 'edf_variacao_janela', 'pd_implicita_spread', 'pd_implicita_inf', 'pd_implicita_sup', 'grau_implicito_spread', 'n_papeis_spread', 'flags_spread', 'pd_q_max_excluido', 'pd_implicita_alfabeta', 'escore_atual', 'escore_anterior', 'sinais', 'severidade', 'motivos', 'ead_total', 'contexto_setor']

def _vazio_papeis(): return pd.DataFrame(columns=['cnpj', 'cnpj_kmv', 'papel', 'tipo', 'degrau', 'indexador', 'incentivada', 'duration', 'spread_bps', 'lgd', 'n_negocios', 'dias_com_negocio', 'volume_janela', 'pct_par', 'default_origem', 'sem_vna'])
def _vazio_escores(): return pd.DataFrame(columns=['cnpj', 'data_balanco', 'dt_receb', 'altman_zem', 'zona_altman_zem'])

@dataclass
class Base(pdm.Base):
    """pd.Base da provisão mais os insumos dos sinais S1, S4 e S5."""
    papeis: pd.DataFrame = field(default_factory=_vazio_papeis)
    cal: dict = field(default_factory=dict)          # ℓ e porte da calibragem de spread
    qp: tuple = (0.0, 1.0)                           # (α, β) vigentes
    premios: pd.DataFrame = None                     # prêmio de isenção da rodada
    intervalos: dict = field(default_factory=dict)   # (p10, p90) do ℓ implícito por célula: faixa da PD do S4
    subs: set = field(default_factory=set)           # raízes das subsidiárias (casamento por grupo)
    escores: pd.DataFrame = field(default_factory=_vazio_escores)
    detalhe: dict = field(default_factory=dict)      # raiz do CNPJ -> descrição do último evento formal no IPE
    avisos: list = field(default_factory=list)
    flags_mercado: dict = field(default_factory=dict)   # cnpj14 -> texto de preco_defasado ou edf_congelada

def carrega_base(hist, data=None):
    """Lê saida/historico/ e a calibragem de spread (somente leitura)."""
    B0 = pdm.carrega_base(hist, data); B = Base(**{f.name: getattr(B0, f.name) for f in fields(pdm.Base)})
    if not B.data: return B
    _cotacao(B, hist)
    fm, fi = os.path.join(hist, f'marcacao_{B.data}.csv'), os.path.join(hist, f'marcacao_insumos_{B.data}.parquet')
    if os.path.exists(fm) and os.path.exists(fi) and os.path.exists(ARQ_CALIBRAGEM):
        M = pd.read_csv(fm, dtype={'cnpj': str, 'degrau': str}, usecols=['papel', 'tipo', 'cnpj', 'degrau', 'indexador', 'duration', 'spread_bps', 'n_negocios', 'dias_com_negocio', 'volume_janela', 'pct_par', 'default_origem', 'sem_vna'])
        I = pd.read_parquet(fi, columns=['papel', 'incentivada', 'lgd', 'cnpj_kmv', 'valor_mercado']).drop_duplicates('papel')
        I['cnpj_kmv'] = pdm.cnpj14(I.cnpj_kmv).values
        M = M.merge(I, on='papel', how='left'); M['cnpj'] = pdm.cnpj14(M.cnpj).values; B.papeis = M
        B.cal = json.load(open(ARQ_CALIBRAGEM, encoding='utf-8'))
        if B.cal.get('porte'):                  # a calibragem grava γ e a média; o valor de mercado por emissor vem dos insumos da marcação
            v = I[(I.cnpj_kmv != '') & (I.valor_mercado > 0)]
            B.cal['porte'] = dict(gamma=B.cal['porte']['gamma'], media=B.cal['porte']['media_lnE'], lnE=dict(zip(v.cnpj_kmv, np.log(v.valor_mercado.astype(float)))))
        V = cs.le_vigente(); B.qp = (float(V['alpha']), float(V['beta']))
        fp, fd = os.path.join(hist, f'premio_isencao_{B.data}.csv'), os.path.join(hist, f'debentures_spread_{B.data}.csv')
        if os.path.exists(fp): B.premios = pd.read_csv(fp)
        if os.path.exists(fd): B.intervalos = pdi_.intervalos_l(pd.read_csv(fd), B.cal.get('porte'))
        else: B.avisos.append(f'Sem os spreads das debêntures de {B.data}, a faixa da PD implícita no spread fica no próprio ponto.')
        B.subs = pdi_.subsidiarias(hist, B.data)
        if B.cal.get('data') != B.data: B.avisos.append(f'O prêmio ℓ do S4 vem da calibragem de spread de {B.cal.get("data")}, e a data-base é {B.data}.')
    else: B.avisos.append(f'Sem marcação dos papéis em {B.data}, o sinal S4 não é avaliado.')
    fe = os.path.join(hist, 'escores_painel.parquet')
    if os.path.exists(fe):
        E = pd.read_parquet(fe, columns=list(_vazio_escores().columns)); E = E[E.altman_zem.notna() & (E.dt_receb <= pd.Timestamp(B.data))].copy()
        E['cnpj'] = pdm.cnpj14(E.cnpj).values; B.escores = E
    else: B.avisos.append('Sem o painel de escores, o sinal S5 não é avaliado.')
    fv = os.path.join(hist, 'eventos_credito.csv')
    if os.path.exists(fv):
        V = pd.read_csv(fv, dtype=str); V = V[V.situacao.isin(['default', 'continuacao']) & (V.terceiro != 'True') & (V.data_entrega <= B.data)].sort_values('data_entrega')
        for c, cat, d in zip(pdm.cnpj14(V.cnpj).values, V.categorias.fillna(''), V.data_entrega):
            B.detalhe[c[:8]] = f'{CATEGORIAS.get(cat.split("|")[0], cat.split("|")[0])}, documento de {pd.Timestamp(d):%d/%m/%Y}'
    return B

def _cotacao(B, hist):
    """Marca preco_defasado e inclui em B.edf quem está sem cotação com EDF congelada (ainda válida), para continuar elegível aos sinais."""
    R = pd.read_csv(os.path.join(hist, f'resultado_{B.data}.csv'), dtype={'cnpj': str})
    R['cnpj'] = pdm.cnpj14(R.cnpj).values; R = R[R.cnpj != ''].drop_duplicates('cnpj')
    dia = lambda d: f'{pd.Timestamp(d):%d/%m/%Y}' if pd.notna(d) else 'sem registro'
    if 'preco_defasado' in R:
        for x in R[R.preco_defasado.eq(True)].itertuples(): B.flags_mercado[x.cnpj] = f'preco_defasado (último negócio {dia(x.data_ultimo_negocio)})'
    C = R[cobertura.congeladas(R) & ~R.cnpj.isin(B.edf.index)]
    if len(C): C = C[pd.to_datetime(C.data_edf_ultima) >= pd.Timestamp(B.data) - pd.DateOffset(months=int(nuc.le_liquidez()['validade_edf_meses']))]
    if not len(C): return
    for x in C.itertuples(): B.flags_mercado[x.cnpj] = f'edf_congelada (EDF de {dia(x.data_edf_ultima)}; último negócio {dia(x.data_ultimo_negocio)})'
    e = pd.Series(C.edf_ultima.astype(float).values, index=C.cnpj.values)
    B.edf = pd.concat([B.edf, e]); B.setor = pd.concat([B.setor, pd.Series(C.setor.values, index=C.cnpj.values)])
    B.grau = pd.concat([B.grau, pd.Series(migracao.edf_para_grau(e.values, migracao.carrega_escala()), index=e.index)])
    B.nomes = {**B.nomes, **dict(zip(C.cnpj, C.empresa))}

# ------------------------------------------------------------------ formatação dos motivos
def _n(x, c=2): return f'{x:.{c}f}'.replace('.', ',')
def _pct(x): return f'{_n(100 * x, 2)}%'

# ------------------------------------------------------------------ insumos por tomador
def indice_grau(p, escala):
    """Índice (0 = melhor) do rating da escala de rating em que a PD cai."""
    return list(escala.grau).index(migracao.edf_para_grau(np.array([float(p)]), escala)[0])

def _observacao(serie, alvo):
    """Última observação (datas, valores) até `alvo`, com no máximo TOLERANCIA_MENSAL dias de idade; NaN sem ela."""
    d, v = serie; alvo = np.datetime64(alvo, 'ns'); j = np.searchsorted(d, alvo, side='right') - 1
    if j < 0 or (alvo - d[j]) / np.timedelta64(1, 'D') > pdm.TOLERANCIA_MENSAL: return np.nan, None
    return float(v[j]), pd.Timestamp(d[j])

def pd_spread(papeis, base, criterios):
    """PD contínua implícita no spread dos papéis do emissor (pd_implicita.por_papel e agrega: mediana ponderada pelo volume, sem os discrepantes): dict(n, pd, inf, sup, alfabeta, spread_bps, flags, excluidos) ou None."""
    x = papeis[papeis.degrau.astype(str).isin(criterios)]
    if not len(x) or not base.cal: return None
    R = pdi_.por_papel(x, base.cal, base.cal.get('porte'), base.premios, base.intervalos, base.qp, base.subs)
    return pdi_.agrega(x.assign(**{c: R[c] for c in R.columns}))

def motivo_s4(a, interno):
    pp = lambda p: f'{_n(100 * p, 3)}%'
    quais = ', '.join([f'{a["n"]} papel' if a['n'] == 1 else f'{a["n"]} papéis'] + ([a['flags']] if a['flags'] else []))
    return (f'S4 spread de {_n(a["spread_bps"], 3)} bps ({quais}) implica PD de {pp(a["pd"])} (faixa {pp(a["inf"])} a {pp(a["sup"])}), '
            f'grau {pdi_.rotulo_grau(a["pd"])}, contra interno {interno}'
            + (f', sem {" e ".join(f"{p} ({m})" for p, m in a["excluidos"])}, excluído(s) da mediana como papel discrepante (PD_Q máxima excluída {pp(a["pd_max_excluido"])})' if a.get('excluidos') else ''))

def balancos(base, cnpj):
    """Os dois últimos balanços com Z″-EM do tomador (CNPJ exato; sem ele, a mesma raiz); None se não há dois ou se o último tem mais de 15 meses."""
    E = base.escores
    if not cnpj or not len(E): return None
    x = E[E.cnpj == cnpj]
    if not len(x): x = E[E.cnpj.str[:8] == cnpj[:8]]
    x = x.sort_values(['data_balanco', 'dt_receb']).drop_duplicates('data_balanco', keep='last')
    if len(x) < 2 or x.data_balanco.iloc[-1] < pd.Timestamp(base.data) - pd.DateOffset(months=15): return None
    return x.iloc[-2], x.iloc[-1]

def severidade(sinais, s2_verificado=True):
    s = set(sinais)
    if 'S1' in s: return 'crítico'
    mercado = 'S3' in s or ('S2' in s and s2_verificado)
    if mercado and s & {'S4', 'S5'}: return 'alto'
    if s & {'S2', 'S3', 'S4', 'S5'}: return 'moderado'
    return 'informativo' if 'S6' in s else 'sem alerta'

def com_cobertura(sev, tem_mercado):
    """'sem alerta' de quem não tem rating de mercado vira 'não avaliado': S2, S3, S4 e S6 não puderam ser testados."""
    return NAO_AVALIADO if sev == 'sem alerta' and not tem_mercado else sev

def _relativo(gaps, setores):
    """Mediana do gap de referência de cada tomador: a do setor na carteira (mínimo pdm.MIN_PARES casados), senão a da carteira."""
    g = pd.Series(gaps, dtype=float); s = pd.Series(setores, dtype=object); ok = g.notna()
    if not ok.any(): return np.full(len(g), np.nan)
    por_setor = g[ok & (s != '')].groupby(s[ok & (s != '')]).agg(['median', 'size']); por_setor = por_setor[por_setor['size'] >= pdm.MIN_PARES]['median'].to_dict()
    return np.array([por_setor.get(x, g[ok].median()) for x in s], float)

# ------------------------------------------------------------------ avaliação
def avalia(tomadores, base, params):
    """(DataFrame por tomador, ordenado por severidade e EAD; avisos). tomadores: saída de layout.valida."""
    T = tomadores.reset_index(drop=True); n = len(T); avisos = list(getattr(base, 'avisos', []))
    esc = migracao.carrega_escala(); graus = list(esc.grau); K = pdm.casa(T.cnpj, base)
    db = pd.Timestamp(base.data); janela = params['janela_deterioracao_meses']; inicio = db - pd.DateOffset(months=janela)
    O = pdm._observacoes(base); amostra, setorial, setor_de = pdm._medianas(O, base)
    series = {c: (g.data.values.astype('datetime64[ns]'), g.EDF.values.astype(float)) for c, g in O.groupby('cnpj')}
    nomes_setor = {chave: s for s, chave in ((s, pdm.chave_setor(s)) for s in pd.concat([base.setor, pd.Series(base.setores, dtype=object)]).dropna().unique())}
    datas = np.array(sorted(O.data.unique()), 'datetime64[ns]'); _, d0_univ = _observacao((datas, np.zeros(len(datas))), inicio)
    setores_por_raiz = {c[:8]: s for c, s in base.setores.items()}

    # setor, equivalente interno, EDF e gap
    setor, chave, edf, escala_pd = [], [], np.full(n, np.nan), np.ones(n)
    for i in range(n):
        ck, c = K.cnpj_kmv.iloc[i], T.cnpj.iloc[i]
        s = T.setor.iloc[i] or base.setores.get(c) or setores_por_raiz.get(c[:8]) or (base.setores.get(ck) or base.setor.get(ck, '') if ck else '')
        s = s if isinstance(s, str) else ''; setor.append(s); chave.append(pdm.chave_setor(s))
        if ck:
            p = float(base.edf[ck])
            if K.casamento.iloc[i] == 'grupo' and K.suporte.iloc[i] == 'moderado':
                p = pdm.pd_grupo(ck, K.emissor.iloc[i], 'moderado', base)[0]; escala_pd[i] = p / float(base.edf[ck])
            edf[i] = p
    equiv = np.array([indice_grau(p, esc) for p in T.pd_interna_12m], float)
    mercado = np.array([indice_grau(p, esc) if np.isfinite(p) else np.nan for p in edf], float)
    gap = mercado - equiv; gap_setor = _relativo(gap, chave); gap_setor[np.isnan(gap)] = np.nan; rel = gap - gap_setor
    pdi_int = T.pd_interna_12m.values.astype(float)
    rz = edf / pdi_int; lr = np.log(rz); lr_setor = _relativo(lr, chave); lr_setor[np.isnan(lr)] = np.nan; rrel = np.exp(lr - lr_setor)     # medida contínua, não satura no último rating
    passados = []       # (gap relativo, razão relativa, log da razão bruta) de k meses antes (PD interna atual), k = 1 .. persistência − 1
    for k in range(1, params['persistencia_meses']):
        g, r = np.full(n, np.nan), np.full(n, np.nan)
        for i in np.flatnonzero(~np.isnan(edf)):
            v, _ = _observacao(series[K.cnpj_kmv.iloc[i]], db - pd.DateOffset(months=k))
            if np.isfinite(v): g[i] = indice_grau(min(v * escala_pd[i], 1.0), esc) - equiv[i]; r[i] = np.log(max(v * escala_pd[i], 1e-12) / pdi_int[i])
        passados.append((g - _relativo(g, chave), np.exp(r - _relativo(r, chave)), r))
    RD = params['razao_divergencia']
    def acima(nv, rr, l_): return bool(l_ > 0 and (nv >= params['notches_divergencia'] or rr >= RD))      # S2: mercado pior, por notches ou pela razão
    def abaixo(nv, rr, l_): return bool(l_ < 0 and (nv <= -params['notches_inversa'] or rr <= 1 / RD))   # S6: mercado melhor, idem

    def mediana(sk, d):
        """(mediana da EDF na data, 'setor' ou 'amostra')."""
        v = setorial.get((pd.Timestamp(d), sk))
        return (v, 'setor') if v else (amostra.get(pd.Timestamp(d), np.nan), 'amostra')

    linhas, nao_reacao, sem_casamento = [], [], 0
    for i in range(n):
        t = T.iloc[i]; casamento, ck = K.casamento.iloc[i], K.cnpj_kmv.iloc[i]; c = t.cnpj; sk = chave[i]
        sinais, motivos, s2_ok = [], [], True
        nome = t.razao_social or base.nomes.get(ck, '') or (base.nomes_grupo.get(c, '') if c else '')
        # contexto do setor no universo do KMV, sempre
        contexto = np.nan
        if d0_univ is not None:
            usa = sk if setorial.get((db, sk)) and setorial.get((d0_univ, sk)) else ''
            a, b = mediana(usa, d0_univ)[0], mediana(usa, db)[0]; contexto = b / a - 1 if a else np.nan
        # S1
        if c and not t.em_default_interno:
            ev = [x for x in base.eventos if x[:8] == c[:8]]
            if ev or any(x[:8] == c[:8] for x in base.falidas):
                x = c if c in ev else (ev[0] if ev else '')
                txt = base.detalhe.get(c[:8]) or (base.eventos[x] if x else 'emissor FALIDA no cadastro da CVM')
                sinais.append('S1'); motivos.append(f'S1 evento formal ({txt}) sem default interno')
        # S2 e S6
        if ck:
            niveis = f'mercado {graus[int(mercado[i])]} contra interno {graus[int(equiv[i])]}, gap de {int(gap[i]):+d} menos a mediana de {_n(gap_setor[i])} da carteira ou do setor, gap relativo de {_n(rel[i])}; EDF/PD interna de {_n(rz[i])}x contra a mediana de {_n(np.exp(lr_setor[i]))}x, razão relativa de {_n(rrel[i])}x'
            hist = [(a[i], b[i], c_[i]) for a, b, c_ in passados]; verificavel = not any(np.isnan(h[2]) for h in hist)
            if acima(rel[i], rrel[i], lr[i]):
                if not verificavel: sinais.append('S2'); s2_ok = False; motivos.append(f'{SEM_PERSISTENCIA} ({niveis})')
                elif all(acima(*h) for h in hist): sinais.append('S2'); motivos.append(f'S2 {niveis}, em {params["persistencia_meses"]} mês(es) seguidos')
        # S3
        variacao = np.nan
        if ck:
            v0, d0 = _observacao(series[ck], inicio)
            if np.isfinite(v0) and v0 > 0:
                v0 = v0 * escala_pd[i]; variacao = edf[i] / v0
                sk_ck = setor_de.get(ck, ''); usa = sk_ck if setorial.get((db, sk_ck)) and setorial.get((d0, sk_ck)) else ''
                m0, m1 = mediana(usa, d0)[0], mediana(usa, db)[0]; ref = v0 * m1 / m0; razao = edf[i] / ref
                if razao >= params['razao_edf'] and edf[i] - ref >= params['alta_edf_pp']:
                    rev, ant = t.data_ultima_revisao_rating, str(t.rating_interno_anterior).strip().upper()
                    antiga = pd.notna(rev) and rev < inicio; igual = ant != '' and ant == str(t.rating_interno).strip().upper()
                    if antiga or igual:
                        por = f'rating revisto pela última vez em {rev:%d/%m/%Y}' if antiga else 'rating igual ao anterior'
                        sinais.append('S3'); motivos.append(f'S3 EDF de {_pct(v0)} para {_pct(edf[i])} em {janela} meses, {_n(razao)}x além do movimento {"do setor" if usa else "da amostra"}, e {por}')
                    elif pd.isna(rev) and ant == '': nao_reacao.append(nome or c)
        # S4
        sp = None
        if ck and c:
            sp = pd_spread(base.papeis[base.papeis.cnpj.astype(str).str[:8] == c[:8]], base, params['criterios_spread'])
            if sp and indice_grau(sp['pd'], esc) > equiv[i] + params['folga_spread_notches']:
                sinais.append('S4'); motivos.append(motivo_s4(sp, graus[int(equiv[i])]))
        # S5
        atual = anterior = np.nan
        bal = balancos(base, c)
        if bal is not None:
            a, b = bal; anterior, atual = float(a.altman_zem), float(b.altman_zem)
            if a.zona_altman_zem in ZONAS and b.zona_altman_zem in ZONAS and ZONAS.index(a.zona_altman_zem) - ZONAS.index(b.zona_altman_zem) >= params['queda_escore_faixas']:
                sinais.append('S5'); motivos.append(f'S5 Z″-EM de {_n(anterior)} ({a.zona_altman_zem}, {a.data_balanco:%m/%Y}) para {_n(atual)} ({b.zona_altman_zem}, {b.data_balanco:%m/%Y})')
        # S6
        if ck:
            hist = [(a[i], b[i], c_[i]) for a, b, c_ in passados]
            if abaixo(rel[i], rrel[i], lr[i]) and all(abaixo(*h) for h in hist):
                sinais.append('S6'); motivos.append(f'S6 {niveis}')
        rev = t.data_ultima_revisao_rating
        if sinais and pd.notna(rev) and rev < db - pd.DateOffset(months=params['meses_sem_revisao']): motivos.append(f'rating sem revisão desde {rev:%d/%m/%Y}')
        if casamento == 'nenhum': sem_casamento += 1
        linhas.append(dict(cnpj=c, razao_social=nome, casamento=casamento, setor=setor[i] or nomes_setor.get(sk, ''), rating_interno=t.rating_interno, pd_interna_12m=float(t.pd_interna_12m),
                           rating_equivalente_interno=graus[int(equiv[i])], edf=edf[i], rating_mercado=graus[int(mercado[i])] if np.isfinite(mercado[i]) else '', flag_mercado=getattr(base, 'flags_mercado', {}).get(ck, ''), gap_notches=gap[i], gap_setor=gap_setor[i],
                           gap_relativo=rel[i], razao_edf_pd=rz[i], razao_relativa=rrel[i], edf_variacao_janela=variacao, pd_implicita_spread=sp['pd'] if sp else np.nan, pd_implicita_inf=sp['inf'] if sp else np.nan, pd_implicita_sup=sp['sup'] if sp else np.nan,
                           grau_implicito_spread=pdi_.rotulo_grau(sp['pd']) if sp else '', n_papeis_spread=sp['n'] if sp else 0, flags_spread=sp['flags'] if sp else '', pd_q_max_excluido=sp['pd_max_excluido'] if sp else np.nan, pd_implicita_alfabeta=sp['alfabeta'] if sp else np.nan, escore_atual=atual, escore_anterior=anterior, sinais=';'.join(sinais),
                           severidade=com_cobertura(severidade(sinais, s2_ok), bool(np.isfinite(mercado[i]))), motivos='; '.join(motivos), ead_total=float(t.ead_total), contexto_setor=contexto))
    if sem_casamento: avisos.append(f'{sem_casamento} tomador(es) sem casamento no mercado não recebem S2, S3, S4 nem S6; S1 e S5 dependem de evento ou balanço pelo CNPJ.')
    if nao_reacao: avisos.append(f'S3 não avaliado em {len(nao_reacao)} tomador(es) com EDF em alta, sem data de revisão nem rating anterior.')
    R = pd.DataFrame(linhas, columns=COLUNAS_SAIDA)
    ordem = R.severidade.map(SEVERIDADES.index)
    return R.assign(_o=ordem).sort_values(['_o', 'ead_total'], ascending=[True, False], kind='stable').drop(columns='_o').reset_index(drop=True), avisos

def concordancia(resultado):
    """(contagens, % por linha, resumo) da matriz rating_equivalente_interno × rating_mercado, nos tomadores com rating de mercado. Percentuais em fração.
    O resumo traz também a cobertura (tomadores e EAD com rating de mercado) e, por rating interno, os tomadores sem rating de mercado (sem_rating)."""
    graus = list(migracao.carrega_escala().grau); X = resultado[resultado.rating_mercado != '']
    fora = resultado[resultado.rating_mercado == '']; n_tot = len(resultado); ead_tot = float(resultado.ead_total.sum()); ead_av = float(X.ead_total.sum())
    sem_rating = fora.rating_equivalente_interno.value_counts().reindex(graus, fill_value=0).astype(int)
    C = pd.crosstab(X.rating_equivalente_interno, X.rating_mercado).reindex(index=graus, columns=graus, fill_value=0)
    C.index.name, C.columns.name = 'rating_equivalente_interno', 'rating_mercado'
    P = C.div(C.sum(axis=1).replace(0, np.nan), axis=0)
    g = X.gap_notches.values.astype(float); tem = len(g) > 0
    f = lambda m: float(np.mean(m)) if tem else np.nan
    return C, P, dict(tomadores=int(len(g)), diagonal=f(g == 0), dois_ou_mais=f(np.abs(g) >= 2), mercado_pior=f(g > 0), mercado_melhor=f(g < 0), assimetria=f(g > 0) - f(g < 0),
                      total=int(n_tot), sem_rating_mercado=int(len(fora)), cobertura=len(g) / n_tot if n_tot else np.nan, ead_total=ead_tot, ead_avaliada=ead_av,
                      cobertura_ead=ead_av / ead_tot if ead_tot > 0 else np.nan, sem_rating=sem_rating.to_dict())
