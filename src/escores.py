"""Escores contábeis de insolvência (Altman Z, Z′, Z″, Z″-EM, Springate, Zmijewski, Kanitz e, para financeiras, o Z de estabilidade de Boyd-Graham) para
corroborar a PD do Merton/KMV. Uma função por escore, cada uma devolve (valor, motivo): valor vazio (None) com o motivo quando algum denominador é zero ou
negativo ou falta uma conta; nunca se inventa valor. As zonas ficam nas constantes abaixo.
Uso: python src/escores.py <base> <data-base AAAA-MM-DD>  -> saida/historico/escores_<data-base>.csv e saida/historico/escores_painel.parquet
(entradas: work/balancos.parquet de build_cvm.py, work/resultado.csv do kmv.py, work/tickers.csv, raw/cad_cia_aberta.csv e os preços do histórico)."""
import glob, math, os, sys
import numpy as np, pandas as pd

# --- setores financeiros (mesma lista usada para excluir financeiras do KMV) e holdings financeiras fora deles
FIN_SET = {'Bancos', 'Seguradoras e Corretoras', 'Intermediação Financeira', 'Bolsas de Valores/Mercadorias e Futuros',
           'Arrendamento Mercantil', 'Securitização de Recebíveis', 'Crédito Imobiliário', 'Factoring',
           'Emp. Adm. Part. - Bancos', 'Emp. Adm. Part. - Intermediação Financeira', 'Emp. Adm. Part. - Seguradoras e Corretoras',
           'Emp. Adm. Part. - Crédito Imobiliário', 'Emp. Adm. Part. - Arrendamento Mercantil', 'Emp. Adm. Part. - Securitização de Recebíveis'}
FIN_TICKERS = {'ITSA'}  # Itaúsa: holding financeira fora dos setores financeiros da CVM

# --- coeficientes e zonas (limites inferior e superior)
ALTMAN_Z = dict(x1=1.2, x2=1.4, x3=3.3, x4=0.6, x5=1.0); ZONA_ALTMAN_Z = (1.81, 2.99)
ALTMAN_ZL = dict(x1=0.717, x2=0.847, x3=3.107, x4=0.420, x5=0.998); ZONA_ALTMAN_ZL = (1.23, 2.90)
ALTMAN_ZLL = dict(x1=6.56, x2=3.26, x3=6.72, x4=1.05); ZONA_ALTMAN_ZLL = (1.10, 2.60)
ALTMAN_ZEM_CONST = 3.25; ZONA_ALTMAN_ZEM = (4.15, 5.85)
SPRINGATE = dict(a=1.03, b=3.07, c=0.66, d=0.4); SPRINGATE_CORTE = 0.862
ZMIJEWSKI = dict(c=-4.336, roa=-4.513, fin=5.679, liq=0.004); ZMIJEWSKI_CORTE = 0.5
KANITZ = dict(x1=0.05, x2=1.65, x3=3.55, x4=-1.06, x5=-0.33); ZONA_KANITZ = (-3.0, 0.0)
ZESTAB_JANELA, ZESTAB_MIN = 12, 8  # trimestres
ZESTAB_FAIXAS = (0.0, 10.0, 30.0)
# rating equivalente do Z″-EM (Altman, 2005): limite inferior do escore -> rating
RATING_ZEM = [(8.15, 'AAA'), (7.60, 'AA+'), (7.30, 'AA'), (7.00, 'AA-'), (6.85, 'A+'), (6.65, 'A'), (6.40, 'A-'), (6.25, 'BBB+'), (5.85, 'BBB'),
              (5.65, 'BBB-'), (5.25, 'BB+'), (4.95, 'BB'), (4.75, 'BB-'), (4.50, 'B+'), (4.15, 'B'), (3.75, 'B-'), (3.20, 'CCC+'), (2.50, 'CCC'),
              (1.75, 'CCC-')]  # abaixo de 1,75: D
SCORES = ['altman_z', 'altman_zl', 'altman_zll', 'altman_zem', 'springate', 'zmijewski', 'kanitz', 'z_estab']
MOTIVO_FIN = 'financeira: o escore não se aplica (plano de contas sem circulante/não circulante)'
MOTIVO_NAO_FIN = 'não financeira: o Z de estabilidade só vale para financeiras'
JANELA_CORTE_MESES = 15  # balanço mais antigo que isso não entra no corte atual
PB_MIN, PB_MAX = 0.002, 500.0  # E/PL fora disso: quantidade em escala errada, E descartado no painel

# --------------------------------------------------------------------------------------------- razões
def _v(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x) else float(x)

def _div(num, den, nome_num, nome_den):
    """(razão, motivo): vazio se faltar termo ou se o denominador for zero ou negativo."""
    n, d = _v(num), _v(den)
    if n is None: return None, f'{nome_num} ausente'
    if d is None: return None, f'{nome_den} ausente'
    if d <= 0: return None, f'{nome_den} {"= 0" if d == 0 else "< 0"}'
    return n / d, None

def passivo_total(d):
    """Passivo total = exigível (PC + PNC). (A conta 2 da CVM, "Passivo Total", inclui o PL.)"""
    pc, pnc = _v(d.get('PC')), _v(d.get('PNC'))
    return None if pc is None or pnc is None else pc + pnc

def capital_giro(d):
    ac, pc = _v(d.get('AC')), _v(d.get('PC'))
    return None if ac is None or pc is None else ac - pc

def _soma(termos):
    """termos: lista de (coef, (razão, motivo)). Soma ponderada; o primeiro motivo encontrado invalida o escore."""
    for _, (r, m) in termos:
        if r is None: return None, m
    return sum(c * r for c, (r, _) in termos), None

def _razoes_altman(d):
    at, pt = d.get('AT'), passivo_total(d)
    cg = capital_giro(d)
    return dict(x1=_div(cg, at, 'capital de giro (AC e PC)', 'AT'), x2=_div(d.get('LUCROS_RET'), at, 'lucros retidos', 'AT'),
                x3=_div(d.get('ebit'), at, 'EBIT', 'AT'), x4l=_div(d.get('PL'), pt, 'PL', 'passivo total'),
                x4=_div(d.get('E'), pt, 'valor de mercado do PL', 'passivo total'), x5=_div(d.get('receita'), at, 'receita', 'AT'))

def altman_z(d):
    """Altman (1968): 1,2 X1 + 1,4 X2 + 3,3 X3 + 0,6 X4 + 1,0 X5, com X4 = valor de mercado do PL (E do KMV) / passivo total."""
    r = _razoes_altman(d); k = ALTMAN_Z
    if _v(d.get('E')) is None: return None, 'sem valor de mercado do PL (E)'
    return _soma([(k['x1'], r['x1']), (k['x2'], r['x2']), (k['x3'], r['x3']), (k['x4'], r['x4']), (k['x5'], r['x5'])])

def altman_zl(d):
    """Altman Z′ (empresas fechadas): 0,717 X1 + 0,847 X2 + 3,107 X3 + 0,420 X4′ + 0,998 X5, X4′ = PL contábil / passivo total."""
    r = _razoes_altman(d); k = ALTMAN_ZL
    return _soma([(k['x1'], r['x1']), (k['x2'], r['x2']), (k['x3'], r['x3']), (k['x4'], r['x4l']), (k['x5'], r['x5'])])

def altman_zll(d):
    """Altman Z″ (não industriais e emergentes): 6,56 X1 + 3,26 X2 + 6,72 X3 + 1,05 X4′."""
    r = _razoes_altman(d); k = ALTMAN_ZLL
    return _soma([(k['x1'], r['x1']), (k['x2'], r['x2']), (k['x3'], r['x3']), (k['x4'], r['x4l'])])

def altman_zem(d):
    """Altman Z″-EM (mercados emergentes): 3,25 + Z″."""
    z, m = altman_zll(d)
    return (None, m) if z is None else (ALTMAN_ZEM_CONST + z, None)

def springate(d):
    """Springate: 1,03 A + 3,07 B + 0,66 C + 0,4 D; A = capital de giro/AT, B = EBIT/AT, C = EBT/PC, D = receita/AT."""
    k = SPRINGATE; at = d.get('AT')
    return _soma([(k['a'], _div(capital_giro(d), at, 'capital de giro (AC e PC)', 'AT')), (k['b'], _div(d.get('ebit'), at, 'EBIT', 'AT')),
                  (k['c'], _div(d.get('ebt'), d.get('PC'), 'EBT', 'PC')), (k['d'], _div(d.get('receita'), at, 'receita', 'AT'))])

def zmijewski(d):
    """Zmijewski: x = −4,336 − 4,513 LL/AT + 5,679 passivo total/AT + 0,004 AC/PC; P = 1/(1 + e^−x) (probabilidade de dificuldade financeira)."""
    k = ZMIJEWSKI; at = d.get('AT')
    x, m = _soma([(k['roa'], _div(d.get('ll'), at, 'lucro líquido', 'AT')), (k['fin'], _div(passivo_total(d), at, 'passivo total', 'AT')),
                  (k['liq'], _div(d.get('AC'), d.get('PC'), 'AC', 'PC'))])
    if x is None: return None, m
    x += k['c']
    return (1.0 / (1.0 + math.exp(-x)) if x > -700 else 0.0), None

def kanitz(d):
    """Kanitz (fator de insolvência): 0,05 LL/PL + 1,65 (AC+RLP)/(PC+PNC) + 3,55 (AC−estoques)/PC − 1,06 AC/PC − 0,33 (PC+PNC)/PL."""
    k = KANITZ; pt = passivo_total(d); pl = d.get('PL')
    ac, rlp, est = _v(d.get('AC')), _v(d.get('RLP')), _v(d.get('EST'))
    lg = _div(None if ac is None or rlp is None else ac + rlp, pt, 'AC + realizável a LP', 'passivo total')
    ls = _div(None if ac is None or est is None else ac - est, d.get('PC'), 'AC − estoques', 'PC')
    return _soma([(k['x1'], _div(d.get('ll'), pl, 'lucro líquido', 'PL')), (k['x2'], lg), (k['x3'], ls),
                  (k['x4'], _div(ac, d.get('PC'), 'AC', 'PC')), (k['x5'], _div(pt, pl, 'passivo total', 'PL'))])

def roa_anualizado(ll_trim, at):
    """ROA do trimestre anualizado (× 4), sobre o ativo total no fim do trimestre."""
    r, m = _div(ll_trim, at, 'lucro líquido do trimestre', 'AT')
    return (None if r is None else 4.0 * r), m

def z_estabilidade(roas, pl, at):
    """Z de estabilidade (Boyd e Graham, 1986): (ROA + PL/AT) / σ(ROA). O principal usa o ROA médio da janela de 12 trimestres (Laeven e Levine, 2009);
    a variante com o ROA do trimestre do balanço no numerador sai à parte. `roas`: ROA trimestral anualizado em ordem cronológica (o último é o do balanço),
    mínimo 8 observações. Devolve (z com ROA médio, motivo, z com ROA do trimestre)."""
    r = [x for x in roas if _v(x) is not None]
    if len(r) < ZESTAB_MIN: return None, f'menos de {ZESTAB_MIN} trimestres de ROA na janela de {ZESTAB_JANELA} ({len(r)})', None
    if _v(roas[-1]) is None: return None, 'ROA do trimestre ausente', None
    if _v(pl) is None: return None, 'PL ausente', None
    if _v(at) is None or at <= 0: return None, 'AT ausente ou ≤ 0', None
    cap = float(pl) / float(at)  # PL negativo é válido aqui (capital/ativo negativo)
    r = r[-ZESTAB_JANELA:]; s = float(np.std(r, ddof=1))
    if s < 1e-12: return None, 'σ(ROA) = 0', None
    return (float(np.mean(r)) + cap) / s, None, (roas[-1] + cap) / s

# --------------------------------------------------------------------------------------------- zonas
def zona3(z, cortes, nomes):
    """Três zonas: z < inferior | inferior ≤ z ≤ superior | z > superior."""
    if z is None: return None
    return nomes[0] if z < cortes[0] else (nomes[2] if z > cortes[1] else nomes[1])

NOMES_ALTMAN = ('distress', 'cinzenta', 'segura')
def zona_altman_z(z): return zona3(z, ZONA_ALTMAN_Z, NOMES_ALTMAN)
def zona_altman_zl(z): return zona3(z, ZONA_ALTMAN_ZL, NOMES_ALTMAN)
def zona_altman_zll(z): return zona3(z, ZONA_ALTMAN_ZLL, NOMES_ALTMAN)
def zona_altman_zem(z): return zona3(z, ZONA_ALTMAN_ZEM, NOMES_ALTMAN)
def zona_springate(s): return None if s is None else ('insolvente' if s < SPRINGATE_CORTE else 'solvente')
def zona_zmijewski(p): return None if p is None else ('insolvente' if p > ZMIJEWSKI_CORTE else 'solvente')
def zona_kanitz(f): return zona3(f, ZONA_KANITZ, ('insolvente', 'penumbra', 'solvente'))

def zona_z_estab(z):
    """Faixas absolutas: < 0 | 0–10 | 10–30 | > 30."""
    if z is None: return None
    a, b, c = ZESTAB_FAIXAS
    return '< 0' if z < a else ('0–10' if z < b else ('10–30' if z <= c else '> 30'))

def quintis(s):
    """Quintil (Q1 = menor Z de estabilidade, mais frágil … Q5) da própria amostra financeira; vazio onde o escore é vazio."""
    s = pd.Series(s, dtype=float); out = pd.Series(index=s.index, dtype=object); v = s.dropna()
    if len(v) >= 5: out[v.index] = pd.qcut(v.rank(method='first'), 5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5']).astype(str)
    return out

def rating_zem(z):
    """Rating equivalente de Altman (2005) para o Z″-EM."""
    if z is None: return None
    return next((r for lim, r in RATING_ZEM if z >= lim), 'D')

def winsoriza(s, p=0.01):
    """Winsoriza em p / 1−p. Só para relatórios: nunca é aplicado aos escores gravados."""
    s = pd.Series(s, dtype=float); lo, hi = s.quantile(p), s.quantile(1 - p)
    return s.clip(lo, hi)

FUNCS = dict(altman_z=altman_z, altman_zl=altman_zl, altman_zll=altman_zll, altman_zem=altman_zem, springate=springate, zmijewski=zmijewski, kanitz=kanitz)
ZONAS = dict(altman_z=zona_altman_z, altman_zl=zona_altman_zl, altman_zll=zona_altman_zll, altman_zem=zona_altman_zem, springate=zona_springate,
             zmijewski=zona_zmijewski, kanitz=zona_kanitz, z_estab=zona_z_estab)

def escora(d, financeira):
    """Todos os escores de um balanço. d: AT, AC, EST, RLP, PC, PNC, PL, LUCROS_RET, receita, ebit, ebt, ll e, opcional, E (valor de mercado do PL).
    Financeiras: os escores do tipo Altman/Springate/Zmijewski/Kanitz ficam vazios (o Z de estabilidade é calculado à parte, com a série de ROA)."""
    out = {}
    for k, f in FUNCS.items():
        if financeira: v, m = None, MOTIVO_FIN
        else: v, m = f(d)
        out[k] = v; out[f'zona_{k}'] = ZONAS[k](v); out[f'motivo_{k}'] = m
    out['rating_altman_zem'] = rating_zem(out['altman_zem'])
    return out

# --------------------------------------------------------------------------------------------- painel
INSUMOS = {'AT': 'AT', 'AC': 'AC', 'EST': 'EST', 'RLP': 'RLP', 'PC': 'PC', 'PNC': 'PNC', 'PL': 'PL', 'LUCROS_RET': 'LUCROS_RET',
           'receita': 'receita_ttm', 'ebit': 'ebit_ttm', 'ebt': 'ebt_ttm', 'll': 'll_ttm'}

def escora_balancos(B, financeira, E=None):
    """Escores de uma tabela de balanços (colunas de work/balancos.parquet). `financeira`: Series booleana por cnpj ou por linha; `E`: Series de valor de mercado por linha."""
    fin = financeira.values if hasattr(financeira, 'values') else np.full(len(B), bool(financeira))
    Ev = E.values if E is not None else np.full(len(B), np.nan)
    cols = {k: B[c].values for k, c in INSUMOS.items()}
    res = []
    for i in range(len(B)):
        d = {k: v[i] for k, v in cols.items()}; d['E'] = Ev[i]
        res.append(escora(d, bool(fin[i])))
    R = pd.DataFrame(res, index=B.index)
    for k in ('altman_z', 'altman_zl', 'altman_zll', 'altman_zem', 'springate', 'zmijewski', 'kanitz'): R[k] = R[k].astype(float)
    return R

def z_estab_painel(B, fin):
    """Z de estabilidade por balanço de financeiras: janela de 12 trimestres (mín. 8) de ROA trimestral anualizado até o balanço, só com balanços já
    recebidos (dt_receb ≤ dt_receb do balanço). Retorna DataFrame (z_estab com ROA médio da janela, zona, motivo, z_estab_roa_trim) indexado como B."""
    out = pd.DataFrame(index=B.index, columns=['z_estab', 'motivo_z_estab', 'z_estab_roa_trim'], dtype=object)
    out['motivo_z_estab'] = MOTIVO_NAO_FIN
    sel = B[fin.values] if hasattr(fin, 'values') else B
    for _, g in sel.sort_values('dt_refer').groupby('cnpj'):
        g = g.drop_duplicates('dt_refer', keep='last')
        roa = [roa_anualizado(a, b)[0] for a, b in zip(g.ll_trim, g.AT)]
        for j, (idx, r) in enumerate(g.iterrows()):
            ini = r.dt_refer - pd.DateOffset(years=3)
            ok = [(g.dt_refer.iloc[k] > ini) and (g.dt_receb.iloc[k] <= r.dt_receb) for k in range(j + 1)]
            janela = [roa[k] for k in range(j + 1) if ok[k]][-ZESTAB_JANELA:]
            # a série precisa terminar no balanço atual
            if not ok[j]: z, m, zt = None, 'balanço fora da janela', None
            else: z, m, zt = z_estabilidade(janela, r.PL, r.AT)
            out.at[idx, 'z_estab'] = z; out.at[idx, 'motivo_z_estab'] = m; out.at[idx, 'z_estab_roa_trim'] = zt
    out['z_estab'] = out.z_estab.astype(float); out['z_estab_roa_trim'] = out.z_estab_roa_trim.astype(float)
    out['zona_z_estab'] = [zona_z_estab(None if pd.isna(z) else z) for z in out.z_estab]
    return out

def valor_mercado_painel(B, tickers, precos, max_dias=7):
    """E = Σ qtd × preço por classe (ON, PN) no último pregão ≤ dt_receb (até `max_dias` antes). Vazio, com motivo, se faltar preço de alguma classe com
    ações, se não houver ticker ou se E/PL ficar fora de [PB_MIN, PB_MAX] (quantidade em escala errada). Retorna (E, motivo)."""
    tk = tickers[tickers.classe.isin(['ON', 'PN'])].groupby(['cnpj', 'classe']).ticker.apply(list).to_dict()
    ser = {t: g.sort_values('date').set_index('date').close for t, g in precos.groupby('ticker')}
    def preco(ts, dia):
        for t in ts:
            s = ser.get(t)
            if s is None: continue
            s = s[s.index <= dia]
            if len(s) and (dia - s.index[-1]).days <= max_dias: return float(s.iloc[-1])
        return None
    E, M = [], []
    ini = min((g.index[0] for g in ser.values() if len(g)), default=None)  # o histórico de preços do repositório começa aqui
    for r in B.itertuples():
        dia = pd.Timestamp(r.dt_receb); e, m, achou = 0.0, None, False
        if ini is None or dia < ini - pd.Timedelta(days=max_dias): E.append(np.nan); M.append('sem histórico de preços na data'); continue
        for cls, q in (('ON', r.qt_on), ('PN', r.qt_pn)):
            if _v(q) is None or q <= 0: continue
            ts = tk.get((r.cnpj, cls))
            if not ts: m = f'sem ticker de {cls}'; break
            p = preco(ts, dia)
            if p is None: m = f'sem preço de {cls} em {dia.date()}'; break
            e += q * p; achou = True
        if m is None and not achou: m = 'sem quantidade de ações ON/PN (composição de capital)'
        if m is None and _v(r.PL) is not None and r.PL > 0 and not (PB_MIN <= e / r.PL <= PB_MAX): m = 'E/PL implausível (escala da quantidade)'
        E.append(np.nan if m else e); M.append(m)
    return pd.Series(E, index=B.index), pd.Series(M, index=B.index)

def painel(BAL, cad, tickers, precos):
    """Painel: um registro por companhia × balanço (DFP e ITR) com escores, zonas e motivos. O Altman Z original usa E só quando há preço na data
    (dt_receb); sem preço, fica vazio e valem Z′ e Z″ (contábeis)."""
    B = BAL.merge(cad[['cnpj', 'setor', 'financeira']], on='cnpj', how='inner').reset_index(drop=True)
    E, mE = valor_mercado_painel(B[~B.financeira], tickers, precos) if len(precos) else (pd.Series(dtype=float), pd.Series(dtype=object))
    B['E_mercado'] = E.reindex(B.index); B['motivo_E'] = mE.reindex(B.index)
    R = escora_balancos(B, B.financeira, B.E_mercado)
    sem_e = (~B.financeira) & B.E_mercado.isna()
    R.loc[sem_e, 'motivo_altman_z'] = B.motivo_E[sem_e].fillna('sem valor de mercado do PL (E)')
    Z = z_estab_painel(B, B.financeira)
    out = pd.concat([B.drop(columns=['motivo_E']), R, Z], axis=1)
    out['quintil_z_estab'] = quintis(out.z_estab)
    return out

# --------------------------------------------------------------------------------------------- corte atual, entradas e saídas
COLS_ESCORES = [c for k in SCORES for c in (k, f'zona_{k}', f'motivo_{k}')]
COLS_SAIDA = ['cnpj', 'ticker', 'setor', 'financeira', 'doc', 'tipo', 'plano', 'data_balanco', 'dt_receb', 'AT', 'PL', 'E_mercado'] + \
             [c for k in SCORES for c in ((k, f'zona_{k}', 'rating_altman_zem', f'motivo_{k}') if k == 'altman_zem' else (k, f'zona_{k}', f'motivo_{k}'))] + \
             ['z_estab_roa_trim', 'quintil_z_estab', 'motivo_geral']

def le_cadastro(raw_cad, tickers):
    """Todas as companhias do cadastro da CVM (cnpj, nome, setor, situação, financeira). Financeira = setor financeiro ou ticker em FIN_TICKERS."""
    c = pd.read_csv(raw_cad, sep=';', encoding='latin1', dtype=str).sort_values('DT_REG').drop_duplicates('CNPJ_CIA', keep='last')
    c = c.rename(columns={'CNPJ_CIA': 'cnpj', 'DENOM_SOCIAL': 'nome', 'SETOR_ATIV': 'setor', 'SIT': 'situacao_cvm'})[['cnpj', 'nome', 'setor', 'situacao_cvm']]
    fin_tk = set(tickers.cnpj[tickers.ticker.str[:4].isin(FIN_TICKERS)])
    c['financeira'] = c.setor.isin(FIN_SET) | c.cnpj.isin(fin_tk)
    return c

def le_precos(hist):
    """Preços de todas as rodadas do histórico (precos_*.parquet), um por ticker × data."""
    fs = sorted(glob.glob(os.path.join(hist, 'precos_*.parquet')))
    P = pd.concat([pd.read_parquet(f, columns=['ticker', 'date', 'close']) for f in fs], ignore_index=True) if fs else pd.DataFrame(columns=['ticker', 'date', 'close'])
    P['date'] = pd.to_datetime(P.date); return P.drop_duplicates(['ticker', 'date'], keep='last')

def corte(P, cad, data_base, resultado, tickers):
    """Corte atual: por companhia do cadastro, o balanço mais recente com dt_receb ≤ data-base (point-in-time). Altman Z com o E do KMV (resultado.csv) na data-base.
    Balanço com mais de JANELA_CORTE_MESES meses: escores vazios (motivo). Companhia sem balanço de 2010 em diante: linha com o motivo."""
    db = pd.Timestamp(data_base)
    A = P[P.dt_receb <= db].sort_values(['cnpj', 'dt_refer', 'dt_receb']).drop_duplicates('cnpj', keep='last').drop(columns=['setor', 'financeira'])
    C = cad.merge(A, on='cnpj', how='left')
    an = resultado[resultado.status == 'analisada'].drop_duplicates('cnpj').set_index('cnpj')
    tk = tickers.assign(o=tickers.classe.map({'ON': 0, 'PN': 1, 'UNIT': 2}).fillna(3)).sort_values(['cnpj', 'o', 'ticker']).drop_duplicates('cnpj').set_index('cnpj').ticker
    C['ticker'] = C.cnpj.map(an.ticker).fillna(C.cnpj.map(tk))
    C['E_mercado'] = C.cnpj.map(an.E)
    exc = resultado.drop_duplicates('cnpj').set_index('cnpj')
    com = C.dt_refer.notna() & ~C.financeira
    d = [dict(zip(INSUMOS, [r[c] for c in INSUMOS.values()])) | {'E': r['E_mercado']} for _, r in C[com][list(INSUMOS.values()) + ['E_mercado']].iterrows()]
    z = [altman_z(x) for x in d]
    C['altman_z'] = C.altman_z.astype(float); C['zona_altman_z'] = C.zona_altman_z.astype(object)
    C.loc[com, 'altman_z'] = [np.nan if v is None else v for v, _ in z]; C.loc[com, 'zona_altman_z'] = [zona_altman_z(v) for v, _ in z]
    mot = [m if v is None and m != 'sem valor de mercado do PL (E)' else None for v, m in z]
    sem = [v is None and m == 'sem valor de mercado do PL (E)' for v, m in z]
    mz = pd.Series(mot, index=C.index[com]); idx = C.index[com][sem]
    mz[idx] = ['sem valor de mercado do PL (E): ' + (f'fora do KMV ({exc.motivo_exclusao.get(c)})' if c in exc.index and pd.notna(exc.motivo_exclusao.get(c)) else 'companhia sem preço na rodada') for c in C.cnpj[idx]]
    C.loc[com, 'motivo_altman_z'] = mz
    C['motivo_geral'] = np.where(C.dt_refer.isna(), 'sem balanço no ITR/DFP de 2010 em diante', None)
    velho = C.dt_refer.notna() & (C.dt_refer < db - pd.DateOffset(months=JANELA_CORTE_MESES))
    C.loc[velho, 'motivo_geral'] = [f'balanço defasado ({d.date()}, mais de {JANELA_CORTE_MESES} meses antes da data-base): escores vazios' for d in C.dt_refer[velho]]
    for k in SCORES:
        C.loc[velho, [k, f'zona_{k}']] = np.nan; C.loc[velho, f'motivo_{k}'] = 'balanço defasado'
    C.loc[velho, ['rating_altman_zem', 'z_estab_roa_trim']] = np.nan
    C['quintil_z_estab'] = quintis(C.z_estab)
    return C

def saida(df):
    """Colunas e nomes de saída (data_balanco = DT_REFER)."""
    d = df.rename(columns={'dt_refer': 'data_balanco'})
    for c in COLS_SAIDA:
        if c not in d: d[c] = np.nan
    return d[COLS_SAIDA]

def razoes_relatorio(P):
    """Razões do Z″/Z′ com winsorização 1%/99%, só para relatório (os escores gravados não são winsorizados). Retorna DataFrame (média e quantis, bruto e winsorizado)."""
    pt = P.PC + P.PNC; ok = ~P.financeira & (P.AT > 0) & (pt > 0)
    X = pd.DataFrame({'X1 capital de giro/AT': (P.AC - P.PC) / P.AT, 'X2 lucros retidos/AT': P.LUCROS_RET / P.AT, 'X3 EBIT/AT': P.ebit_ttm / P.AT,
                      "X4' PL/passivo total": P.PL / pt, 'X5 receita/AT': P.receita_ttm / P.AT})[ok]
    out = {}
    for c in X:
        s = X[c].dropna(); w = winsoriza(s)
        out[c] = dict(n=len(s), media_bruta=s.mean(), media_winsor=w.mean(), p1=s.quantile(.01), mediana=s.median(), p99=s.quantile(.99), min=s.min(), max=s.max())
    return pd.DataFrame(out).T

def casos_default(P, defaults, cnpjs, data_base):
    """Escores no último balanço recebido antes do default (primeiro default por companhia, até a data-base) das companhias `cnpjs`."""
    D = defaults[defaults.data_evento <= pd.Timestamp(data_base)].sort_values('data_evento').drop_duplicates('cnpj')
    D = D[D.cnpj.isin(cnpjs)]
    X = P[['cnpj', 'dt_refer', 'dt_receb'] + COLS_ESCORES].merge(D[['cnpj', 'data_evento', 'tipo']], on='cnpj')
    X = X[X.dt_receb < X.data_evento].sort_values(['cnpj', 'dt_receb']).drop_duplicates('cnpj', keep='last')
    return X.merge(D[['cnpj']], on='cnpj')

def relatorio_validacao(C, P, casos=None):
    """Texto de validação: cobertura de cada escore, distribuição por zona e por setor, razões winsorizadas e casos conhecidos."""
    L = []; sc = [k for k in SCORES]
    n = len(C); L.append(f'Corte atual: {n} companhias do cadastro; {C.dt_refer.notna().sum()} com balanço; {C.motivo_geral.fillna("").str.startswith("balanço defasado").sum()} com balanço defasado; '
                         f'{int(C.financeira.sum())} financeiras.')
    cov = pd.DataFrame({'corte': [C[k].notna().sum() for k in sc], 'painel (balanços)': [P[k].notna().sum() for k in sc],
                        'painel (companhias)': [P.loc[P[k].notna(), 'cnpj'].nunique() for k in sc]}, index=sc)
    L.append('\nCompanhias/balanços com cada escore:\n' + cov.to_string())
    z = {k: C[f'zona_{k}'].value_counts() for k in sc}; L.append('\nDistribuição por zona (corte atual):\n' + pd.DataFrame(z).fillna(0).astype(int).to_string())
    z = {k: P[f'zona_{k}'].value_counts() for k in sc}; L.append('\nDistribuição por zona (painel, balanços):\n' + pd.DataFrame(z).fillna(0).astype(int).to_string())
    pior = dict(altman_zl='distress', altman_zll='distress', altman_zem='distress', springate='insolvente', zmijewski='insolvente', kanitz='insolvente', z_estab='< 0')
    g = C[C.setor.notna()].groupby('setor'); T = pd.DataFrame({'cias': g.size(), 'financeira': g.financeira.max()})
    for k, w in pior.items():
        T[f'% {k}'] = g.apply(lambda x, k=k, w=w: 100 * (x[f'zona_{k}'] == w).sum() / max(x[k].notna().sum(), 1)); T[f'n {k}'] = g[k].count()
    T = T[T[[f'n {k}' for k in pior]].sum(axis=1) > 0].sort_values('cias', ascending=False)
    L.append('\nPor setor (corte atual): % das companhias com escore na pior zona (distress / insolvente / Z de estabilidade < 0) e n com escore:\n' + T.round(1).to_string())
    L.append('\nRazões do Z′/Z″ no painel (winsorização 1%/99% só aqui; os escores gravados são brutos):\n' + razoes_relatorio(P).round(3).to_string())
    if casos is not None: L.append('\nCasos conhecidos no último balanço recebido antes do default:\n' + casos.to_string(index=False))
    return '\n'.join(L)

def main(base, data_base):
    work, hist = os.path.join(base, 'work'), os.path.join(base, 'saida', 'historico')
    BAL = pd.read_parquet(os.path.join(work, 'balancos.parquet'))
    tickers = pd.read_csv(os.path.join(work, 'tickers.csv'), dtype=str)
    cad = le_cadastro(os.path.join(base, 'raw', 'cad_cia_aberta.csv'), tickers)
    resultado = pd.read_csv(os.path.join(work, 'resultado.csv'), dtype={'cnpj': str})
    P = painel(BAL, cad, tickers, le_precos(hist))
    fora = BAL.cnpj[~BAL.cnpj.isin(cad.cnpj)].nunique()
    C = corte(P, cad, data_base, resultado, tickers)
    saida(P).to_parquet(os.path.join(hist, 'escores_painel.parquet'), index=False)
    saida(C).to_csv(os.path.join(hist, f'escores_{data_base}.csv'), index=False, date_format='%Y-%m-%d')
    import conhecidos
    R = resultado.assign(raiz=lambda d: d.ticker.fillna(d.tickers_fca.fillna('').str.split(',').str[0]).str[:4])
    conh = set(R.cnpj[R.raiz.isin(conhecidos.raizes())])  # lista curada (CONHECIDOS + overrides.csv) que tem default na base de eventos
    casos = casos_default(P, conhecidos.defaults(), conh, data_base)
    casos = casos.merge(cad[['cnpj', 'nome', 'setor']], on='cnpj').merge(C[['cnpj', 'ticker']], on='cnpj')
    casos = casos[['ticker', 'nome', 'data_evento', 'tipo', 'dt_refer', 'dt_receb'] + [c for k in SCORES for c in (k, f'zona_{k}')]]
    txt = relatorio_validacao(C, P, casos) + f'\n\n{fora} cnpj com balanço fora do cadastro (descartados do painel).'
    open(os.path.join(work, 'escores_validacao.txt'), 'w', encoding='utf-8').write(txt)
    print(f'escores: corte {data_base} com {len(C)} companhias; painel com {len(P)} balanços ({P.cnpj.nunique()} companhias)')
    return C, P, txt

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
