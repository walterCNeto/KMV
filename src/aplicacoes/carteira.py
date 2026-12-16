"""Carteira consolidada por instrumento (debêntures, CRI/CRA e empréstimos): valor de modelo, PD P e implícita, LGD, EAD, ECL (banking), CS01, DV01, JTD, livro e flags. É a entrada do I3 e
do I4. Posições dos títulos são sintéticas (nominal de R$ 1 milhão ao PU par por papel; DI não incentivada no banking, o resto no trading), substituíveis por posicoes.csv
(id, quantidade, livro). O ECL só existe no banking book."""
import os
import numpy as np, pandas as pd
from scipy.stats import norm
from aplicacoes import calibra_spread as cal, curvas as cv, ecl as ec, preco

AQUI = os.path.dirname(os.path.abspath(__file__))
POSICOES = os.path.join(AQUI, 'posicoes.csv')
NOMINAL = 1e6
GRADE_T = np.unique(np.concatenate([[1 / 252, 1.0], np.arange(1, 481) / 12]))      # prazos das curvas (até 40 anos)
COLUNAS = ['data', 'id', 'tipo', 'livro', 'emissor', 'cnpj', 'ticker', 'grau', 'suporte', 'em_default', 'indexador', 'incentivada', 'especie', 'vencimento', 'duration', 'quantidade',
           'pu_mercado', 'pu_modelo', 'pu_taxa_mercado', 'pu_livre_risco', 'taxa_mercado', 'taxa_modelo', 'spread_mercado_bps', 'spread_modelo_bps', 'l_bps', 'credito_bps', 'residuo_bps',
           'valor_modelo', 'valor_mercado', 'ead', 'pd1_p', 'pd1_implicita', 'lgd', 'estagio', 'ecl', 'ecl_base', 'ecl_otimista', 'ecl_adverso', 'ecl_12m', 'ecl_vida', 'cs01', 'dv01', 'jtd',
           'flags', 'fontes_contingencia']

class Curvas:
    """P efetiva e PD implícita de cada emissor numa grade de prazos; entre os pontos, hazard constante."""
    def __init__(self, E, Gs, rot, r, alpha, beta):
        E = E.reset_index(drop=True); self.E = E
        z = cv.z_efetiva(Gs, rot)(E, GRADE_T)
        H = lambda p: np.column_stack([np.zeros(len(E)), -np.log1p(-np.clip(p, 0, 1 - 1e-12))])
        self.T = np.r_[0.0, GRADE_T]; self.HP = H(norm.cdf(z)); self.HQ = H(cv.cpd_q(z, E, GRADE_T, r, alpha=alpha, beta=beta))
        self.pos = {c: i for i, c in enumerate(E.cnpj)}
        self.raiz = {cal_raiz(c): i for i, c in reversed(list(enumerate(E.cnpj)))}
    def p(self, i): return lambda t: -np.expm1(-np.interp(t, self.T, self.HP[i]))
    def q(self, i): return lambda t: -np.expm1(-np.interp(t, self.T, self.HQ[i]))

def cal_raiz(c): return ''.join(ch for ch in str(c) if ch.isdigit())[:8]

def premio_l(C, incentivada, indexador, duration, m=1.0):
    """ℓ contínuo da calibragem na célula (indexador, faixa de duration)."""
    tab = C['l_incentivada'] if incentivada else C['l']
    return float(cal.l_dos_papeis(tab, [cal.GRUPOS[indexador]], cal.faixa(duration))[0] * m)

def posicoes(path=POSICOES):
    return pd.read_csv(path, dtype={'id': str}).set_index('id') if os.path.exists(path) else pd.DataFrame(columns=['quantidade', 'livro'])

def _linha_modelo(K, i, inst, data, curva, l, lgd, taxa_mkt, F=None):
    """Precificação de um instrumento com a curva do emissor i; em default, o valor é a recuperação (1 − LGD) × EAD."""
    res, F = preco.precifica(inst, data, curva, l, K.q(i), lgd, taxa_mkt)
    if res is None: raise ValueError('sem fluxo futuro')
    e = K.E.iloc[i]
    if bool(e.em_default): res.update(pu_modelo=(1 - lgd) * res['ead'], cs01=0.0, dv01=0.0, jtd=0.0, taxa_modelo=np.nan)
    res.update(ticker=e.ticker if e.suporte == 'nenhum' else e.ticker_ctl or e.ticker, grau=e.grau, suporte=e.suporte, em_default=bool(e.em_default),
               pd1_p=float(K.p(i)(1.0)), pd1_implicita=float(K.q(i)(1.0)), lgd=lgd, l_bps=1e4 * np.expm1(l))
    return res, F

def _spreads(x, curva, indexador):
    """Spreads efetivos (bps) de mercado e de modelo, na duration, sobre a curva do indexador."""
    from aplicacoes import debentures as db
    T = x.get('duration', np.nan)
    for a, b in (('taxa_mercado', 'spread_mercado_bps'), ('taxa_modelo', 'spread_modelo_bps')):
        t = x.get(a, np.nan); x[b] = 1e4 * db.spread_credito(indexador, 100 * t, T, curva) if np.isfinite(t) else np.nan
    x['residuo_bps'] = x['spread_mercado_bps'] - x['spread_modelo_bps']
    x['credito_bps'] = x['spread_modelo_bps'] - x.get('l_bps', np.nan)
    return x

def debentures(d, snd, agenda, K, C, curva, data, lgd, cdi, porte=None, ipca=None, var_ipca=None, log=print):
    """d: saída de debentures.monta (taxas da ANBIMA + emissor). Uma linha por papel com taxa; (linhas, fluxos)."""
    S = snd.drop_duplicates('papel').set_index('papel'); A = {k: g for k, g in agenda.groupby('papel')}; linhas, fluxos = [], []
    for x in d.itertuples():
        if not np.isfinite(x.taxa_indicativa) or x.indexador == 'emissão': continue
        y = x.taxa_indicativa / 100; flags = []
        r = dict(id=x.papel, tipo='debênture', emissor=x.emissor, cnpj=x.cnpj_emissor, indexador=x.indexador, incentivada=bool(x.incentivada), especie=x.especie, vencimento=x.vencimento,
                 pu_mercado=getattr(x, 'pu', np.nan), taxa_mercado=y, duration=x.duration_anos)
        if getattr(x, 'resgate_antecipado', False) == True: flags.append('resgate antecipado previsto')
        i = K.pos.get(x.cnpj_kmv) if isinstance(x.cnpj_kmv, str) else None
        try:
            if x.indexador not in ('DI+', '%DI', 'IPCA+', 'PRE'): raise ValueError('indexador não precificado')
            if x.papel not in S.index: raise ValueError('papel sem características no SND')
            s = S.loc[x.papel]; par = x.pu / x.pct_par * 100 if getattr(x, 'pct_par', 0) > 0 else None
            inst = preco.instrumento(s, A.get(x.papel, agenda.iloc[:0]), x.indexador, data, curva, cdi, ipca, var_ipca, par, pd.to_datetime(x.vencimento, format='%d/%m/%Y', errors='coerce'))
            if inst['vna_fonte'] != 'SND': flags.append('VNA implícito no PU par da ANBIMA')
            if inst['repactuacao']: flags.append('preço até a repactuação')
            F = preco.fluxos(inst, data, curva)
            r.update(ead=inst['saldo'] * inst['acumulado'], pu_taxa_mercado=preco.pv_mercado(F, curva, x.indexador, y))
            dur = x.duration_anos if x.duration_anos > 0 else float(np.sum(F.t * F.total * preco.df_mercado(curva, x.indexador, y, F.t.values)) / r['pu_taxa_mercado']); r['duration'] = dur
            if i is None: flags.append('emissor sem curva')
            elif pd.isna(x.especie): flags.append('sem espécie no SND')
            else:
                res, F = _linha_modelo(K, i, inst, data, curva, premio_l(C, bool(x.incentivada), x.indexador, dur, cal.multiplicador([x.cnpj_kmv], porte)[0]), lgd[x.especie], y)
                res.pop('duration'); r.update(res)
                if r['em_default']: flags.append('emissor em default')
                if r['suporte'] != 'nenhum': flags.append('suporte de grupo')
                fluxos.append(F.assign(id=x.papel))
        except (ValueError, KeyError) as e:
            flags.append(str(e).strip("'"))
        r['flags'] = flags; linhas.append(_spreads(r, curva, x.indexador))
    return linhas, fluxos

def cri_cra(t, K, C, curva, data, lgd, porte=None):
    """t: papéis de cri_cra.casa. Fluxo equivalente na duration (sem cronograma público); ℓ das incentivadas (isentos para pessoa física); LGD quirografária."""
    linhas, fluxos = [], []
    for x in t.drop_duplicates('papel').itertuples():
        flags = ['fluxo equivalente na duration', 'espécie não informada (LGD quirografária)']
        y = x.taxa_indicativa / 100
        r = dict(id=x.papel, tipo='CRI/CRA', emissor=x.devedor, cnpj=x.cnpj_emissor if isinstance(x.cnpj_emissor, str) else '', indexador=x.indexador, incentivada=True, especie='quirografaria',
                 vencimento=f'{x.vencimento:%d/%m/%Y}' if pd.notna(x.vencimento) else '', pu_mercado=x.pu, taxa_mercado=y, duration=x.duration_anos)
        i = K.raiz.get(cal_raiz(x.cnpj_emissor)) if isinstance(x.cnpj_emissor, str) else None
        if not (np.isfinite(y) and x.pu > 0 and x.duration_anos > 0 and x.indexador in ('DI+', '%DI', 'IPCA+', 'PRE')): flags.append('sem taxa, PU ou duration')
        elif not isinstance(x.cnpj_emissor, str): flags.append('sem devedor identificado (lastro pulverizado ou nome sem CNPJ)')
        elif i is None: flags.append('devedor sem curva')
        else:
            F = preco.bullet(x.pu, x.duration_anos, x.indexador, data, curva, y)
            res, F = _linha_modelo(K, i, dict(indexador=x.indexador, saldo=x.pu, acumulado=1.0, fluxo=F), data, curva, premio_l(C, True, x.indexador, x.duration_anos, cal.multiplicador([K.E.cnpj[i]], porte)[0]), lgd['quirografaria'], y)
            res.pop('duration'); r.update(res); fluxos.append(F.assign(id=x.papel))
            if r['em_default']: flags.append('emissor em default')
            if r['suporte'] != 'nenhum': flags.append('suporte de grupo')
        r['flags'] = flags; linhas.append(_spreads(r, curva, x.indexador))
    return linhas, fluxos

def emprestimos(carteira, K, curva, data, lgd, sintetica=True):
    """Empréstimos: valor de modelo (sem ℓ), riscos e ECL com desconto pela taxa do contrato."""
    linhas, fluxos = [], []
    for x in carteira.itertuples():
        flags = ['base sintética'] if sintetica else []
        r = dict(id=x.contrato, tipo='empréstimo', livro='banking', cnpj=x.cnpj, especie=x.garantia, vencimento=f'{x.vencimento:%d/%m/%Y}', quantidade=1.0, incentivada=False)
        inst = ec.instrumento(x, data); idx = inst['indexador']; r['indexador'] = idx; y = inst['c']; r['taxa_mercado'] = y
        i = K.raiz.get(cal_raiz(x.cnpj))
        F = preco.fluxos(inst, data, curva); r['ead'] = x.saldo
        if i is None:
            flags.append('devedor sem curva'); r['flags'] = flags; linhas.append(r); continue
        e = K.E.iloc[i]; l = lgd[x.garantia]
        res, F = _linha_modelo(K, i, inst, data, curva, 0.0, l, y); res.pop('l_bps')
        r.update(res); r['emissor'] = e.empresa
        est = ec.estagio(e.grau, x.grau_originacao, r['pd1_p'], r['em_default'], bool(x.problematico))
        df = lambda t, idx=idx, y=y: preco.df_mercado(curva, idx, y, t)      # taxa efetiva do contrato
        r.update(_ecl(F, df, K.p(i), l, est, x.saldo))
        r['flags'] = flags; linhas.append(r); fluxos.append(F.assign(id=x.contrato))
    return linhas, fluxos

def _ecl(F, df, p, lgd, est, ead0):
    o = ec.ecl(F.t.values, F.saldo_antes.values, df, p, lgd, est, ead0)
    return dict(estagio=est, ecl=o['ponderada'], ecl_base=o['base'], ecl_otimista=o['otimista'], ecl_adverso=o['adverso'], ecl_12m=o['ecl_12m'], ecl_vida=o['ecl_vida'])

def consolida(deb, cri, emp, K, curva, data, pos=None, fontes_flag=''):
    """Junta as três listas (linhas, fluxos): posições, ECL dos títulos no banking book, valores da posição. Devolve (instrumentos, fluxos)."""
    pos = posicoes() if pos is None else pos
    F = [f for _, fl in (deb, cri, emp) for f in fl]; F = pd.concat(F, ignore_index=True) if F else pd.DataFrame(columns=['id'])
    por_id = {k: g for k, g in F.groupby('id')}
    linhas = []
    for r in deb[0] + cri[0]:
        ead = r.get('ead', np.nan)
        if not np.isfinite(ead): ead = r.get('pu_mercado', np.nan)
        r['livro'] = 'banking' if r['tipo'] == 'debênture' and r['indexador'] in ('DI+', '%DI') and not r['incentivada'] else 'trading'
        q = NOMINAL / ead if ead and ead > 0 else np.nan
        if r['id'] in pos.index: q, r['livro'] = float(pos.quantidade[r['id']]), pos.livro[r['id']]
        r['quantidade'] = q; r['ead'] = ead
        if r['livro'] == 'banking' and 'pd1_p' in r:
            i = K.raiz.get(cal_raiz(r['cnpj']))
            fl = por_id[r['id']]; est = ec.estagio(r['grau'] if r['grau'] != 'D' else ec.GRAUS[-1], None, r['pd1_p'], r['em_default'])
            if i is not None:
                df = lambda t, r=r: preco.df_mercado(curva, r['indexador'], r['taxa_mercado'], t)
                r.update(_ecl(fl, df, K.p(i), r['lgd'], est, ead))
        linhas.append(r)
    linhas += emp[0]
    T = pd.DataFrame(linhas)
    for c in COLUNAS:
        if c not in T: T[c] = np.nan
    q = T.quantidade.astype(float)
    T['valor_modelo'] = T.pu_modelo * q; T['valor_mercado'] = T.pu_mercado * q; T['ead'] = T.ead * q
    for c in ('ecl', 'ecl_base', 'ecl_otimista', 'ecl_adverso', 'ecl_12m', 'ecl_vida', 'cs01', 'dv01', 'jtd'): T[c] = T[c] * np.where(T.tipo == 'empréstimo', 1.0, q)
    emp_m = T.tipo == 'empréstimo'; T.loc[emp_m, 'valor_modelo'] = T.pu_modelo[emp_m]
    T['data'] = data; T['fontes_contingencia'] = fontes_flag
    T['flags'] = T['flags'].map(lambda f: '; '.join(f) if isinstance(f, list) else '')
    T['incentivada'] = T.incentivada.fillna(False).astype(bool); T['em_default'] = T.em_default.fillna(False).astype(bool)
    return T[COLUNAS], F

# ------------------------------------------------------------------ validação (três casas)
def relatorio(T, rot):
    """Texto: erro de PU contra a ANBIMA (10 papéis e geral), cobertura de CRI/CRA, ECL da carteira e distribuição de CS01 e JTD por grau."""
    L = []; p = L.append
    tab = lambda x: p(x.to_string(index=False, float_format=lambda v: f'{v:.3f}', na_rep='-'))
    d = T[(T.tipo == 'debênture') & T.pu_taxa_mercado.notna() & T.pu_mercado.gt(0)].copy()
    d['erro_pu'] = d.pu_taxa_mercado - d.pu_mercado; d['erro_pct'] = 100 * d.erro_pu / d.pu_mercado
    # erro em bps: diferença de taxa que explica o erro de preço, pela duration
    d['erro_bps'] = -1e4 * (d.erro_pu / d.pu_mercado) / d.duration.clip(lower=1 / 12) * (1 + d.spread_mercado_bps.fillna(0) / 1e4)
    p('\n== Erro de PU contra a ANBIMA (fluxo do SND descontado na taxa indicativa) ==')
    dez = []
    for idx, n in (('DI+', 4), ('IPCA+', 3), ('%DI', 2), ('PRE', 1)):
        x = d[d.indexador == idx].sort_values('id'); dez.append(x.iloc[np.linspace(0, len(x) - 1, min(n, len(x))).astype(int)])
    dez = pd.concat(dez)
    tab(dez[['id', 'indexador', 'duration', 'pu_mercado', 'pu_taxa_mercado', 'erro_pu', 'erro_bps']])
    def resumo(x): return dict(n=len(x), erro_pct_mediano_abs=x.erro_pct.abs().median(), erro_pct_p90=x.erro_pct.abs().quantile(.9), erro_bps_mediano_abs=x.erro_bps.abs().median(),
                              erro_bps_p90=x.erro_bps.abs().quantile(.9), dentro_10bps_pct=100 * (x.erro_bps.abs() <= 10).mean())
    p('Geral, por indexador:'); tab(pd.DataFrame([dict(indexador=k, **resumo(v)) for k, v in d.groupby('indexador')] + [dict(indexador='todos', **resumo(d))]))
    p(f'Debêntures com taxa: {int((T.tipo == "debênture").sum())}; com fluxo {len(d)}; com preço de modelo {int(((T.tipo == "debênture") & T.pu_modelo.notna()).sum())}')
    m = T[(T.tipo != 'empréstimo') & T.pu_modelo.notna() & T.pu_mercado.gt(0) & ~T.em_default]
    e = 100 * (m.pu_modelo / m.pu_mercado - 1)
    p(f'Preço de modelo × ANBIMA (fora de default, n = {len(m)}): erro % mediano {e.median():.3f}, mediano absoluto {e.abs().median():.3f}; resíduo de spread mediano {m.residuo_bps.median():.3f} bps')
    p('\n== CRI e CRA ==')
    c = T[T.tipo == 'CRI/CRA']
    if not len(c): p('sem dado (fonte indisponível além da tolerância)')
    else:
        ident = c.cnpj.astype(str).str.len() == 14
        p(f'{len(c)} papéis; devedor identificado {int(ident.sum())} ({100 * ident.mean():.3f}%); com curva e preço de modelo {int(c.pu_modelo.notna().sum())} ({100 * c.pu_modelo.notna().mean():.3f}%); devedores distintos com preço {c[c.pu_modelo.notna()].cnpj.nunique()}')
    p('\n== ECL da carteira sintética de empréstimos, por estágio e cenário (R$ mi) ==')
    for nome, x in (('empréstimos', T[T.tipo == 'empréstimo']), ('títulos no banking book', T[(T.tipo != 'empréstimo') & (T.livro == 'banking')])):
        x = x[x.ecl.notna()]
        if not len(x): continue
        g = x.groupby('estagio').agg(n=('id', 'size'), ead=('ead', 'sum'), ecl_base=('ecl_base', 'sum'), ecl_otimista=('ecl_otimista', 'sum'), ecl_adverso=('ecl_adverso', 'sum'),
                                     ecl=('ecl', 'sum'), ecl_12m=('ecl_12m', 'sum'), ecl_vida=('ecl_vida', 'sum'))
        g.loc['total'] = g.sum()
        g[g.columns[1:]] = g[g.columns[1:]] / 1e6
        g['ecl_sobre_ead_pct'] = 100 * g.ecl / g.ead; g['n'] = g.n.astype(int)
        p(f'{nome}:'); tab(g.reset_index().assign(estagio=lambda t: t.estagio.map(lambda v: v if v == 'total' else str(int(v)))))
    p('\n== CS01 e JTD por grau (R$; posição sintética de R$ 1 mi por título) ==')
    x = T[T.cs01.notna()]
    g = x.groupby('grau').agg(n=('id', 'size'), ead_mi=('ead', 'sum'), cs01_total=('cs01', 'sum'), cs01_mediano=('cs01', 'median'), jtd_total_mi=('jtd', 'sum'), jtd_mediano=('jtd', 'median'))
    g = g.reindex([k for k in rot if k in g.index]); g['ead_mi'] /= 1e6; g['jtd_total_mi'] /= 1e6
    tab(g.reset_index())
    return '\n'.join(L)
