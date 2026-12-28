"""PD de 12 meses implícita no spread, por papel e por emissor, para o sinal S4 e para a coluna pd_12m da marcação. Não entra no PU, no spread, no critério nem no nível CPC 46.

  spread de crédito = ln(1 + spread de mercado − prêmio de isenção) − ℓ·porte        (taxa contínua, a mesma convenção da calibragem, calibra_spread.py)
  PD_Q = 1 − exp(−spread de crédito / LGD)                                             (LGD por espécie, lgd.csv)

PD_Q é a PD contínua (pd_12m), sem a conversão (α, β): é neutra ao risco e serve de teto da PD real. A conversão P = N((N⁻¹(Q) − α)/β), na duration, fica só como informação em
pd_p_alfabeta (com α < 0, como nas calibragens atuais, ela fica ACIMA de PD_Q). Não há segunda calibragem: ℓ, porte, α, β e o prêmio são os do projeto.

ℓ e prêmio de isenção: o isento usa o ℓ das incentivadas, que já embute a isenção (descontar também o prêmio contaria a isenção duas vezes). Só quando o indexador não tem ℓ de
incentivada o isento usa o ℓ dos tributados, com o prêmio de isenção da célula (marcacao.premio_de), se houver. Sem ℓ de nenhum dos dois, ℓ = 0 e o papel leva spread_sem_ell.

Faixa (pd_p_inf, pd_p_sup): PD_Q com ℓ no p90 e no p10 (não abaixo de zero) do ℓ implícito papel a papel na calibragem, ln(1 + spread) − crédito do modelo, na mesma célula.
Spread de crédito <= 0: PD no piso da escala (G1), flag piso.

Emissor com 2 papéis ou mais: sai da mediana, com a flag papel_discrepante, o papel com PD_Q acima de FATOR_DISCREPANTE vezes a mediana dos demais E pelo menos DIFERENCA_MINIMA
acima dela, ou com PU abaixo de PCT_PAR_DISCREPANTE % do par (parâmetros em pd_implicita.json) sem evento de default registrado (não vale para PU sobre nominal fictício, sem_vna). Se a regra tirasse todos, ninguém sai. Com um papel só, ele fica,
com a flag papel_unico."""
import json, os
import numpy as np, pandas as pd
from scipy.stats import norm
import migracao
from aplicacoes import calibra_spread as cs, marcacao as mc

DEGRAUS_MERCADO = ('1', '2', '2b', '3')      # spread observado no mercado; do degrau 4 em diante o spread vem do modelo ou da curva, e a PD seria circular
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pd_implicita.json'), encoding='utf-8') as _h: _CFG = json.load(_h)
FATOR_DISCREPANTE = float(_CFG['fator_discrepante'])
DIFERENCA_MINIMA = float(_CFG['diferenca_minima_pp']) / 100      # PD_Q − mediana dos demais, em fração
PCT_PAR_DISCREPANTE = float(_CFG['pct_par_discrepante'])
COLUNAS_PAPEL = ['spread_credito_bps', 'pd_12m', 'pd_p_inf', 'pd_p_sup', 'pd_p_alfabeta', 'pd_flags']
FLAGS = {'isento': 'isento', 'iliquido': 'ilíquido', 'subsidiaria': 'subsidiária', 'cri_cra': 'CRI/CRA', 'spread_sem_ell': 'spread_sem_ell', 'piso': 'piso', 'unico': 'papel_unico', 'discrepante': 'papel_discrepante'}

def piso():
    """PD do piso da escala (pd_grau do G1)."""
    return float(migracao.carrega_escala().pd_grau.iloc[0])

def grau(p):
    esc = migracao.carrega_escala(); return str(migracao.edf_para_grau(np.array([float(p)]), esc)[0])

def rotulo_grau(p):
    """'G5'; no último grau, que é faixa aberta, 'G7 (EDF ≥ 3,5%)' (a PD média do grau não é usada como ponto)."""
    esc = migracao.carrega_escala(); g = grau(p)
    return f'{g} (EDF ≥ {100 * float(esc.edf_min.iloc[-1]):g}%)'.replace('.', ',') if g == str(esc.grau.iloc[-1]) else g

def subsidiarias(hist, data):
    """Raízes de CNPJ ligadas ao KMV pelo grupo (grupos_<data>.csv, com suporte) e sem KMV próprio (resultado_<data>.csv)."""
    fg, fr = os.path.join(hist, f'grupos_{data}.csv'), os.path.join(hist, f'resultado_{data}.csv')
    if not (os.path.exists(fg) and os.path.exists(fr)): return set()
    raiz = lambda s: s.fillna('').astype(str).str.replace(r'\D', '', regex=True).str.zfill(14).str[:8]
    G = pd.read_csv(fg, dtype=str); R = pd.read_csv(fr, dtype=str, usecols=['cnpj', 'status'])
    return set(raiz(G.cnpj_emissor[G.suporte != 'nenhum'])) - set(raiz(R.cnpj[R.status == 'analisada']))

def _porte(cnpjs, porte):
    """calibra_spread.multiplicador com o CNPJ só em dígitos dos dois lados (os arquivos da rodada o gravam com e sem pontuação)."""
    def d(c):
        x = ''.join(ch for ch in str(c) if ch.isdigit()) if isinstance(c, str) else ''
        return x.zfill(14) if x else ''
    return cs.multiplicador([d(c) for c in cnpjs], porte and dict(porte, lnE={d(k): v for k, v in porte['lnE'].items()}))

def intervalos_l(D, porte=None):
    """{(incentivada, grupo, faixa): (p10, p90)} do ℓ implícito papel a papel (ℓ_i = (ln(1 + spread) − crédito do modelo)/porte), nos papéis elegíveis; células com menos de
    calibra_spread.N_MIN papéis ficam só no agregado 'todas'. D: saída de calibra_spread.aplica (ou debentures_spread_<data>.csv)."""
    if D is None or not len(D): return {}
    bol = lambda c: D[c].astype(str).eq('True') if c in D else pd.Series(False, index=D.index)
    ok = D.cnpj_kmv.notna() & D.indexador.isin(list(cs.GRUPOS)) & (D.duration_anos > 0) & (D.spread_mercado_bps > 0) & D.credito_bps.notna() & ~bol('em_default')
    x = D[ok]
    if not len(x): return {}
    T = pd.DataFrame(dict(inc=bol('incentivada')[ok].values, grupo=x.indexador.map(cs.GRUPOS).values, faixa=cs.faixa(x.duration_anos.values),
                          l=(np.log1p(x.spread_mercado_bps.values / 1e4) - np.log1p(x.credito_bps.values / 1e4)) / _porte(x.cnpj_kmv, porte)))
    out = {(i, g, 'todas'): tuple(np.percentile(v.l, [10, 90])) for (i, g), v in T.groupby(['inc', 'grupo'])}
    out.update({k: tuple(np.percentile(v.l, [10, 90])) for k, v in T.groupby(['inc', 'grupo', 'faixa']) if len(v) >= cs.N_MIN})
    return out

def por_papel(P, cal, porte=None, premios=None, intervalos=None, qp=None, subs=()):
    """COLUNAS_PAPEL para cada linha de P (mesmo índice). P: papel, tipo, cnpj, cnpj_kmv, indexador, incentivada, lgd, duration, degrau, spread_bps, n_negocios, dias_com_negocio.
    cal: calibragem (l, l_incentivada); qp: (α, β), padrão os da calibragem; subs: raízes das subsidiárias. Papel sem spread de mercado (default, degraus 4 a 6, sem marcação) fica sem PD."""
    a, b = qp if qp is not None else (cal.get('alpha', 0.0), cal.get('beta', 1.0))
    PISO = piso(); intervalos = intervalos or {}; linhas = []
    mult = _porte(P.cnpj_kmv if 'cnpj_kmv' in P else [None] * len(P), porte) if len(P) else []
    for x, m in zip(P.to_dict('records'), mult):
        inc = str(x.get('incentivada')) == 'True'; grupo = cs.GRUPOS.get(x.get('indexador')); T = x.get('duration'); s = x.get('spread_bps')
        flags = [k for k, v in (('isento', inc), ('iliquido', not (x.get('n_negocios', 0) >= mc.MIN_NEGOCIOS and x.get('dias_com_negocio', 0) >= mc.MIN_DIAS_NEG * mc.N_DIAS - 1e-9)),
                                ('subsidiaria', mc.raiz(x.get('cnpj')) in subs), ('cri_cra', x.get('tipo') == 'CRI/CRA')) if v]
        r = dict.fromkeys(COLUNAS_PAPEL, np.nan); linhas.append(r)
        if str(x.get('degrau')) not in DEGRAUS_MERCADO or grupo is None or not (T and T > 0) or not (s is not None and np.isfinite(s)) or not x.get('lgd', 0) > 0:
            r['pd_flags'] = '; '.join(FLAGS[k] for k in flags); continue
        fx = str(cs.faixa(T)[0]); premio = 0.0; lado = inc
        tem = lambda tab: any(t['indexador'] == grupo for t in tab)
        if inc and not tem(cal.get('l_incentivada') or []):      # sem ℓ de incentivada: ℓ dos tributados mais o prêmio de isenção
            lado = False; pr = mc.premio_de(premios, dict(grupo=grupo, duration=T))
            if pr is not None: premio = pr[0] / 1e4
        tab = (cal.get('l_incentivada') if lado else cal.get('l')) or []
        if tem(tab): l = float(cs.l_dos_papeis(tab, [grupo], [fx])[0])
        else: l = 0.0; flags.append('spread_sem_ell')
        p10, p90 = intervalos.get((lado, grupo, fx), intervalos.get((lado, grupo, 'todas'), (l, l))) if tem(tab) else (l, l)
        y = np.log1p(max(s / 1e4 - premio, -0.99))
        pdq = lambda l_: max(float(-np.expm1(-max(y - l_ * m, 0.0) / x['lgd'])), PISO)
        c = y - l * m
        if c <= 0: flags.append('piso')
        h = max(c, 0.0) / x['lgd']; QT = float(-np.expm1(-h * T))
        PT = float(norm.cdf((norm.ppf(np.clip(QT, 1e-300, 1 - 1e-12)) - a) / b)) if QT > 0 else 0.0
        r.update(spread_credito_bps=float(np.expm1(c) * 1e4), pd_12m=pdq(l), pd_p_inf=pdq(max(p90, l)), pd_p_sup=pdq(min(max(p10, 0.0), l)),
                 pd_p_alfabeta=max(float(-np.expm1(np.log1p(-min(PT, 1 - 1e-12)) / T)), PISO), pd_flags='; '.join(FLAGS[k] for k in flags))
    return pd.DataFrame(linhas, columns=COLUNAS_PAPEL, index=P.index)

def discrepantes(x):
    """{índice: motivo} dos papéis de um emissor que saem da mediana. x: linhas com pd_12m (todas com PD) e, se houver, pct_par, default_origem e sem_vna."""
    if len(x) < 2: return {}
    pc = lambda v: f'{100 * v:.3f}%'.replace('.', ',')
    p = x.pd_12m.values.astype(float); out = {}
    for k, (i, r) in enumerate(x.iterrows()):
        demais = float(np.median(np.delete(p, k))); motivos = []
        if p[k] > FATOR_DISCREPANTE * demais and p[k] - demais >= DIFERENCA_MINIMA - 1e-12: motivos.append(f'PD {pc(p[k])} acima de {FATOR_DISCREPANTE:g} vezes a mediana dos demais, {pc(demais)}')
        par = r.get('pct_par', np.nan); evento = r.get('default_origem', ''); sem_vna = str(r.get('sem_vna', False)) == 'True'
        if pd.notna(par) and par < PCT_PAR_DISCREPANTE and not (isinstance(evento, str) and evento) and not sem_vna:
            motivos.append(f'PU a {par:.3f}% do par sem evento de default'.replace('.', ','))
        if motivos: out[i] = ' e '.join(motivos)
    return out if len(out) < len(x) else {}

def agrega(x):
    """Emissor: mediana de cada PD (e do spread) dos papéis com PD, sem os discrepantes, ponderada pelo volume da janela (sem volume em nenhum, mediana simples). x: linhas de um
    emissor com as COLUNAS_PAPEL, papel, spread_bps, volume_janela, pct_par, default_origem. excluidos: [(papel, motivo)]; pd_max_excluido: a maior PD_Q entre eles. None se nenhum papel tem PD."""
    x = x[x.pd_12m.notna()]
    if not len(x): return None
    fora = discrepantes(x); unico = len(x) == 1
    excluidos = [(x.papel[i] if 'papel' in x else str(i), m) for i, m in fora.items()]
    maxima = float(x.pd_12m[list(fora)].max()) if fora else np.nan
    x = x.drop(index=list(fora))
    w = x.volume_janela.fillna(0).values.astype(float) if 'volume_janela' in x else np.zeros(len(x))
    f = lambda c: mc._mediana_ponderada(x[c].values.astype(float), w) if w.sum() > 0 else float(np.median(x[c].values.astype(float)))
    flags = {f_ for v in x.pd_flags.fillna('') for f_ in v.split('; ') if f_}
    if unico: flags.add(FLAGS['unico'])
    if fora: flags.add(FLAGS['discrepante'])
    return dict(n=len(x), pd=f('pd_12m'), inf=f('pd_p_inf'), sup=f('pd_p_sup'), alfabeta=f('pd_p_alfabeta'), spread_bps=f('spread_bps'), flags=', '.join(v for v in FLAGS.values() if v in flags), excluidos=excluidos, pd_max_excluido=maxima)

def anexa(M, P, cal, porte=None, premios=None, intervalos=None, qp=None, subs=()):
    """Marcação com as COLUNAS_PAPEL (pd_12m passa a ser a PD contínua) e as do emissor: pd_emissor_12m, pd_emissor_inf, pd_emissor_sup, n_papeis_pd (os que entraram na mediana), pd_q_max_excluido (maior PD_Q que ficou fora dela).
    P: insumos da marcação (incentivada, lgd, cnpj_kmv), um por papel."""
    I = P.drop_duplicates('papel').set_index('papel'); M = M.copy()
    X = M.assign(incentivada=M.papel.map(I.incentivada), lgd=M.papel.map(I.lgd), cnpj_kmv=M.papel.map(I.cnpj_kmv))
    R = por_papel(X, cal, porte, premios, intervalos, qp, subs)
    for c in COLUNAS_PAPEL: M[c] = R[c]
    for c in ('pd_emissor_12m', 'pd_emissor_inf', 'pd_emissor_sup'): M[c] = np.nan
    M['n_papeis_pd'] = 0; M['pd_q_max_excluido'] = np.nan
    marca = lambda i, k: M.__setitem__('pd_flags', M.pd_flags.where(M.index != i, '; '.join(v for v in (M.pd_flags[i], FLAGS[k]) if v)))
    for r_, g in M.groupby(M.cnpj.map(mc.raiz)):
        a = agrega(g) if len(r_) == 8 else None
        if not a: continue
        M.loc[g.index, ['pd_emissor_12m', 'pd_emissor_inf', 'pd_emissor_sup', 'n_papeis_pd']] = [a['pd'], a['inf'], a['sup'], a['n']]
        M.loc[g.index, 'pd_q_max_excluido'] = a['pd_max_excluido']
        com = g[g.pd_12m.notna()]
        if len(com) == 1: marca(com.index[0], 'unico')
        for i in discrepantes(com): marca(i, 'discrepante')
    return M
