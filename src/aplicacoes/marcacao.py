"""Critério de marcação a mercado de debêntures, CRI e CRA (hierarquia do CPC 46 / IFRS 13), calibrado pelo backtest:
  (1) negócios do próprio papel nos últimos n dias úteis (B3), média ponderada pelo volume, sem os que se afastam da indicativa além do filtro, com um mínimo de negócios;
  (2) taxa indicativa ANBIMA do papel;
  (3) mesmo emissor: outros papéis do emissor interpolados na duration;
  (4) comparáveis (b) e modelo (c) combinados com pesos pelo inverso do erro quadrático do backtest na faixa de liquidez do emissor; (b) só entra com o filtro de qualidade;
  (5) modelo sozinho.
Só usa o motor de preço (preco.py), as curvas e a calibragem existentes. Spread equivalente: spread efetivo anual sobre a curva do indexador na duration (debentures.spread_credito)."""
import os, re
import numpy as np, pandas as pd
from aplicacoes import debentures as db, preco

AQUI = os.path.dirname(os.path.abspath(__file__))
TOLERANCIAS = os.path.join(AQUI, 'tolerancias_marcacao.csv')
N_DIAS = 5                  # janela de negócios (dias úteis)
FILTRO_BP = 100.0           # negócio a mais disto da indicativa (spread) é descartado
MIN_NEGOCIOS = 3
CPR = 0.10                  # pré-pagamento anual dos lastros pulverizados
MIN_COMPARAVEIS, FAIXA_DURATION, FAIXA_GRAU = 5, 2.0, 1
N_MIN_FAIXA = 15            # erros numa faixa de liquidez para ela valer; abaixo disso, a faixa agregada
IDX = ('DI+', '%DI', 'IPCA+', 'PRE')
NIVEIS = {1: '(1) negócios do papel', 2: '(2) indicativa ANBIMA', 3: '(3) mesmo emissor', 4: '(4) comparáveis + modelo', 5: '(5) modelo', 0: 'sem marcação'}
CHAVE_NIVEL = {1: 'negocios', 2: 'indicativa', 3: 'emissor', 4: 'combinacao', 5: 'modelo'}

def raiz(c): return ''.join(ch for ch in str(c) if ch.isdigit())[:8] if isinstance(c, str) else ''
def classe(incentivada): return 'isento' if incentivada else 'tributado'
def _grau(g):
    m = re.match(r'^G(\d+)$', str(g))
    return int(m.group(1)) if m else np.nan

# ------------------------------------------------------------------ fluxos sem cadastro
def termos(indice, indexador):
    """(p, c) da coluna 'Índice / Correção' da ANBIMA: '105% do DI' -> (1.05, 0); 'DI + 2%' -> (1, 0.02); 'IPCA + 6,2%' -> (1, 0.062)."""
    v = db.numero(str(indice).split('+')[-1]) if '+' in str(indice) else db.numero(indice)
    v = v / 100 if np.isfinite(v) else np.nan
    if indexador == '%DI': return (v if np.isfinite(v) else 1.0), 0.0
    return 1.0, (v if np.isfinite(v) else 0.0)

def cronograma(saldo, data, vencimento, indexador, curva, c=0.0, p=1.0, cpr=0.0, amortiza=True, meses=1):
    """Fluxo sintético de um papel sem agenda pública: eventos a cada `meses` meses até o vencimento, amortização constante (SAC) se `amortiza`, senão no fim; o pré-pagamento
    (CPR anual) antecipa a cada período a fração 1 − (1 − CPR)^(meses/12) do saldo que sobraria. CPR zero = o cronograma contratual."""
    data, fim = pd.Timestamp(data), pd.Timestamp(vencimento)
    D = []; d = fim
    while d > data: D.append(d); d = fim - pd.DateOffset(months=meses * len(D))
    D = D[::-1]; n = len(D)
    if not n: raise ValueError('vencido')
    smm = 1 - (1 - cpr) ** (meses / 12)
    a = np.array([1 / (n - i) if amortiza else 0.0 for i in range(n)])
    E = pd.DataFrame(dict(data=D, juros=True, amort=a + (1 - a) * smm, base='VNA', vencimento=[False] * (n - 1) + [True], incorpora=False))
    inst = dict(indexador=indexador, saldo=float(saldo), acumulado=1.0, p=p, c=c, vne=float(saldo), eventos=E)
    return preco.fluxos(inst, data, curva)

def duration(F, curva, indexador):
    v = F.total.values * preco.df_rf(curva, preco.familia(indexador), F.t.values)
    return float(np.sum(F.t.values * v) / v.sum())

# ------------------------------------------------------------------ conversões (todas pelo mesmo fluxo)
def fluxo_nominal(F, curva, indexador):
    """O IPCA+ é projetado em termos reais: para cotar em %DI, o fluxo passa a nominal pela inflação implícita das duas curvas."""
    if indexador != 'IPCA+': return F
    t = F.t.values
    return F.assign(total=F.total.values * ((1 + preco.taxa_rf(curva, 'PRE', t)) / (1 + preco.taxa_rf(curva, 'IPCA+', t))) ** t)

def pu_de_taxa(F, curva, indexador, taxa):
    """PU pela taxa na forma do papel, em % (spread no DI+, percentual no %DI, taxa real no IPCA+, nominal no prefixado)."""
    return preco.pv_mercado(F, curva, indexador, taxa / 100)

def taxa_de_pu(F, curva, indexador, pu): return 100 * preco.taxa_implicita(F, curva, indexador, pu)

def pu_de_pct_di(F, curva, indexador, pct): return preco.pv_mercado(fluxo_nominal(F, curva, indexador), curva, '%DI', pct / 100)

def pct_di_de_pu(F, curva, indexador, pu): return 100 * preco.taxa_implicita(fluxo_nominal(F, curva, indexador), curva, '%DI', pu)

def di_mais_de_pu(F, curva, indexador, pu): return 100 * preco.taxa_implicita(fluxo_nominal(F, curva, indexador), curva, 'DI+', pu)

def pu_de_spread(F, curva, indexador, spread_bps, dur):
    return pu_de_taxa(F, curva, indexador, db.taxa_de_spread(indexador, spread_bps / 1e4, dur, curva))

def spread_de_pu(F, curva, indexador, pu, dur):
    return 1e4 * db.spread_credito(indexador, taxa_de_pu(F, curva, indexador, pu), dur, curva)

# ------------------------------------------------------------------ nível 1: negócios
def inicio_janela(data, n):
    """Primeiro dos n dias úteis que terminam na data-base."""
    return pd.Timestamp(np.busday_offset(np.datetime64(pd.Timestamp(data).date()), -(n - 1), roll='backward', holidays=preco.FERIADOS))

def _mediana_ponderada(x, w):
    i = np.argsort(x); c = np.cumsum(w[i])
    return float(x[i][np.searchsorted(c, c[-1] / 2)])

def filtra_negocios(N, referencia, filtro_bp=FILTRO_BP):
    """Negócios (spread_bps, volume, n_negocios) a até filtro_bp da referência (a indicativa do papel; sem ela, a mediana ponderada dos próprios negócios)."""
    N = N[np.isfinite(N.spread_bps) & (N.volume > 0)]
    if not len(N): return N
    ref = referencia if referencia is not None and np.isfinite(referencia) else _mediana_ponderada(N.spread_bps.values, N.volume.values)
    return N[(N.spread_bps - ref).abs() <= filtro_bp]

def agrega_negocios(N):
    """(spread médio ponderado pelo volume, desvio-padrão ponderado, nº de negócios, volume)."""
    if not len(N): return np.nan, np.nan, 0, 0.0
    w = N.volume.values / N.volume.sum(); m = float(np.sum(w * N.spread_bps.values))
    return m, float(np.sqrt(np.sum(w * (N.spread_bps.values - m) ** 2))), int(N.n_negocios.sum()), float(N.volume.sum())

# ------------------------------------------------------------------ níveis 3 a 5: emissor, comparáveis, modelo
def mesmo_emissor(U, alvo):
    """(spread, nº de papéis, desvio) dos outros papéis do emissor no mesmo indexador e tratamento fiscal, interpolado na duration (constante fora do intervalo)."""
    o = U[(U.raiz == alvo['raiz']) & (U.grupo == alvo['grupo']) & (U.classe == alvo['classe']) & (U.papel != alvo['papel'])]
    if not len(o) or not alvo['raiz']: return np.nan, 0, np.nan
    m = o.groupby('duration').spread_ind.mean()
    return float(np.interp(alvo['duration'], m.index.values, m.values)), len(o), float(o.spread_ind.std(ddof=0))

def comparaveis(U, alvo, filtro=True):
    """(spread mediano, nº, desvio) dos papéis de outros emissores do mesmo setor, indexador e tratamento fiscal. Filtro de qualidade: grau a até 1, duration a até 2 anos e
    pelo menos 5 comparáveis. filtro=False: a definição do backtest anterior (mesmo setor, indexador e grau, a partir de 1 papel)."""
    g = _grau(alvo.get('grau'))
    if not isinstance(alvo.get('setor'), str) or not isinstance(alvo.get('grau'), str) or (filtro and np.isnan(g)): return np.nan, 0, np.nan
    o = U[(U.raiz != alvo['raiz']) & (U.setor == alvo['setor']) & (U.grupo == alvo['grupo']) & (U.classe == alvo['classe'])]
    if filtro: o = o[((o.grau.map(_grau) - g).abs() <= FAIXA_GRAU) & ((o.duration - alvo['duration']).abs() <= FAIXA_DURATION)]
    else: o = o[o.grau == alvo['grau']]
    if len(o) < (MIN_COMPARAVEIS if filtro else 1): return np.nan, len(o), np.nan
    return float(o.spread_ind.median()), len(o), float(o.spread_ind.std(ddof=0))

def pesos(mse_b, mse_c, tem_b=True, tem_c=True):
    """Pesos de (b) e (c) pelo inverso do erro quadrático; somam 1. Método sem previsão fica com 0; sem erro medido, pesos iguais."""
    w = np.array([tem_b, tem_c], float); m = np.array([mse_b, mse_c], float)
    if not w.sum(): return 0.0, 0.0
    if np.all(np.isfinite(m[w > 0]) & (m[w > 0] > 0)): w = np.where(w > 0, 1 / np.where(w > 0, m, 1.0), 0.0)
    w = w / w.sum()
    return float(w[0]), float(w[1])

# ------------------------------------------------------------------ tabela de erros (faixas de incerteza e pesos)
def linha_faixa(T, cls, metodo, fp, fv, n_min=N_MIN_FAIXA):
    """Linha da tabela de erros para a faixa de liquidez: a célula (nº de papéis × valor de mercado); com poucos erros, o valor de mercado, o nº de papéis ou o total."""
    x = T[(T.metodo == metodo)]
    if not (x.classe == cls).any(): cls = 'tributado'
    x = x[x.classe == cls]
    for a, b in ((fp, fv), ('todas', fv), (fp, 'todas'), ('todas', 'todas')):
        y = x[(x.faixa_papeis == a) & (x.faixa_valor == b)]
        if len(y) and (y.n.iloc[0] >= n_min or (a, b) == ('todas', 'todas')): return y.iloc[0]
    return None

def tabela_erros(E):
    """E: (classe, metodo, faixa_papeis, faixa_valor, erro_bp) -> n, mediana, p90 e erro quadrático médio por célula e nos agregados."""
    def f(g): a = g.erro_bp.abs(); return dict(n=len(g), mediana_abs_bp=float(a.median()), p90_abs_bp=float(a.quantile(.9)), mse=float(np.mean(a ** 2)))
    E = E.dropna(subset=['erro_bp']); linhas = []
    for chaves in (('faixa_papeis', 'faixa_valor'), ('faixa_valor',), ('faixa_papeis',), ()):
        for k, g in E.groupby(['classe', 'metodo', *chaves], dropna=False):
            r = dict(classe=k[0], metodo=k[1], faixa_papeis='todas', faixa_valor='todas'); r.update(zip(chaves, k[2:])); linhas.append(dict(r, **f(g)))
    return pd.DataFrame(linhas, columns=['classe', 'metodo', 'faixa_papeis', 'faixa_valor', 'n', 'mediana_abs_bp', 'p90_abs_bp', 'mse'])

def carrega_tolerancias(path=TOLERANCIAS):
    if not os.path.exists(path): return pd.DataFrame(columns=['classe', 'metodo', 'faixa_papeis', 'faixa_valor', 'n', 'mediana_abs_bp', 'p90_abs_bp', 'mse'])
    return pd.read_csv(path)

# ------------------------------------------------------------------ hierarquia
def hierarquia(alvo, negocios, T, data, n=N_DIAS, filtro_bp=FILTRO_BP, min_negocios=MIN_NEGOCIOS):
    """alvo: dict(spread_ind, s_emissor, n_emissor, d_emissor, s_comp, n_comp, d_comp, s_modelo, classe, faixa_papeis, faixa_valor), spreads em bps (nan = não disponível).
    negocios: DataFrame(data, spread_bps, volume, n_negocios) do papel. T: tabela de erros. Devolve nível, método, spread, pesos, contagens, dispersão e p90."""
    fin = lambda k: alvo.get(k) is not None and np.isfinite(alvo.get(k))
    r = dict(nivel=0, metodo=NIVEIS[0], spread_bps=np.nan, peso_comparaveis=np.nan, peso_modelo=np.nan, n_negocios=0, n_comparaveis=int(alvo.get('n_comp') or 0),
             n_emissor=int(alvo.get('n_emissor') or 0), dispersao_bps=np.nan, p90_bps=np.nan)
    if negocios is not None and len(negocios):
        x = negocios[(negocios.data >= f'{inicio_janela(data, n):%Y-%m-%d}') & (negocios.data <= f'{pd.Timestamp(data):%Y-%m-%d}')]
        x = filtra_negocios(x, alvo.get('spread_ind'), filtro_bp); s, disp, k, _ = agrega_negocios(x); r['n_negocios'] = k
        if k >= min_negocios: r.update(nivel=1, spread_bps=s, dispersao_bps=disp)
    if r['nivel'] == 0:
        if fin('spread_ind'): r.update(nivel=2, spread_bps=alvo['spread_ind'])
        elif fin('s_emissor'): r.update(nivel=3, spread_bps=alvo['s_emissor'], dispersao_bps=alvo.get('d_emissor', np.nan))
        elif fin('s_comp'):
            b, c = (linha_faixa(T, alvo['classe'], m, alvo['faixa_papeis'], alvo['faixa_valor']) for m in ('comparaveis_comum', 'modelo_comum'))
            wb, wc = pesos(np.nan if b is None else b.mse, np.nan if c is None else c.mse, True, fin('s_modelo'))
            r.update(nivel=4, spread_bps=wb * alvo['s_comp'] + (wc * alvo['s_modelo'] if wc else 0.0), peso_comparaveis=wb, peso_modelo=wc, dispersao_bps=alvo.get('d_comp', np.nan))
        elif fin('s_modelo'): r.update(nivel=5, spread_bps=alvo['s_modelo'], peso_comparaveis=0.0, peso_modelo=1.0)
    if r['nivel']:
        r['metodo'] = NIVEIS[r['nivel']]
        l = linha_faixa(T, alvo['classe'], CHAVE_NIVEL[r['nivel']], alvo['faixa_papeis'], alvo['faixa_valor'])
        if l is not None: r['p90_bps'] = float(l.p90_abs_bp)
    return r

def marca(alvo, F, curva, negocios, T, data, **par):
    """Marcação completa de um papel: hierarquia + preço nas várias formas. alvo (além dos campos de `hierarquia`): indexador, duration, pu_par, pu_anbima, taxa_indicativa,
    em_default, lgd. F: fluxo na data-base."""
    r = hierarquia(alvo, negocios, T, data, **par); idx, dur = alvo['indexador'], alvo['duration']
    r.update(pu=np.nan, taxa_pct=np.nan, taxa_pct_di=np.nan, taxa_di_mais=np.nan, pct_par=np.nan, pu_min=np.nan, pu_max=np.nan, faixa_pu=np.nan, pu_modelo=np.nan,
             dif_modelo_pu=np.nan, dif_modelo_bps=np.nan)
    if F is None or not len(F): return r
    pm = np.nan
    if np.isfinite(alvo.get('s_modelo', np.nan)): pm = pu_de_spread(F, curva, idx, alvo['s_modelo'], dur)
    if alvo.get('em_default') and r['nivel'] not in (1, 2):      # sem preço de mercado, o valor é a recuperação
        pu = (1 - alvo['lgd']) * alvo['pu_par']; r.update(nivel=5, metodo=NIVEIS[5] + ': default (recuperação)', p90_bps=np.nan, pu=pu, spread_bps=spread_de_pu(F, curva, idx, pu, dur))
        pm = pu
    elif not r['nivel']: return r
    elif r['nivel'] == 2 and np.isfinite(alvo.get('pu_anbima', np.nan)): r['pu'] = alvo['pu_anbima']
    else: r['pu'] = pu_de_spread(F, curva, idx, r['spread_bps'], dur)
    pu = r['pu']
    r['taxa_pct'] = alvo['taxa_indicativa'] if r['nivel'] == 2 and np.isfinite(alvo.get('taxa_indicativa', np.nan)) else taxa_de_pu(F, curva, idx, pu)
    r['taxa_pct_di'] = pct_di_de_pu(F, curva, idx, pu); r['taxa_di_mais'] = di_mais_de_pu(F, curva, idx, pu)
    if alvo.get('pu_par', 0) > 0: r['pct_par'] = 100 * pu / alvo['pu_par']
    if np.isfinite(r['p90_bps']) and np.isfinite(r['spread_bps']):
        a, b = (pu_de_spread(F, curva, idx, r['spread_bps'] + s * r['p90_bps'], dur) for s in (1, -1))
        r.update(pu_min=min(a, b), pu_max=max(a, b), faixa_pu=abs(b - a) / 2)
    r['pu_modelo'] = pm
    if np.isfinite(pm):
        r['dif_modelo_pu'] = pu - pm
        if np.isfinite(alvo.get('s_modelo', np.nan)) and np.isfinite(r['spread_bps']): r['dif_modelo_bps'] = r['spread_bps'] - alvo['s_modelo']
    return r

def spread_modelo_emissor(S, cnpj, indexador, T, incentivada, C, lgd, lnE=None):
    """Spread de modelo (bps) para um papel sem cadastro: CPD implícita do emissor (curvas_credito_<data>.parquet) no prazo T e ℓ da calibragem, com o porte se houver."""
    from aplicacoes import calibra_spread as cal
    c = S[S.cnpj == cnpj].sort_values('T')
    if not len(c) or indexador not in IDX or not T > 0: return np.nan
    H = np.interp(T, np.r_[0.0, c['T'].values], np.r_[0.0, -np.log1p(-np.clip(c.cpd_q.values, 0, 1 - 1e-12))])
    l = cal.l_dos_papeis(C['l_incentivada'] if incentivada else C['l'], [cal.GRUPOS[indexador]], cal.faixa(T))[0]
    porte = C.get('porte')
    if porte and lnE is not None and np.isfinite(lnE): l *= np.exp(porte['gamma'] * (lnE - porte['media_lnE']))
    return float(1e4 * np.expm1(l + lgd * H / T))

def alvo_sem_cadastro(P, U, cnpj_raiz, indexador, incentivada, dur, s_modelo, pu_par, lgd):
    """Campos da hierarquia para um papel informado pelo usuário: emissor identificado pela raiz do CNPJ (setor, grau e faixa de liquidez dos papéis que ele já tem)."""
    from aplicacoes import calibra_spread as cal
    x = P[P.raiz == cnpj_raiz]; o = x.iloc[0].to_dict() if len(x) else {}
    alvo = dict(papel='(informado)', raiz=cnpj_raiz, classe=classe(incentivada), grupo=cal.GRUPOS[indexador], indexador=indexador, duration=dur, setor=o.get('setor'), grau=o.get('grau'),
                faixa_papeis=o.get('faixa_papeis', '1'), faixa_valor=o.get('faixa_valor', 'sem ações'), em_default=bool(o.get('em_default', False)), lgd=lgd, spread_ind=np.nan, taxa_indicativa=np.nan,
                pu_anbima=np.nan, pu_par=pu_par, s_modelo=s_modelo)
    alvo['s_emissor'], alvo['n_emissor'], alvo['d_emissor'] = mesmo_emissor(U, alvo)
    alvo['s_comp'], alvo['n_comp'], alvo['d_comp'] = comparaveis(U, alvo)
    return alvo

def conjunto_comparaveis(U, alvo):
    """(outros papéis do emissor, comparáveis que passam no filtro de qualidade), para o gráfico spread × duration."""
    e = U[(U.raiz == alvo['raiz']) & (U.grupo == alvo['grupo']) & (U.classe == alvo['classe']) & (U.papel != alvo['papel'])]
    g = _grau(alvo.get('grau'))
    c = U[(U.raiz != alvo['raiz']) & (U.setor == alvo.get('setor')) & (U.grupo == alvo['grupo']) & (U.classe == alvo['classe'])]
    c = c[((c.grau.map(_grau) - g).abs() <= FAIXA_GRAU) & ((c.duration - alvo['duration']).abs() <= FAIXA_DURATION)] if np.isfinite(g) else c.iloc[:0]
    return e, c

def laudo(x):
    """Laudo em texto de uma linha de marcacao_<data>.csv."""
    v = lambda k, c=3: '-' if x.get(k) is None or (isinstance(x.get(k), float) and not np.isfinite(x.get(k))) else (f'{x[k]:.{c}f}' if isinstance(x[k], (float, np.floating)) else str(x[k]))
    L = [f'{x["papel"]} ({x["tipo"]}) · {v("emissor")} · data-base {x["data"]}',
         f'  indexador {v("indexador")} · vencimento {v("vencimento")} · duration {v("duration")} anos · {"isento (Lei 12.431 / CRI/CRA)" if x["classe"] == "isento" else "tributado"}',
         f'  nível {v("metodo")} · pesos: comparáveis {v("peso_comparaveis")}, modelo {v("peso_modelo")} · negócios na janela {v("n_negocios")} · comparáveis {v("n_comparaveis")} · papéis do emissor {v("n_emissor")}',
         f'  taxa de marcação {v("taxa_pct")}% na forma do papel · {v("taxa_pct_di")}% do DI · DI + {v("taxa_di_mais")}% · spread equivalente {v("spread_bps", 1)} bps',
         f'  PU {v("pu")} · % do PU par {v("pct_par")} · faixa de incerteza ±{v("p90_bps", 1)} bps (PU {v("pu_min")} a {v("pu_max")}) · dispersão {v("dispersao_bps", 1)} bps',
         f'  preço de modelo {v("pu_modelo")} · diferença {v("dif_modelo_pu")} em PU ({v("dif_modelo_bps", 1)} bps de spread)']
    if isinstance(x.get('flags'), str) and x['flags']: L.append(f'  observações: {x["flags"]}')
    return '\n'.join(L)
