"""Critério de marcação a mercado de debêntures, CRI e CRA, calibrado pelo backtest. Degraus da hierarquia:
  (D) papel em default: PU médio dos negócios na janela; sem negócios, o PU em % do par dos outros papéis do emissor, da mesma espécie (SND), em default que negociaram
      (média ponderada pelo volume); sem eles, a recuperação padrão. Não usa spread nem reporta taxa;
  (1) negócios EXTRAGRUPO do próprio papel nos últimos n dias úteis (B3), média ponderada pelo volume, sem os que se afastam da indicativa além do filtro, com um mínimo de negócios;
  (2) taxa indicativa ANBIMA do papel;
  (2b) negócios intragrupo do papel, com o mesmo mínimo: só quando não há indicativa;
  (3) mesmo emissor: outros papéis do emissor interpolados na duration;
  (4) comparáveis (b) e modelo (c) combinados com pesos pelo inverso do erro quadrático do backtest na faixa de liquidez do emissor; (b) só entra com o filtro de qualidade;
  (5) modelo sozinho;
  (6) curva de spread por rating/setor e duration, calibrada nos papéis marcados nos degraus 1 a 3 da mesma data.
O degrau é a regra interna; o nível do CPC 46 / IFRS 13 (nivel_cpc46) sai dele: 1 = degrau 1 em mercado ativo; 2 = degrau 1 sem mercado ativo, degraus 2, 2b, 3 e comparáveis;
3 = modelo (sozinho ou combinado), curva (6) e default (D).
Só usa o motor de preço (preco.py), as curvas e a calibragem existentes. Spread equivalente: spread efetivo anual sobre a curva do indexador na duration (debentures.spread_credito)."""
import os, re
import numpy as np, pandas as pd
from aplicacoes import debentures as db, preco

AQUI = os.path.dirname(os.path.abspath(__file__))
TOLERANCIAS = os.path.join(AQUI, 'tolerancias_marcacao.csv')
N_DIAS = 5                  # janela de negócios (dias úteis)
FILTRO_BP = 100.0           # negócio a mais disto da indicativa (spread) é descartado
MIN_NEGOCIOS = 3
MIN_DIAS_NEG = 0.60         # mercado ativo (nível 1 do CPC 46): negócios em pelo menos esta fração dos dias úteis da janela...
MIN_VOLUME = 1_000_000.0    # ...e pelo menos este volume (R$) na janela, já sem os descartados pelo filtro
RECUPERACAO_PADRAO = 0.30   # fração do PU par para papel em default sem negócios na janela
MIN_CELULA = 5              # papéis numa célula da curva de spread (degrau 6); abaixo disso, agrega
DURACOES = (2.0, 4.0, 7.0)  # limites das faixas de duration da curva (anos)
CPR = 0.10                  # pré-pagamento anual dos lastros pulverizados
MIN_COMPARAVEIS, FAIXA_DURATION, FAIXA_GRAU = 5, 2.0, 1
N_MIN_FAIXA = 15            # erros numa faixa de liquidez para ela valer; abaixo disso, a faixa agregada
IDX = ('DI+', '%DI', 'IPCA+', 'PRE')
VOLUMES_SENSIBILIDADE = (500_000.0, 1_000_000.0, 5_000_000.0)      # MIN_VOLUME alternativos mostrados no laudo
DEGRAUS = {'D': '(D) recuperação', '1': '(1) negócios do papel', '2': '(2) indicativa ANBIMA', '2b': '(2b) negócios intragrupo', '3': '(3) mesmo emissor', '4': '(4) comparáveis + modelo', '5': '(5) modelo',
           '6': '(6) curva de spread por rating/setor e duration'}
CHAVE_DEGRAU = {'1': 'negocios', '2': 'indicativa', '2b': 'intragrupo', '3': 'emissor', '4': 'combinacao', '5': 'modelo', '6': 'curva'}
SEM_MARCACAO = 'sem marcação: '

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

# ------------------------------------------------------------------ degrau 1: negócios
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

# ------------------------------------------------------------------ degraus 3 a 5: emissor, comparáveis, modelo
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

# ------------------------------------------------------------------ degrau 6: curva de spread
def faixa_duration(d):
    i = int(np.searchsorted(DURACOES, d, side='left'))
    return f'até {DURACOES[0]:g}' if i == 0 else f'mais de {DURACOES[-1]:g}' if i == len(DURACOES) else f'{DURACOES[i - 1]:g} a {DURACOES[i]:g}'

COLUNAS_CURVA = ['papel', 'raiz', 'grupo', 'classe', 'grau', 'setor', 'duration', 'faixa_duration', 'spread_bps']

def spread_curva(base, alvo, sem_emissor=False):
    """(spread mediano, nº de papéis, desvio, célula) da curva para o alvo, sempre no mesmo indexador e tratamento fiscal. Célula rating × setor × duration; com menos de MIN_CELULA
    papéis, setor × duration, depois duration e por fim todos. O próprio papel fica fora (sem_emissor: todo o emissor)."""
    vazio = (np.nan, 0, np.nan, '')
    if base is None or not len(base) or not alvo.get('duration', 0) > 0: return vazio
    x = base[(base.grupo == alvo.get('grupo')) & (base.classe == alvo['classe']) & (base.papel != alvo.get('papel'))]
    if sem_emissor and alvo.get('raiz'): x = x[x.raiz != alvo['raiz']]
    if not len(x): return vazio
    f = x.faixa_duration == faixa_duration(alvo['duration']); g, s = alvo.get('grau'), alvo.get('setor')
    celulas = []
    if isinstance(s, str):
        if isinstance(g, str): celulas.append(('rating, setor e duration', (x.grau == g) & (x.setor == s) & f))
        celulas.append(('setor e duration', (x.setor == s) & f))
    celulas.append(('duration', f))
    for nome, m in celulas:
        if m.sum() >= MIN_CELULA: break
    else: nome, m = 'todos', pd.Series(True, index=x.index)
    v = x.spread_bps[m]
    return float(v.median()), len(v), float(v.std(ddof=0)), nome

# ------------------------------------------------------------------ degrau D: recuperação pelo emissor
def negocios_com_pu(janela):
    if janela is None or 'pu_medio' not in janela: return pd.DataFrame()
    return janela[(janela.pu_medio > 0) & (janela.quantidade > 0)]

def pct_par_negociado(negocios, pu_par, data, n=N_DIAS):
    """(PU médio negociado na janela ÷ PU par, volume) de um papel; (nan, 0) sem negócios ou sem PU par."""
    if negocios is None or not len(negocios) or not pu_par > 0: return np.nan, 0.0
    x = negocios_com_pu(negocios[(negocios.data >= f'{inicio_janela(data, n):%Y-%m-%d}') & (negocios.data <= f'{pd.Timestamp(data):%Y-%m-%d}')])
    if not len(x): return np.nan, 0.0
    return float(np.average(x.pu_medio, weights=x.quantidade)) / pu_par, float(x.volume.sum())

def recuperacao_emissor(P, raiz_, papel, especie):
    """(% do PU par como fração, papéis usados) dos OUTROS papéis do emissor, da mesma espécie, em default que negociaram, ponderado pelo volume.
    P: colunas raiz, papel, especie_snd, pct_default, vol_default. Espécie desconhecida não herda nada."""
    if not raiz_ or not especie or 'pct_default' not in P or 'especie_snd' not in P: return np.nan, ''
    o = P[(P.raiz == raiz_) & (P.papel != papel) & (P.especie_snd == especie) & P.pct_default.notna() & (P.vol_default > 0)]
    if not len(o): return np.nan, ''
    return float(np.average(o.pct_default, weights=o.vol_default)), ', '.join(sorted(o.papel))

# ------------------------------------------------------------------ hierarquia
def mercado_ativo(dias, volume, n=N_DIAS, min_volume=None):
    return dias >= MIN_DIAS_NEG * n - 1e-9 and volume >= (MIN_VOLUME if min_volume is None else min_volume)

def nivel_cpc46(degrau, ativo=False, peso_modelo=0.0):
    if degrau == '1': return 1 if ativo else 2
    if degrau in ('2', '2b', '3'): return 2
    if degrau == '4': return 3 if peso_modelo > 0 else 2
    return 3 if degrau in ('5', '6', 'D') else None

def hierarquia(alvo, negocios, T, data, n=N_DIAS, filtro_bp=FILTRO_BP, min_negocios=MIN_NEGOCIOS, curva_spread=None):
    """alvo: dict(spread_ind, s_emissor, n_emissor, d_emissor, s_comp, n_comp, d_comp, s_modelo, classe, grupo, faixa_papeis, faixa_valor, em_default, pu_par), spreads em bps
    (nan = não disponível). negocios: DataFrame(data, spread_bps, volume, n_negocios[, pu_medio, quantidade, classe]) do papel. T: tabela de erros. curva_spread: base do degrau 6.
    Devolve degrau, nível CPC 46, método, spread, pesos, contagens, dispersão e p90."""
    fin = lambda k: alvo.get(k) is not None and np.isfinite(alvo.get(k))
    r = dict(degrau='', nivel_cpc46=None, metodo=SEM_MARCACAO + 'sem negócios, indicativa, pares, modelo ou curva', spread_bps=np.nan, peso_comparaveis=np.nan, peso_modelo=np.nan,
             n_negocios=0, dias_com_negocio=0, volume_janela=0.0, dias_extra=0, volume_extra=0.0, nivel_cpc46_com_intragrupo=None, pct_intragrupo=np.nan, n_comparaveis=int(alvo.get('n_comp') or 0), n_emissor=int(alvo.get('n_emissor') or 0),
             celula_curva='', n_celula=0, dispersao_bps=np.nan, p90_bps=np.nan, pu_negocios=np.nan, aviso='')
    janela = None
    if negocios is not None and len(negocios):
        janela = negocios[(negocios.data >= f'{inicio_janela(data, n):%Y-%m-%d}') & (negocios.data <= f'{pd.Timestamp(data):%Y-%m-%d}')]
    def do_grupo(x, g):      # sem a coluna classe (dados sintéticos), todo negócio vale como extragrupo
        return x[x.classe == g] if 'classe' in x else x if g == 'EXTRAGRUPO' else x.iloc[:0]
    def volumes(x):
        """Negócios da janela (todas as classes) e a parte extragrupo, para o mercado ativo e o laudo."""
        vol = float(x.volume.sum()); extra = do_grupo(x, 'EXTRAGRUPO')
        r.update(dias_com_negocio=int(x.data.nunique()), volume_janela=vol, dias_extra=int(extra.data.nunique()), volume_extra=float(extra.volume.sum()))
        if 'classe' in x and vol > 0: r['pct_intragrupo'] = float(100 * x.volume[x.classe == 'INTRAGRUPO'].sum() / vol)
    if alvo.get('em_default'):      # sem spread: o que o mercado pagou, ou a recuperação esperada
        x = negocios_com_pu(janela)
        if len(x):
            volumes(x); r.update(pu_negocios=float(np.average(x.pu_medio, weights=x.quantidade)), n_negocios=int(x.n_negocios.sum()),
                                aviso='default: PU médio dos negócios na janela, sem spread nem taxa')
        elif alvo.get('pu_par', 0) > 0 and fin('pct_par_emissor'):
            r.update(pu_negocios=alvo['pct_par_emissor'] * alvo['pu_par'], aviso=f'default sem negócios próprios: {100 * alvo["pct_par_emissor"]:.1f}% do PU par, média ponderada por volume '
                                                                                 f'de {alvo.get("papeis_default") or "outros papéis do emissor"}, da mesma espécie, em default com negócios na janela')
        elif alvo.get('pu_par', 0) > 0:
            r.update(pu_negocios=RECUPERACAO_PADRAO * alvo['pu_par'], aviso=f'default sem negócios próprios nem de papel da mesma espécie no emissor: recuperação padrão de {100 * RECUPERACAO_PADRAO:.0f}% do PU par (parâmetro, não observada)')
        else:
            r['metodo'] = SEM_MARCACAO + 'default sem negócios e sem PU par'; return r
        r.update(degrau='D', nivel_cpc46=3, nivel_cpc46_com_intragrupo=3, metodo=DEGRAUS['D']); return r
    if 'indexador' in alvo and alvo['indexador'] not in IDX:
        cadastrado = alvo.get('tipo') != 'CRI/CRA' or str(alvo.get('indice') or '').strip()
        r['metodo'] = SEM_MARCACAO + ('indexador não precificado' if cadastrado else 'indexador não cadastrado'); return r
    todos_ativo = False
    def pelos_negocios(x, degrau):
        """Degraus 1 e 2b: média por volume dos negócios do grupo, filtrada, com o mínimo de negócios."""
        x = filtra_negocios(x, alvo.get('spread_ind'), filtro_bp); s, disp, k, _ = agrega_negocios(x)
        if degrau == '1' or k >= min_negocios: r['n_negocios'] = k
        if k >= min_negocios: r.update(degrau=degrau, spread_bps=s, dispersao_bps=disp)
    if janela is not None:
        todos = filtra_negocios(janela, alvo.get('spread_ind'), filtro_bp); volumes(todos)
        todos_ativo = agrega_negocios(todos)[2] >= min_negocios and mercado_ativo(r['dias_com_negocio'], r['volume_janela'], n)
        pelos_negocios(do_grupo(janela, 'EXTRAGRUPO'), '1')
    if not r['degrau']:
        if fin('spread_ind'): r.update(degrau='2', spread_bps=alvo['spread_ind'])
        elif janela is not None: pelos_negocios(do_grupo(janela, 'INTRAGRUPO'), '2b')
    if not r['degrau']:
        if fin('s_emissor'): r.update(degrau='3', spread_bps=alvo['s_emissor'], dispersao_bps=alvo.get('d_emissor', np.nan))
        elif fin('s_comp'):
            b, c = (linha_faixa(T, alvo['classe'], m, alvo['faixa_papeis'], alvo['faixa_valor']) for m in ('comparaveis_comum', 'modelo_comum'))
            wb, wc = pesos(np.nan if b is None else b.mse, np.nan if c is None else c.mse, True, fin('s_modelo'))
            r.update(degrau='4', spread_bps=wb * alvo['s_comp'] + (wc * alvo['s_modelo'] if wc else 0.0), peso_comparaveis=wb, peso_modelo=wc, dispersao_bps=alvo.get('d_comp', np.nan))
        elif fin('s_modelo'): r.update(degrau='5', spread_bps=alvo['s_modelo'], peso_comparaveis=0.0, peso_modelo=1.0)
        else:
            s, k, disp, cel = spread_curva(curva_spread, alvo)
            if k: r.update(degrau='6', spread_bps=s, dispersao_bps=disp, n_celula=k, celula_curva=cel)
    if r['degrau']:
        r['nivel_cpc46'] = nivel_cpc46(r['degrau'], r['degrau'] == '1' and mercado_ativo(r['dias_extra'], r['volume_extra'], n), np.nan_to_num(r['peso_modelo']))
        # o nível que sairia contando o intragrupo no preço e no mercado ativo (a regra anterior), só para o resumo do laudo
        r['nivel_cpc46_com_intragrupo'] = 1 if todos_ativo and r['degrau'] in ('1', '2', '2b') else r['nivel_cpc46']
        r['metodo'] = DEGRAUS[r['degrau']]
        l = linha_faixa(T, alvo['classe'], CHAVE_DEGRAU[r['degrau']], alvo['faixa_papeis'], alvo['faixa_valor'])
        if l is not None: r['p90_bps'] = float(l.p90_abs_bp)
    return r

def marca(alvo, F, curva, negocios, T, data, **par):
    """Marcação completa de um papel: hierarquia + preço nas várias formas. alvo (além dos campos de `hierarquia`): indexador, duration, pu_par, pu_anbima, taxa_indicativa.
    F: fluxo na data-base."""
    r = hierarquia(alvo, negocios, T, data, **par); idx, dur = alvo['indexador'], alvo['duration']
    pu_neg = r.pop('pu_negocios')
    r.update(pu=np.nan, taxa_pct=np.nan, taxa_pct_di=np.nan, taxa_di_mais=np.nan, pct_par=np.nan, pu_min=np.nan, pu_max=np.nan, faixa_pu=np.nan, pu_modelo=np.nan,
             dif_modelo_pu=np.nan, dif_modelo_bps=np.nan)
    par_ = alvo.get('pu_par', np.nan)
    pct = lambda pu: 100 * pu / par_ if par_ > 0 else np.nan
    if r['degrau'] == 'D': r.update(pu=pu_neg, pct_par=pct(pu_neg)); return r
    if not r['degrau']: return r
    anbima = r['degrau'] == '2' and np.isfinite(alvo.get('pu_anbima', np.nan))
    ind = r['degrau'] == '2' and np.isfinite(alvo.get('taxa_indicativa', np.nan))
    if F is None or not len(F):
        if anbima: r.update(pu=alvo['pu_anbima'], pct_par=pct(alvo['pu_anbima']), taxa_pct=alvo['taxa_indicativa'] if ind else np.nan)
        else: r.update(degrau='', nivel_cpc46=None, nivel_cpc46_com_intragrupo=None, metodo=SEM_MARCACAO + 'sem fluxo de caixa', spread_bps=np.nan, p90_bps=np.nan)
        return r
    r['pu'] = pu = alvo['pu_anbima'] if anbima else pu_de_spread(F, curva, idx, r['spread_bps'], dur)
    r['taxa_pct'] = alvo['taxa_indicativa'] if ind else taxa_de_pu(F, curva, idx, pu)
    r['taxa_pct_di'] = pct_di_de_pu(F, curva, idx, pu); r['taxa_di_mais'] = di_mais_de_pu(F, curva, idx, pu)
    r['pct_par'] = pct(pu)
    if np.isfinite(r['p90_bps']) and np.isfinite(r['spread_bps']):
        a, b = (pu_de_spread(F, curva, idx, r['spread_bps'] + s * r['p90_bps'], dur) for s in (1, -1))
        r.update(pu_min=min(a, b), pu_max=max(a, b), faixa_pu=abs(b - a) / 2)
    if np.isfinite(alvo.get('s_modelo', np.nan)):
        r['pu_modelo'] = pm = pu_de_spread(F, curva, idx, alvo['s_modelo'], dur)
        r['dif_modelo_pu'] = pu - pm
        if np.isfinite(r['spread_bps']): r['dif_modelo_bps'] = r['spread_bps'] - alvo['s_modelo']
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

def alvo_sem_cadastro(P, U, cnpj_raiz, indexador, incentivada, dur, s_modelo, pu_par, lgd, especie='quirografaria'):
    """Campos da hierarquia para um papel informado pelo usuário: emissor identificado pela raiz do CNPJ (setor, grau e faixa de liquidez dos papéis que ele já tem)."""
    from aplicacoes import calibra_spread as cal
    x = P[P.raiz == cnpj_raiz]; o = x.iloc[0].to_dict() if len(x) else {}
    alvo = dict(papel='(informado)', tipo='informado', raiz=cnpj_raiz, classe=classe(incentivada), grupo=cal.GRUPOS[indexador], indexador=indexador, duration=dur, setor=o.get('setor'), grau=o.get('grau'),
                faixa_papeis=o.get('faixa_papeis', '1'), faixa_valor=o.get('faixa_valor', 'sem ações'), em_default=bool(o.get('em_default', False)), lgd=lgd, spread_ind=np.nan, taxa_indicativa=np.nan,
                pu_anbima=np.nan, pu_par=pu_par, s_modelo=s_modelo)
    alvo['s_emissor'], alvo['n_emissor'], alvo['d_emissor'] = mesmo_emissor(U, alvo)
    alvo['s_comp'], alvo['n_comp'], alvo['d_comp'] = comparaveis(U, alvo)
    alvo['pct_par_emissor'], alvo['papeis_default'] = recuperacao_emissor(P, cnpj_raiz, alvo['papel'], especie)
    return alvo

def conjunto_comparaveis(U, alvo):
    """(outros papéis do emissor, comparáveis que passam no filtro de qualidade), para o gráfico spread × duration."""
    e = U[(U.raiz == alvo['raiz']) & (U.grupo == alvo['grupo']) & (U.classe == alvo['classe']) & (U.papel != alvo['papel'])]
    g = _grau(alvo.get('grau'))
    c = U[(U.raiz != alvo['raiz']) & (U.setor == alvo.get('setor')) & (U.grupo == alvo['grupo']) & (U.classe == alvo['classe'])]
    c = c[((c.grau.map(_grau) - g).abs() <= FAIXA_GRAU) & ((c.duration - alvo['duration']).abs() <= FAIXA_DURATION)] if np.isfinite(g) else c.iloc[:0]
    return e, c

LIMITACAO_B3 = ('completude da coleta B3: a API não informa o total de papéis por tipo; a conferência lê só a página seguinte à parada, e um papel que aparecesse '
                'depois de uma página sem DEB, CRI ou CRA não seria detectado')

ORDEM_1B = (('(i) só negócios extragrupo', 'extragrupo'), ('(iii) indicativa ANBIMA da véspera', 'indicativa'), ('(ii) só negócios intragrupo', 'intragrupo'))

def justificativa_ordem(B, cls):
    """Uma frase com a mediana e o p90 da tabela 1b (alvo: negócio extragrupo do dia, amostra comum) para o tratamento fiscal; '' sem a tabela."""
    if B is None or not len(B): return ''
    x = B[(B.alvo == 'negócio extragrupo do dia') & (B.amostra == 'comum') & (B.classe == cls)].set_index('preco')
    s = [f'{nome} {x.mediana_abs_bp[p]:.1f}/{x.p90_abs_bp[p]:.1f}' for p, nome in ORDEM_1B if p in x.index]
    return f'{cls} (n={int(x.n.max())}): ' + ', '.join(s) if s else ''

def resumo_laudos(M, intragrupo, backtest_1b=None, excecoes=None):
    """Cabeçalho do arquivo de laudos: ordem do preço (tabela 1b), intragrupo por tipo, mudança de nível, sensibilidade do nível 1, exceções do cadastro e limitações.
    intragrupo: tabela tipo, volume, pct_intragrupo. excecoes: tabela papel, volume, pct_intragrupo dos CRI/CRA sem indexador."""
    d1 = M[M.degrau == '1']
    mud = M[M.nivel_cpc46.notna() & M.nivel_cpc46_com_intragrupo.notna() & (M.nivel_cpc46 != M.nivel_cpc46_com_intragrupo)]
    L = ['RESUMO', '  Ordem do preço: (1) negócios extragrupo → (2) indicativa ANBIMA → (2b) negócios intragrupo.',
         '  Justificativa (backtest 1b: prever o negócio extragrupo do dia escondido; mediana/p90 do |erro| em bps, amostra comum):']
    L += [f'    {t}' for t in (justificativa_ordem(backtest_1b, c) for c in ('isento', 'tributado')) if t]
    L += ['  Volume negociado na janela por tipo e fração intragrupo (todos os negócios coletados):']
    L += [f'    {x.tipo}: R$ {x.volume / 1e6:,.1f} mi, {x.pct_intragrupo:.1f}% intragrupo' for x in intragrupo.itertuples()]
    L.append(f'  Papéis que mudaram de nível CPC 46 por não contar o intragrupo no mercado ativo: {len(mud)} (1 → 2: {int(((mud.nivel_cpc46_com_intragrupo == 1) & (mud.nivel_cpc46 == 2)).sum())}).')
    s = ', '.join(f'R$ {m / 1e6:g} mi: {sum(mercado_ativo(a, b, min_volume=m) for a, b in zip(d1.dias_extra, d1.volume_extra))}' for m in VOLUMES_SENSIBILIDADE)
    L.append(f'  Sensibilidade do nível 1 ao volume mínimo (extragrupo), papéis no nível 1: {s}.')
    if excecoes is not None and len(excecoes):
        L += ['', f'Exceções: {len(excecoes)} CRI/CRA sem indexador (preencher em src/aplicacoes/cadastro_manual_cri_cra.csv), por volume negociado na janela:']
        L += [f'  {x.papel}: R$ {x.volume:,.2f}' + (f' ({x.pct_intragrupo:.0f}% intragrupo)' if x.volume > 0 else ' (sem negócio)') for x in excecoes.itertuples()]
    L += ['', 'Limitações', f'  - {LIMITACAO_B3}.', '  - negócios intragrupo só formam preço quando não há extragrupo suficiente nem indicativa (2b); CRI/CRA sem VNA público têm PU apenas indicativo.']
    return '\n'.join(L)

def laudo(x, backtest_1b=None):
    """Laudo em texto de uma linha de marcacao_<data>.csv."""
    def v(k, c=3):
        y = x.get(k)
        if y is None or (pd.api.types.is_scalar(y) and pd.isna(y)): return '-'
        return f'{y:.{c}f}' if isinstance(y, (float, np.floating)) else str(y)
    L = [f'{x["papel"]} ({x["tipo"]}) · {v("emissor")} · data-base {x["data"]}',
         f'  indexador {v("indexador")} · vencimento {v("vencimento")} · duration {v("duration")} anos · {"isento (Lei 12.431 / CRI/CRA)" if x["classe"] == "isento" else "tributado"}',
         f'  degrau {v("metodo")} · nível CPC 46: {v("nivel_cpc46")} · pesos: comparáveis {v("peso_comparaveis")}, modelo {v("peso_modelo")}',
         f'  negócios na janela {v("n_negocios")} em {v("dias_com_negocio")} dia(s), volume R$ {v("volume_janela", 2)} (extragrupo: {v("dias_extra")} dia(s), R$ {v("volume_extra", 2)}) · comparáveis {v("n_comparaveis")} · papéis do emissor {v("n_emissor")}'
         + (f' · célula da curva: {x["celula_curva"]} ({x["n_celula"]} papéis)' if x.get('degrau') == '6' else ''),
         f'  taxa de marcação {v("taxa_pct")}% na forma do papel · {v("taxa_pct_di")}% do DI · DI + {v("taxa_di_mais")}% · spread equivalente {v("spread_bps", 1)} bps',
         f'  PU {v("pu")} · % do PU par {v("pct_par")} · faixa de incerteza ±{v("p90_bps", 1)} bps (PU {v("pu_min")} a {v("pu_max")}) · dispersão {v("dispersao_bps", 1)} bps',
         f'  preço de modelo {v("pu_modelo")} · diferença {v("dif_modelo_pu")} em PU ({v("dif_modelo_bps", 1)} bps de spread)']
    if isinstance(x.get('flags'), str) and x['flags']: L.append(f'  observações: {x["flags"]}')
    t = justificativa_ordem(backtest_1b, x['classe']) if x.get('degrau') in ('1', '2', '2b') else ''
    if t: L.append(f'  ordem extragrupo → indicativa → intragrupo pelo backtest 1b, mediana/p90 em bps · {t}')
    if x.get('degrau') == '1':
        s = ', '.join(f'R$ {m / 1e6:g} mi → nível {1 if mercado_ativo(x.get("dias_extra") or 0, x.get("volume_extra") or 0.0, min_volume=m) else 2}' for m in VOLUMES_SENSIBILIDADE)
        L.append(f'  sensibilidade ao volume mínimo: {s}')
    antes = x.get('nivel_cpc46_com_intragrupo')
    if antes is not None and pd.notna(antes) and pd.notna(x.get('nivel_cpc46')) and antes != x.get('nivel_cpc46'):
        L.append(f'  contando os negócios intragrupo no preço e no mercado ativo, o nível seria {antes}')
    fr = x.get('pct_intragrupo')
    L.append('  Limitações:')
    L.append('  - negócios entre empresas do mesmo grupo (classificação INTRAGRUPO da B3) não entram no degrau 1 nem no mercado ativo; o boletim não identifica as partes'
             + (f' (INTRAGRUPO: {fr:.1f}% do volume do papel na janela)' if fr is not None and pd.notna(fr) else ''))
    L.append(f'  - {LIMITACAO_B3}')
    if x.get('sem_vna') == True: L.append('  - CRI/CRA sem VNA público: o PU é indicativo (calculado sobre nominal de 1.000)')
    return '\n'.join(L)
