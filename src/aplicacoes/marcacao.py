"""Critério de marcação a mercado de debêntures, CRI e CRA, calibrado pelo backtest. Degraus da hierarquia:
  (D) papel em default FORMAL (RJ/RE ajuizada ou vencimento antecipado declarado no IPE da CVM, ou juros/amortização "NÃO LIQUIDADO" no SND; preço e spread nunca classificam): PU médio dos negócios na janela; sem negócios, o PU em % do par dos outros papéis do emissor, da mesma espécie (SND), em default que negociaram
      (média ponderada pelo volume); sem eles, a recuperação padrão. Não usa spread nem reporta taxa;
  (1) negócios EXTRAGRUPO do próprio papel nos últimos n dias úteis (B3), média ponderada pelo volume, com um mínimo de negócios. Antes de qualquer critério, o filtro de consistência descarta da janela o negócio a mais de max(k × spread de referência, d) da
      ANBIMA indicativa (taxa ou, sem ela, PU), ou, sem ANBIMA, da mediana dos demais negócios da janela, ou do último spread aceito (flag negocio_inconsistente; k e d em consistencia_negocios.json);
  (2) taxa indicativa ANBIMA do papel;
  (2b) negócios intragrupo do papel, com o mesmo mínimo: só quando não há indicativa; sem indicativa, os que ficam fora do limite de consistência da curva do emissor (degrau 3) ou, sem ela, da curva do
       degrau 6 são descartados;
  (3) mesmo emissor: outros papéis do emissor interpolados na duration;
  (4) comparáveis (b) e modelo (c) combinados com pesos pelo inverso do erro quadrático do backtest na faixa de liquidez do emissor; (b) só entra com o filtro de qualidade;
  (5) modelo sozinho;
  (6) curva de spread por rating/setor e duration, calibrada nos papéis marcados nos degraus 1 a 3 da mesma data; (6g) a mesma curva quando só a duration serve de célula (sem rating nem setor).
Isentos nos degraus 5 e 6 partem do spread de referência tributado (ℓ dos tributados; curva dos tributados) mais o prêmio de isenção (mediana de isento − tributado por setor e faixa de duration nos degraus 1 a 3).
O degrau é a regra interna; o nível do CPC 46 / IFRS 13 (nivel_cpc46) sai dele: 1 = degrau 1 em mercado ativo; 2 = degrau 1 sem mercado ativo, degraus 2, 2b, 3 e comparáveis;
3 = modelo (sozinho ou combinado), curva (6, 6g) e default (D).
Só usa o motor de preço (preco.py), as curvas e a calibragem existentes. Spread equivalente: spread efetivo anual sobre a curva do indexador na duration (debentures.spread_credito)."""
import json, os, re
import numpy as np, pandas as pd
import cnpj
from aplicacoes import debentures as db, preco

AQUI = os.path.dirname(os.path.abspath(__file__))
TOLERANCIAS = os.path.join(AQUI, 'tolerancias_marcacao.csv')
N_DIAS = 5                  # janela de negócios (dias úteis)
CONSISTENCIA = os.path.join(AQUI, 'consistencia_negocios.json')
with open(CONSISTENCIA, encoding='utf-8') as _h: _C = json.load(_h)
FILTRO_K, FILTRO_BP = float(_C['k']), float(_C['d_bps'])      # negócio a mais de max(k × |spread de referência|, d bps) da referência do papel é descartado
FLAG_INCONSISTENTE = 'negocio_inconsistente'
MIN_NEGOCIOS = 3
MIN_DIAS_NEG = 0.60         # mercado ativo (nível 1 do CPC 46): negócios em pelo menos esta fração dos dias úteis da janela...
MIN_VOLUME = 1_000_000.0    # ...e pelo menos este volume (R$) na janela, já sem os descartados pelo filtro
RECUPERACAO_PADRAO = 0.30   # fração do PU par para papel em default sem negócios na janela
MIN_CELULA = 5              # papéis numa célula da curva de spread (degrau 6); abaixo disso, agrega
TRATAMENTOS_DEFAULT = ('valor_justo', 'manual_mvj')      # critério D: valor justo (CPC 46) ou deságio de 100% até recuperação efetiva (Manual de MVJ)
ORDENS_FONTES = ('negocios_primeiro', 'indicativa_primeiro')      # qual das fontes primárias vale primeiro: negócios do papel (1) ou indicativa ANBIMA (2)
TEXTO_ORDEM = {'negocios_primeiro': '(1) negócios extragrupo → (2) indicativa ANBIMA → (2b) negócios intragrupo', 'indicativa_primeiro': '(2) indicativa ANBIMA → (1) negócios extragrupo → (2b) negócios intragrupo'}
EDF_IMINENCIA = 0.20        # EDF (PD de 12 meses) a partir da qual o papel fora de default é sinalizado
RECUPERACOES = os.path.join(AQUI, 'recuperacoes_default.csv')
RESGATES = os.path.join(AQUI, 'resgates_manual.csv')      # papel, pu_resgate, responsavel, data, justificativa: preço de recompra da escritura quando o SND não traz o prêmio
CAMPOS_RECUPERACAO = ['papel', 'data', 'pu_recuperado', 'responsavel', 'justificativa']
DURACOES = (2.0, 4.0, 7.0)  # limites das faixas de duration da curva (anos)
CPR = 0.10                  # pré-pagamento anual dos lastros pulverizados
MIN_COMPARAVEIS, FAIXA_DURATION, FAIXA_GRAU = 5, 2.0, 1
N_MIN_FAIXA = 15            # erros numa faixa de liquidez para ela valer; abaixo disso, a faixa agregada
IDX = ('DI+', '%DI', 'IPCA+', 'PRE')
VOLUMES_SENSIBILIDADE = (500_000.0, 1_000_000.0, 5_000_000.0)      # MIN_VOLUME alternativos mostrados no laudo
DEGRAUS = {'D': '(D) recuperação', '1': '(1) negócios do papel', '2': '(2) indicativa ANBIMA', '2b': '(2b) negócios intragrupo', '3': '(3) mesmo emissor', '4': '(4) comparáveis + modelo', '5': '(5) modelo',
           '6': '(6) curva de spread por rating/setor e duration', '6g': '(6g) curva genérica (só duration)'}
CHAVE_DEGRAU = {'1': 'negocios', '2': 'indicativa', '2b': 'intragrupo', '3': 'emissor', '4': 'combinacao', '5': 'modelo', '6': 'curva', '6g': 'curva'}
SEM_MARCACAO = 'sem marcação: '
AVISO_6G = 'curva genérica (só duration, sem rating nem setor do emissor): provável subestimação do spread de emissões pequenas, que pagam mais que a mediana do mercado; revisar'
PU_MIN_CONFIRMA = 0.80      # D só pelo SND exige negócios próprios na janela com PU médio abaixo desta fração do par
FALTA_CADASTRO = SEM_MARCACAO + 'falta cadastro'
JANELA_DEFAULT = 365        # dias: episódio do IPE e não pagamentos do SND considerados
TOL_EMISSAO = {'%DI': 0.5, 'DI+': 0.25, 'IPCA+': 0.25, 'PRE': 0.25}      # p.p. (%DI) e 25 bps: divergência entre a emissão implícita e a do cadastro
DUR_MIN_EMISSAO = 0.25      # anos: abaixo disso o %PU par amplifica o arredondamento e a emissão implícita não é calculada

def raiz(c): return cnpj.raiz(c) if isinstance(c, str) else ''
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

def intragrupo_por_tipo(N, data, n=N_DIAS):
    """Definição única da fração intragrupo (laudo e relatório): volume intragrupo ÷ volume total dos negócios coletados (negocios_b3, todos os papéis, antes de qualquer filtro) nos n dias úteis
    da janela do degrau 1 até a data, por tipo (DEB, CRI, CRA). Colunas tipo, volume, pct_intragrupo."""
    if N is None or 'tipo' not in N: return pd.DataFrame(columns=['tipo', 'volume', 'pct_intragrupo'])
    x = N[(N.data >= f'{inicio_janela(data, n):%Y-%m-%d}') & (N.data <= f'{pd.Timestamp(data):%Y-%m-%d}')]
    v = x.groupby('tipo').volume.sum(); i = x[x.classe == 'INTRAGRUPO'].groupby('tipo').volume.sum().reindex(v.index).fillna(0)
    return pd.DataFrame(dict(tipo=v.index, volume=v.values, pct_intragrupo=100 * i.values / v.values))

def _mediana_ponderada(x, w):
    i = np.argsort(x); c = np.cumsum(w[i])
    return float(x[i][np.searchsorted(c, c[-1] / 2)])

def limite_consistencia(ref, filtro_bp=FILTRO_BP, k=FILTRO_K):
    """Distância máxima (bps) do spread de um negócio à referência: max(k × |referência|, d)."""
    return np.maximum(k * np.abs(ref), filtro_bp)

def filtra_negocios(N, referencia, filtro_bp=FILTRO_BP, k=FILTRO_K):
    """Negócios (spread_bps, volume, n_negocios) a até max(k × |referência|, filtro_bp) da referência (a do papel; sem ela, a mediana ponderada dos próprios negócios)."""
    N = N[np.isfinite(N.spread_bps) & (N.volume > 0)]
    if not len(N): return N
    ref = referencia if referencia is not None and np.isfinite(referencia) else _mediana_ponderada(N.spread_bps.values, N.volume.values)
    return N[(N.spread_bps - ref).abs() <= limite_consistencia(ref, filtro_bp, k)]

def consistencia_negocios(janela, anteriores, referencia, filtro_bp=FILTRO_BP, k=FILTRO_K):
    """(negócios consistentes, descartados) da janela. Referência de cada negócio, na ordem: a ANBIMA indicativa do papel (`referencia`, em bps); sem ela, a mediana ponderada por
    volume dos DEMAIS negócios da janela; negócio sozinho na janela, o último spread aceito (mediana dos negócios do último dia anterior à janela com negócio). Sem nenhuma, é aceito.
    `descartados` traz ref_bps, limite_bps e origem_ref."""
    x = janela[np.isfinite(janela.spread_bps) & (janela.volume > 0)]
    n = len(x); ref = np.full(n, np.nan); origem = ''
    if referencia is not None and np.isfinite(referencia): ref[:] = referencia; origem = 'ANBIMA indicativa'
    elif n > 1:
        s, v = x.spread_bps.values, x.volume.values; origem = 'mediana dos demais negócios da janela'
        ref = np.array([_mediana_ponderada(np.delete(s, i), np.delete(v, i)) for i in range(n)])
    elif n == 1 and anteriores is not None:
        a = anteriores[np.isfinite(anteriores.spread_bps) & (anteriores.volume > 0)]
        if len(a):
            a = a[a.data == a.data.max()]; ref[:] = _mediana_ponderada(a.spread_bps.values, a.volume.values)
            origem = f'último spread aceito ({a.data.iloc[0]})'
    lim = limite_consistencia(ref, filtro_bp, k)
    fora = np.abs(x.spread_bps.values - ref) > lim      # referência nan: comparação falsa, o negócio fica
    return x[~fora], x[fora].assign(ref_bps=ref[fora], limite_bps=lim[fora], origem_ref=origem)

def motivo_inconsistencia(D):
    """Uma linha por negócio descartado: dia, classificação, PU, spread, referência e limite."""
    pu = lambda r: f' PU {r.pu_medio:.3f}' if hasattr(r, 'pu_medio') else ''
    cl = lambda r: f' {r.classe}' if getattr(r, 'classe', '') else ''
    return '; '.join(f'{r.data}{cl(r)}{pu(r)}: spread {r.spread_bps:.3f} bps a mais de {r.limite_bps:.3f} bps da referência {r.ref_bps:.3f} bps ({r.origem_ref})' for r in D.itertuples())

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
    if filtro: o = o[((pd.to_numeric(o.grau.map(_grau), errors='coerce') - g).abs() <= FAIXA_GRAU) & ((o.duration - alvo['duration']).abs() <= FAIXA_DURATION)]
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

# ------------------------------------------------------------------ prêmio de isenção
MIN_TRIBUTADOS = 30      # papéis na célula da curva de tributados para ela servir de base aos isentos (degrau 6); abaixo disso vale a curva dos isentos, que já traz a isenção
MIN_PREMIO = 30          # isentos E tributados em cada célula (indexador × faixa de duration) para o prêmio de isenção valer
COLUNAS_PREMIO = ['grupo', 'setor', 'faixa_duration', 'nivel', 'n_isento', 'n_tributado', 'premio_bruto_bps', 'premio_bps', 'bruto_positivo', 'valido']

def premios_isencao(base, min_celula=MIN_PREMIO):
    """Mediana de (spread isento − spread tributado), sobre todos os pares isento × tributado, por grupo de indexador (DI, IPCA, PRE: curvas livres de risco diferentes) e faixa de duration, nos papéis
    marcados nos degraus 1 a 3 (`base`: colunas classe, grupo, faixa_duration, spread_bps). A célula só vale com pelo menos min_celula isentos E min_celula tributados (`valido`); fora disso
    o prêmio é 0 e o isento não é ajustado. O prêmio é isento − tributado e não pode ser positivo (isenção não encarece): mediana bruta positiva usa 0 e fica sinalizada em `bruto_positivo`."""
    if base is None or not len(base): return pd.DataFrame(columns=COLUNAS_PREMIO)
    B = base[np.isfinite(base.spread_bps)]; linhas = []
    for (g, f), x in B.groupby(['grupo', 'faixa_duration']):
        i, t = x.spread_bps[x.classe == 'isento'].values, x.spread_bps[x.classe == 'tributado'].values
        ok = len(i) >= min_celula and len(t) >= min_celula
        b = float(np.median(np.subtract.outer(i, t))) if len(i) and len(t) else np.nan
        linhas.append(dict(grupo=g, setor='todos', faixa_duration=f, nivel='grupo e faixa de duration', n_isento=len(i), n_tributado=len(t), premio_bruto_bps=b,
                           premio_bps=min(b, 0.0) if ok else 0.0, bruto_positivo=bool(ok and b > 0), valido=ok))
    return pd.DataFrame(linhas, columns=COLUNAS_PREMIO)

def premio_de(P, alvo):
    """(prêmio em bps, nível) da célula (grupo, faixa de duration) do alvo; None sem tabela ou se a célula não vale (o isento fica sem ajuste)."""
    if P is None or not len(P) or not alvo.get('duration', 0) > 0 or not {'grupo', 'valido'} <= set(P.columns): return None      # sem a tabela, ou de formato antigo: sem ajuste
    x = P[(P.grupo == alvo.get('grupo')) & (P.faixa_duration == faixa_duration(alvo['duration'])) & P.valido.astype(bool)]
    return (float(x.premio_bps.iloc[0]), x.nivel.iloc[0]) if len(x) else None

# ------------------------------------------------------------------ default formal (IPE e SND)
CATEGORIAS_FORMAIS = ('pedido_rj', 'deferimento_rj', 'falencia', 'chapter_11')      # processo judicial aberto (RJ, falência, Chapter 11)
RE_AJUIZADA = r'pedido|peticao|protocol|ajuiz|deferi|homologa|requer'                # recuperação extrajudicial de fato requerida (não só estudada ou negociada)
VENC_DECLARADO = r'declar|decret|ocorr|notific'                                       # vencimento antecipado declarado (não só previsto ou dispensado)
EVENTOS_SND = ('JUROS', 'AMORTIZAÇÃO', 'VENCIMENTO')
DU_MIN_SND = 5      # dias úteis de atraso para o não pagamento do SND, sozinho (sem IPE), classificar D

def _norm(t):
    import unicodedata
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKD', str(t)).encode('ascii', 'ignore').decode().lower()).strip()

def evento_formal(categorias, assunto):
    """Categoria formal do documento do IPE ('' se não for): RJ, falência e Chapter 11; recuperação extrajudicial só se requerida; vencimento antecipado só se declarado."""
    cats = set(str(categorias).split('|')); a = _norm(assunto)
    for c in CATEGORIAS_FORMAIS:
        if c in cats: return c
    if 'rec_extrajudicial' in cats and re.search(RE_AJUIZADA, a): return 'rec_extrajudicial'
    if 'vencimento_antecipado' in cats and re.search(VENC_DECLARADO, a): return 'vencimento_antecipado'
    return ''

def default_ipe(EV, data, janela=JANELA_DEFAULT):
    """{raiz do CNPJ (8 dígitos): (data do evento formal, categoria)} dos emissores com episódio em curso no IPE (documento de episódio nos `janela` dias até a data) cujo episódio atual
    (a partir do último 'default') tem evento formal e não foi encerrado depois dele (encerramento_rj). A data é a do primeiro evento formal do episódio. EV: eventos_credito.csv."""
    if EV is None or not len(EV): return {}
    E = EV[EV.situacao.isin(['default', 'continuacao']) & (EV.terceiro.astype(str) != 'True')].copy()
    E['d'] = pd.to_datetime(E.data_entrega); E = E[E.d <= pd.Timestamp(data)]; out = {}
    E['raiz'] = E.cnpj.map(cnpj.raiz)
    for raiz_, g in E.sort_values('d', kind='stable').groupby('raiz'):
        if g.d.max() <= pd.Timestamp(data) - pd.Timedelta(days=janela): continue
        ini = np.flatnonzero((g.situacao == 'default').values)
        g = g.iloc[ini[-1]:] if len(ini) else g
        formais = [(r.d, c) for r in g.itertuples() if (c := evento_formal(r.categorias, r.assunto))]
        if not formais: continue
        ult = max(d for d, _ in formais)
        if ((g.d > ult) & g.categorias.astype(str).str.contains('encerramento_rj')).any(): continue
        out[raiz_] = (f'{formais[0][0]:%Y-%m-%d}', formais[0][1])
    return out

def episodio_sem_formal(EV, data, formais, janela=JANELA_DEFAULT):
    """Raízes com episódio do IPE em curso mas sem evento formal (não entram em D)."""
    if EV is None or not len(EV): return set()
    E = EV[EV.situacao.isin(['default', 'continuacao']) & (EV.terceiro.astype(str) != 'True')]
    d = pd.to_datetime(E.data_entrega); E = E[(d <= pd.Timestamp(data)) & (d > pd.Timestamp(data) - pd.Timedelta(days=janela))]
    return set(E.cnpj.map(cnpj.raiz)) - set(formais)

def default_snd(pagos, data, janela=JANELA_DEFAULT, du_min=DU_MIN_SND):
    """(D, alerta), cada um {papel: (data do não pagamento em aberto mais antigo, evento)}, a partir dos juros, amortizações e vencimentos 'NÃO LIQUIDADO' no SND nos `janela` dias.
    Em aberto = sem liquidação posterior do MESMO evento (mesmo tipo) do papel. Vira D (sem IPE) só se o mais antigo em aberto venceu há `du_min` dias úteis ou mais antes da data-base;
    o resto (vencido há menos que isso, p.ex. no próprio dia, que ainda pode liquidar) é só alerta_snd, no degrau normal. pagos: debentures.le_pagos."""
    if pagos is None or not len(pagos): return {}, {}
    d0, d1 = pd.Timestamp(data) - pd.Timedelta(days=janela), pd.Timestamp(data)
    x = pagos[pagos.evento.str.upper().isin(EVENTOS_SND) & (pagos.data > d0) & (pagos.data <= d1)].assign(ev=lambda t: t.evento.str.upper())
    pago = x[x.liquidado].groupby(['papel', 'ev']).data.max(); out, alerta = {}, {}
    for p, g in x[~x.liquidado & (x.data < d1)].groupby('papel'):
        g = g[[(p, e) not in pago.index or d_ > pago[(p, e)] for e, d_ in zip(g.ev, g.data)]]
        if not len(g): continue
        i = g.data.idxmin(); v = (f'{g.data[i]:%Y-%m-%d}', str(g.evento[i]))
        (out if int(preco.du(g.data[i], d1)) >= du_min else alerta)[p] = v
    return out, alerta

def descricao_default(papel, raiz_, ipe, snd):
    """(origem, texto) do que colocou o papel em D: 'IPE', 'SND' ou 'IPE+SND', com evento e data."""
    partes, orig = [], []
    if raiz_ in ipe: orig.append('IPE'); partes.append(f'IPE: {ipe[raiz_][1]} em {ipe[raiz_][0]}')
    if papel in snd: orig.append('SND'); partes.append(f'SND: {snd[papel][1]} não liquidado(a) desde {snd[papel][0]}')
    return '+'.join(orig), '; '.join(partes)

# ------------------------------------------------------------------ iminência de default e recuperação efetiva
RJ_EM_ESTUDO = (r'(estud|avali|analis|possibilidade|eventual|considera|preparativ).{0,60}(recuperacao (extra)?judicial|\brj\b)'
                r'|(recuperacao (extra)?judicial).{0,40}(em estudo|em avaliacao|em analise|avaliad|estudad)')

def rj_em_estudo(EV, data, janela=JANELA_DEFAULT):
    """{raiz do CNPJ: 'data: assunto'} dos emissores com documento do IPE, nos `janela` dias até a data, sobre pedido de RJ em estudo (assunto) ou de pré-insolvência (categoria pre_rj)."""
    if EV is None or not len(EV): return {}
    d = pd.to_datetime(EV.data_entrega); x = EV[(d <= pd.Timestamp(data)) & (d > pd.Timestamp(data) - pd.Timedelta(days=janela))]
    if 'terceiro' in x: x = x[x.terceiro.astype(str) != 'True']
    m = [bool(re.search(RJ_EM_ESTUDO, _norm(a))) or 'pre_rj' in str(c).split('|') for a, c in zip(x.assunto, x.categorias)]
    x = x[np.array(m, bool)].sort_values('data_entrega', kind='stable')
    return {cnpj.raiz(c): f'{dt_}: {str(a)[:150]}' for c, dt_, a in zip(x.cnpj, x.data_entrega, x.assunto)}

def iminencia(alvo):
    """(flag, motivo, fator sugerido) para o papel fora de default: alerta_snd, RJ em estudo no IPE ou EDF >= EDF_IMINENCIA. O fator sugerido é a EDF de 12 meses do emissor (pd_grau, com o suporte de grupo;
    não a PD implícita no spread, que é a pd_12m da marcação), só para revisão: não muda o PU."""
    edf = alvo.get('pd_grau', np.nan); edf = np.nan if edf is None else float(edf); motivos = []
    if alvo.get('em_default') == True: return False, '', np.nan
    if alvo.get('alerta_snd') == True: motivos.append('alerta_snd')
    if isinstance(alvo.get('rj_estudo'), str) and alvo['rj_estudo']: motivos.append(f'RJ em estudo no IPE ({alvo["rj_estudo"]})')
    if np.isfinite(edf) and edf >= EDF_IMINENCIA: motivos.append(f'EDF {100 * edf:.1f}% >= {100 * EDF_IMINENCIA:.0f}%')
    return bool(motivos), '; '.join(motivos), (edf if motivos else np.nan)

def le_recuperacoes(data, path=RECUPERACOES):
    """{papel: PU recuperado} das recuperações efetivas registradas até a data-base (a mais recente de cada papel). Registro sem responsável, data ou justificativa é erro."""
    if not os.path.exists(path): return {}
    x = pd.read_csv(path, dtype=str).dropna(how='all')
    if not len(x): return {}
    ruins = x[CAMPOS_RECUPERACAO].isna().any(axis=1)
    if ruins.any(): raise ValueError(f'recuperações de default incompletas (exigem {", ".join(CAMPOS_RECUPERACAO)}): {", ".join(x.papel[ruins].fillna("?"))}')
    x = x[pd.to_datetime(x.data) <= pd.Timestamp(data)].sort_values('data', kind='stable')
    return {p: float(v) for p, v in zip(x.papel, x.pu_recuperado)}

# ------------------------------------------------------------------ emissão implícita e desvio do emissor
def emissao_implicita(indexador, taxa_pct, pct_par, dur, curva):
    """Taxa de emissão (na forma do papel, em %) que, com a taxa de mercado e a duration, reproduz o %PU par: (1 + emissão)/(1 + mercado) elevado à duration = %PU par/100 (fluxo
    equivalente de um pagamento só). No %DI, a conta é feita na taxa efetiva anual equivalente."""
    if not (np.isfinite(taxa_pct) and np.isfinite(pct_par) and pct_par > 0 and np.isfinite(dur) and dur >= DUR_MIN_EMISSAO) or indexador not in IDX: return np.nan
    f = (pct_par / 100) ** (1 / dur)
    if indexador != '%DI': return 100 * ((1 + taxa_pct / 100) * f - 1)
    d = (1 + float(curva.pre(dur))) ** (1 / 252) - 1; ic = (1 + ((1 + d * taxa_pct / 100) ** 252 - 1)) * f - 1
    return 100 * ((1 + ic) ** (1 / 252) - 1) / d

def diverge_emissao(indexador, implicita, cadastro):
    """Diferença (implícita − cadastro, em p.p.) e flag: mais de 0,5 p.p. do DI no %DI; mais de 25 bps nos demais."""
    if not (np.isfinite(implicita) and cadastro is not None and np.isfinite(cadastro)): return np.nan, False
    dif = implicita - cadastro
    return dif, bool(abs(dif) > TOL_EMISSAO.get(indexador, 0.25))

def desvio_emissor(spread_bps, s_emissor, T, classe):
    """(desvio em bps, p90 do degrau 3 da classe, flag): spread marcado − curva do emissor na duration; flag se |desvio| > p90 do |erro| do degrau 3 da classe."""
    if not (np.isfinite(spread_bps) and s_emissor is not None and np.isfinite(s_emissor)): return np.nan, np.nan, False
    l = linha_faixa(T, classe, 'emissor', 'todas', 'todas') if T is not None and len(T) else None
    p90 = float(l.p90_abs_bp) if l is not None else np.nan
    dev = float(spread_bps - s_emissor)
    return dev, p90, bool(np.isfinite(p90) and abs(dev) > p90)

# ------------------------------------------------------------------ teto de resgate (callable)
def teto_resgate(alvo):
    """PU de recompra conhecido do papel (Manual de MVJ 6.7.8): o PU de resgate informado em resgates_manual.csv ou, com resgate antecipado facultativo no SND e prêmio no cadastro, PU par x (1 + prêmio, em %).
    Sem preço de recompra conhecido devolve nan e o PU não é limitado: o SND deixa o prêmio vazio mesmo quando a escritura o prevê, e o teto no PU par cortaria preços de mercado legítimos."""
    manual = alvo.get('pu_resgate_manual', np.nan)
    if manual is not None and np.isfinite(manual) and manual > 0: return float(manual)
    par_ = alvo.get('pu_par', np.nan); premio = alvo.get('premio_resgate', np.nan)
    if alvo.get('resgate_antecipado') != True or not par_ > 0: return np.nan      # == True: a coluna ausente vem como nan
    if not (premio is not None and np.isfinite(premio) and premio > 0): return np.nan
    return par_ * (1 + premio / 100)

def le_resgates(path=RESGATES):
    """{papel: PU de recompra} registrados manualmente a partir da escritura. Registro sem responsável, data ou justificativa é erro."""
    if not os.path.exists(path): return {}
    x = pd.read_csv(path, dtype=str).dropna(how='all')
    if not len(x): return {}
    ruins = x[['papel', 'pu_resgate', 'responsavel', 'data', 'justificativa']].isna().any(axis=1)
    if ruins.any(): raise ValueError(f'resgates_manual.csv incompleto (exige papel, pu_resgate, responsavel, data, justificativa): {", ".join(x.papel[ruins].fillna("?"))}')
    return {p: float(str(v).replace(',', '.')) for p, v in zip(x.papel, x.pu_resgate)}

def aplica_teto(alvo, r, F, curva):
    """PU = mín(PU marcado, PU de resgate). Quando o teto vale, a taxa, o spread, o % do par e a faixa passam a ser os do PU limitado; pu_sem_teto guarda o PU do critério."""
    teto = teto_resgate(alvo)
    if alvo.get('resgate_antecipado') == True and not np.isfinite(teto): r['callable_sem_preco'] = True      # sinaliza; PU não muda
    if not np.isfinite(teto) or not np.isfinite(r['pu']): return r
    for k in ('pu_min', 'pu_max'):
        if np.isfinite(r[k]): r[k] = min(r[k], teto)
    if np.isfinite(r['pu_min']): r['faixa_pu'] = (r['pu_max'] - r['pu_min']) / 2
    if r['pu'] <= teto * (1 + 1e-9): return r
    r.update(teto_resgate=True, pu_sem_teto=r['pu'], pu=teto, pct_par=100 * teto / alvo['pu_par'])
    if np.isfinite(r['dif_modelo_pu']): r['dif_modelo_pu'] = teto - r['pu_modelo']
    if F is not None and len(F):
        idx, dur = alvo['indexador'], alvo['duration']
        r.update(spread_bps=spread_de_pu(F, curva, idx, teto, dur), taxa_pct=taxa_de_pu(F, curva, idx, teto), taxa_pct_di=pct_di_de_pu(F, curva, idx, teto), taxa_di_mais=di_mais_de_pu(F, curva, idx, teto))
        r['emissao_implicita'] = emissao_implicita(idx, r['taxa_pct'], r['pct_par'], dur, curva)
        r['dif_emissao_pp'], r['flag_emissao'] = diverge_emissao(idx, r['emissao_implicita'], r['emissao_cadastro'])
    return r

# ------------------------------------------------------------------ hierarquia
def mercado_ativo(dias, volume, n=N_DIAS, min_volume=None):
    return dias >= MIN_DIAS_NEG * n - 1e-9 and volume >= (MIN_VOLUME if min_volume is None else min_volume)

def nivel_cpc46(degrau, ativo=False, peso_modelo=0.0):
    if degrau == '1': return 1 if ativo else 2
    if degrau in ('2', '2b', '3'): return 2
    if degrau == '4': return 3 if peso_modelo > 0 else 2
    return 3 if degrau in ('5', '6', '6g', 'D') else None

def hierarquia(alvo, negocios, T, data, n=N_DIAS, filtro_bp=FILTRO_BP, min_negocios=MIN_NEGOCIOS, curva_spread=None, premios=None, tratamento_default='valor_justo', ordem_fontes='negocios_primeiro'):
    """alvo: dict(spread_ind, s_emissor, n_emissor, d_emissor, s_comp, n_comp, d_comp, s_modelo, classe, grupo, faixa_papeis, faixa_valor, em_default, pu_par), spreads em bps
    (nan = não disponível). negocios: DataFrame(data, spread_bps, volume, n_negocios[, pu_medio, quantidade, classe]) do papel. T: tabela de erros. curva_spread: base do degrau 6.
    Devolve degrau, nível CPC 46, método, spread, pesos, contagens, dispersão e p90."""
    if tratamento_default not in TRATAMENTOS_DEFAULT: raise ValueError(f'tratamento_default deve ser um de {TRATAMENTOS_DEFAULT}')
    if ordem_fontes not in ORDENS_FONTES: raise ValueError(f'ordem_fontes_primarias deve ser um de {ORDENS_FONTES}')
    fin = lambda k: alvo.get(k) is not None and np.isfinite(alvo.get(k))
    r = dict(degrau='', nivel_cpc46=None, metodo=SEM_MARCACAO + 'sem negócios, indicativa, pares, modelo ou curva', spread_bps=np.nan, peso_comparaveis=np.nan, peso_modelo=np.nan,
             filtro_2b='', premio_isencao_bps=np.nan, premio_nivel='', n_negocios=0, dias_com_negocio=0, volume_janela=0.0, dias_extra=0, volume_extra=0.0, nivel_cpc46_com_intragrupo=None, pct_intragrupo=np.nan, n_comparaveis=int(alvo.get('n_comp') or 0), n_emissor=int(alvo.get('n_emissor') or 0),
             celula_curva='', n_celula=0, dispersao_bps=np.nan, p90_bps=np.nan, pu_negocios=np.nan, aviso='', n_inconsistentes=0, volume_inconsistente=0.0, motivo_inconsistencia='')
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
        if tratamento_default == 'manual_mvj':      # deságio de 100% até a recuperação efetiva: negócios não formam preço
            if len(x): volumes(x); r['n_negocios'] = int(x.n_negocios.sum())
            rec = fin('pu_recuperado')
            r.update(pu_negocios=float(alvo['pu_recuperado']) if rec else 0.0, aviso='manual MVJ: recuperação efetiva registrada' if rec else 'manual MVJ: deságio de 100% (PU 0) até recuperação efetiva registrada')
        elif len(x):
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
    if alvo.get('falta_cadastro'): r['metodo'] = FALTA_CADASTRO; return r
    if 'indexador' in alvo and alvo['indexador'] not in IDX:
        cadastrado = alvo.get('tipo') != 'CRI/CRA' or str(alvo.get('indice') or '').strip()
        r['metodo'] = SEM_MARCACAO + 'indexador não precificado' if cadastrado else FALTA_CADASTRO; return r
    todos_ativo = False
    def referencia_2b():
        """Sem indicativa, o filtro do 2b usa a curva do emissor (degrau 3); sem ela, a curva do degrau 6; sem nenhuma (só na construção da própria curva), a mediana dos negócios."""
        if fin('s_emissor'): return alvo['s_emissor'], 'curva do emissor (degrau 3)'
        s = spread_curva(curva_spread, alvo)[0] if curva_spread is not None else np.nan
        return (s, 'curva do degrau 6') if np.isfinite(s) else (np.nan, 'mediana dos próprios negócios')
    def pelos_negocios(x, degrau):
        """Degraus 1 e 2b: média por volume dos negócios do grupo, filtrada, com o mínimo de negócios."""
        if degrau == '2b':      # sem ANBIMA do papel, o 2b confere também contra a curva do emissor ou do degrau 6
            if fin('spread_ref_anbima'): r['filtro_2b'] = 'ANBIMA indicativa (PU)'
            else:
                ref, r['filtro_2b'] = referencia_2b(); x = filtra_negocios(x, ref, filtro_bp, k=0.0)      # aqui a curva não é a referência do papel: só o piso d
        s, disp, k, _ = agrega_negocios(x)
        if degrau == '1' or k >= min_negocios: r['n_negocios'] = k
        if k >= min_negocios: r.update(degrau=degrau, spread_bps=s, dispersao_bps=disp)
    if janela is not None:      # filtro de consistência sobre a janela inteira; a ANBIMA é só a referência, nunca o preço
        ref = alvo.get('spread_ind') if fin('spread_ind') else alvo.get('spread_ref_anbima')
        antes = negocios[negocios.data < f'{inicio_janela(data, n):%Y-%m-%d}']
        janela, fora = consistencia_negocios(janela, antes, ref, filtro_bp)
        if len(fora): r.update(n_inconsistentes=int(fora.n_negocios.sum()), volume_inconsistente=float(fora.volume.sum()), motivo_inconsistencia=motivo_inconsistencia(fora))
        todos = janela; volumes(todos)
        todos_ativo = agrega_negocios(todos)[2] >= min_negocios and mercado_ativo(r['dias_com_negocio'], r['volume_janela'], n)
        if ordem_fontes == 'negocios_primeiro' or not fin('spread_ind'): pelos_negocios(do_grupo(janela, 'EXTRAGRUPO'), '1')
    if not r['degrau']:
        if fin('spread_ind'): r.update(degrau='2', spread_bps=alvo['spread_ind'])
        elif janela is not None: pelos_negocios(do_grupo(janela, 'INTRAGRUPO'), '2b')
    if not r['degrau']:
        if fin('s_emissor'): r.update(degrau='3', spread_bps=alvo['s_emissor'], dispersao_bps=alvo.get('d_emissor', np.nan))
        elif fin('s_comp'):
            b, c = (linha_faixa(T, alvo['classe'], m, alvo['faixa_papeis'], alvo['faixa_valor']) for m in ('comparaveis_comum', 'modelo_comum'))
            wb, wc = pesos(np.nan if b is None else b.mse, np.nan if c is None else c.mse, True, fin('s_modelo'))
            r.update(degrau='4', spread_bps=wb * alvo['s_comp'] + (wc * alvo['s_modelo'] if wc else 0.0), peso_comparaveis=wb, peso_modelo=wc, dispersao_bps=alvo.get('d_comp', np.nan))
        elif fin('s_modelo'):
            s = alvo['s_modelo']; prem = premio_de(premios, alvo) if alvo.get('classe') == 'isento' and fin('s_modelo_trib') else None
            if prem: s = alvo['s_modelo_trib'] + prem[0]; r.update(premio_isencao_bps=prem[0], premio_nivel=prem[1])
            r.update(degrau='5', spread_bps=s, peso_comparaveis=0.0, peso_modelo=1.0)
        else:
            s, k, disp, cel = spread_curva(curva_spread, alvo)
            prem = premio_de(premios, alvo) if alvo.get('classe') == 'isento' else None
            if prem:      # base tributada + prêmio: a curva dos isentos já traz a isenção
                s2, k2, disp2, cel2 = spread_curva(curva_spread, dict(alvo, classe='tributado'))
                if k2 >= MIN_TRIBUTADOS: s, k, disp, cel = s2 + prem[0], k2, disp2, cel2 + ' (tributados + prêmio de isenção)'; r.update(premio_isencao_bps=prem[0], premio_nivel=prem[1])
            if k:
                generica = cel.startswith(('duration', 'todos'))      # sem rating nem setor do emissor: curva só por duration
                r.update(degrau='6g' if generica else '6', spread_bps=s, dispersao_bps=disp, n_celula=k, celula_curva=cel)
                if generica: r['aviso_6g'] = AVISO_6G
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
             dif_modelo_pu=np.nan, dif_modelo_bps=np.nan, emissao_implicita=np.nan, emissao_cadastro=alvo.get('taxa_emissao', np.nan), dif_emissao_pp=np.nan, flag_emissao=False,
             desvio_emissor_bps=np.nan, p90_emissor_bps=np.nan, flag_desvio_emissor=False, teto_resgate=False, pu_sem_teto=np.nan, callable_sem_preco=False)
    par_ = alvo.get('pu_par', np.nan)
    pct = lambda pu: 100 * pu / par_ if par_ > 0 else np.nan
    if r['degrau'] == 'D': r.update(pu=pu_neg, pct_par=pct(pu_neg)); return r
    if not r['degrau']: return r
    anbima = r['degrau'] == '2' and np.isfinite(alvo.get('pu_anbima', np.nan))
    ind = r['degrau'] == '2' and np.isfinite(alvo.get('taxa_indicativa', np.nan))
    if F is None or not len(F):
        if anbima: r.update(pu=alvo['pu_anbima'], pct_par=pct(alvo['pu_anbima']), taxa_pct=alvo['taxa_indicativa'] if ind else np.nan); aplica_teto(alvo, r, F, curva)
        else: r.update(degrau='', nivel_cpc46=None, nivel_cpc46_com_intragrupo=None, metodo=SEM_MARCACAO + 'sem fluxo de caixa', spread_bps=np.nan, p90_bps=np.nan)
        return r
    r['pu'] = pu = alvo['pu_anbima'] if anbima else pu_de_spread(F, curva, idx, r['spread_bps'], dur)
    r['taxa_pct'] = alvo['taxa_indicativa'] if ind else taxa_de_pu(F, curva, idx, pu)
    r['taxa_pct_di'] = pct_di_de_pu(F, curva, idx, pu); r['taxa_di_mais'] = di_mais_de_pu(F, curva, idx, pu)
    r['pct_par'] = pct(pu)
    r['emissao_implicita'] = emissao_implicita(idx, r['taxa_pct'], r['pct_par'], dur, curva)
    r['dif_emissao_pp'], r['flag_emissao'] = diverge_emissao(idx, r['emissao_implicita'], r['emissao_cadastro'])
    r['desvio_emissor_bps'], r['p90_emissor_bps'], r['flag_desvio_emissor'] = desvio_emissor(r['spread_bps'], alvo.get('s_emissor'), T, alvo['classe'])
    if np.isfinite(r['p90_bps']) and np.isfinite(r['spread_bps']):
        a, b = (pu_de_spread(F, curva, idx, r['spread_bps'] + s * r['p90_bps'], dur) for s in (1, -1))
        r.update(pu_min=min(a, b), pu_max=max(a, b), faixa_pu=abs(b - a) / 2)
    if np.isfinite(alvo.get('s_modelo', np.nan)):
        r['pu_modelo'] = pm = pu_de_spread(F, curva, idx, alvo['s_modelo'], dur)
        r['dif_modelo_pu'] = pu - pm
        if np.isfinite(r['spread_bps']): r['dif_modelo_bps'] = r['spread_bps'] - alvo['s_modelo']
    return aplica_teto(alvo, r, F, curva)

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
    c = c[((pd.to_numeric(c.grau.map(_grau), errors='coerce') - g).abs() <= FAIXA_GRAU) & ((c.duration - alvo['duration']).abs() <= FAIXA_DURATION)] if np.isfinite(g) else c.iloc[:0]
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

def resumo_laudos(M, intragrupo, backtest_1b=None, excecoes=None, premios=None, mudancas_premio=None, janela_excecoes=20, ordem_fontes='negocios_primeiro'):
    """Cabeçalho do arquivo de laudos: ordem do preço (tabela 1b), intragrupo por tipo, mudança de nível, sensibilidade do nível 1, exceções do cadastro e limitações.
    intragrupo: tabela tipo, volume, pct_intragrupo. excecoes: tabela papel, volume, pct_intragrupo dos CRI/CRA sem indexador."""
    n_b3 = int((M.metodo == FALTA_CADASTRO).sum()); M = M[M.metodo != FALTA_CADASTRO]      # o universo B3 sem cadastro é informativo (lista abaixo): fora do quadro e das coberturas
    d1 = M[M.degrau == '1']
    mud = M[M.nivel_cpc46.notna() & M.nivel_cpc46_com_intragrupo.notna() & (M.nivel_cpc46 != M.nivel_cpc46_com_intragrupo)]
    L = ['RESUMO', f'  Ordem do preço (ordem_fontes_primarias = {ordem_fontes}): {TEXTO_ORDEM[ordem_fontes]}.',
         '  Justificativa (backtest 1b: prever o negócio extragrupo do dia escondido; mediana/p90 do |erro| em bps, amostra comum):']
    L += [f'    {t}' for t in (justificativa_ordem(backtest_1b, c) for c in ('isento', 'tributado')) if t]
    L += ['  Volume negociado na janela por tipo e fração intragrupo (todos os negócios coletados):']
    L += [f'    {x.tipo}: R$ {x.volume / 1e6:,.1f} mi, {x.pct_intragrupo:.1f}% intragrupo' for x in intragrupo.itertuples()]
    L.append(f'  Papéis que mudaram de nível CPC 46 por não contar o intragrupo no mercado ativo: {len(mud)} (1 → 2: {int(((mud.nivel_cpc46_com_intragrupo == 1) & (mud.nivel_cpc46 == 2)).sum())}).')
    s = ', '.join(f'R$ {m / 1e6:g} mi: {sum(mercado_ativo(a, b, min_volume=m) for a, b in zip(d1.dias_extra, d1.volume_extra))}' for m in VOLUMES_SENSIBILIDADE)
    L.append(f'  Sensibilidade do nível 1 ao volume mínimo (extragrupo), papéis no nível 1: {s}.')
    L.append(f'  Universo marcável (ANBIMA/SND): {len(M)} papéis, {int(M.metodo.str.startswith(SEM_MARCACAO).sum())} sem marcação. Universo B3 sem cadastro completo (informativo, fora destas contagens): {n_b3} papéis.')
    G = M[M.degrau == '6g']
    if len(G): L += ['', f'Critério 6g (curva genérica, só duration): {len(G)} papéis. {AVISO_6G}.'] + [f'  {x.papel}: spread {x.spread_bps:.0f} bps (célula {x.celula_curva}, {int(x.n_celula)} papéis)' for x in G.sort_values('papel').head(30).itertuples()] + ([f'  ... e mais {len(G) - 30}'] if len(G) > 30 else [])
    D = M[M.degrau == 'D']
    L += ['', f'Default (critério D): {len(D)} papéis. Regra: RJ/RE ajuizada ou vencimento antecipado declarado (IPE da CVM) ou juros/amortização "NÃO LIQUIDADO" (SND); preço e spread nunca classificam.',
          '  origem: ' + (', '.join(f'{k} {v}' for k, v in D.default_origem.value_counts().items()) or 'nenhum')]
    L += [f'  {x.papel}: {x.default_evento}' for x in D.sort_values('papel').itertuples()]
    if 'teto_resgate' in M:
        L += ['', f'teto_resgate: {int((M.teto_resgate == True).sum())} papéis com PU limitado ao PU de recompra conhecido (resgates_manual.csv ou prêmio do SND); '
              f'{int((M.get("callable_sem_preco", pd.Series(dtype=bool)) == True).sum())} com resgate antecipado facultativo sem preço de recompra (PU não limitado, só sinalizado).']
    if 'iminencia_default' in M:
        I = M[M.iminencia_default == True]
        L += ['', f'iminencia_default: {len(I)} papéis fora de default com alerta_snd, RJ em estudo no IPE ou EDF >= {100 * EDF_IMINENCIA:.0f}%; fator sugerido = PD de 12 meses, para revisão (não muda o PU).']
    if 'alerta_snd' in M:
        A = M[M.alerta_snd == True]
        L += ['', f'alerta_snd: {len(A)} papéis com juros/amortização "NÃO LIQUIDADO" no SND, sem IPE, que não viram D: vencido há menos de {DU_MIN_SND} dias úteis ou sem confirmação de preço (negócios próprios na janela com PU abaixo de {100 * PU_MIN_CONFIRMA:.0f}% do par). Revisão manual; ficam no critério normal.']
        L += [f'  {x.papel}: {x.alerta_snd_evento} · critério {x.degrau or "-"}' for x in A.sort_values('papel').itertuples()]
    if 'flag_desvio_emissor' in M:
        f = M[M.flag_desvio_emissor == True]; c = M[M.desvio_emissor_bps.notna()]
        L += ['', f'Controle por emissor (spread marcado − curva do emissor na duration; flag se |desvio| > p90 do critério 3 da classe): {len(f)} de {len(c)} papéis com desvio calculado acima do p90.']
        L += [f'  {x.papel}: desvio {x.desvio_emissor_bps:+.1f} bps (p90 {x.p90_emissor_bps:.1f}), critério {x.degrau}' for x in f.reindex(f.desvio_emissor_bps.abs().sort_values(ascending=False).index).head(15).itertuples()]
        e = M[M.flag_emissao == True]; n = M.emissao_implicita.notna().sum()
        L += ['', f'Consistência taxa × PU (emissão implícita × cadastro; limite 0,5 p.p. no %DI e 25 bps nos demais): {len(e)} de {n} papéis divergentes.']
        L += [f'  {x.papel} ({x.indexador}): implícita {x.emissao_implicita:.3f} × cadastro {x.emissao_cadastro:.3f} ({x.dif_emissao_pp:+.3f} p.p.)' for x in e.reindex(e.dif_emissao_pp.abs().sort_values(ascending=False).index).head(15).itertuples()]
    if premios is not None and len(premios):
        L += ['', 'Prêmio de isenção (mediana de isento − tributado, bps; critérios 1 a 3), aplicado aos isentos dos critérios 5 e 6 sobre a base tributada:', premios.round(1).to_string(index=False)]
        if mudancas_premio is not None: L.append(f'  Papéis com PU alterado em mais de 0,5 p.p. do par pelo prêmio: {mudancas_premio}.')
    if excecoes is not None and len(excecoes):
        L += ['', f'Sem marcação: falta cadastro: {len(excecoes)} papéis (preencher em src/aplicacoes/cadastro_manual_cri_cra.csv: indexador, taxa_emissao, vencimento e pu_par ou vna), por volume negociado nos últimos {janela_excecoes} dias úteis:']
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
         f'  critério {v("metodo")} · nível CPC 46: {v("nivel_cpc46")} · pesos: comparáveis {v("peso_comparaveis")}, modelo {v("peso_modelo")}',
         f'  negócios na janela {v("n_negocios")} em {v("dias_com_negocio")} dia(s), volume R$ {v("volume_janela", 2)} (extragrupo: {v("dias_extra")} dia(s), R$ {v("volume_extra", 2)}) · comparáveis {v("n_comparaveis")} · papéis do emissor {v("n_emissor")}'
         + (f' · célula da curva: {x["celula_curva"]} ({x["n_celula"]} papéis)' if x.get('degrau') in ('6', '6g') else ''),
         f'  taxa de marcação {v("taxa_pct")}% na forma do papel · {v("taxa_pct_di")}% do DI · DI + {v("taxa_di_mais")}% · spread equivalente {v("spread_bps", 1)} bps',
         f'  PU {v("pu")} · % do PU par {v("pct_par")} · faixa de incerteza ±{v("p90_bps", 1)} bps (PU {v("pu_min")} a {v("pu_max")}) · dispersão {v("dispersao_bps", 1)} bps',
         f'  preço de modelo {v("pu_modelo")} · diferença {v("dif_modelo_pu")} em PU ({v("dif_modelo_bps", 1)} bps de spread)']
    if isinstance(x.get('default_evento'), str) and x['default_evento']: L.append(f'  default (D) por: {x["default_evento"]}')
    if x.get('teto_resgate') == True: L.append(f'  teto_resgate: resgate antecipado facultativo (SND); PU {v("pu")} limitado ao PU de resgate (PU do critério {v("pu_sem_teto")})')
    if x.get('override') == True: L.append(f'  OVERRIDE de {x.get("override_responsavel")} em {x.get("override_data")}: {x.get("override_justificativa")} (PU do critério {v("pu_sem_override")})')
    if x.get('iminencia_default') == True: L.append(f'  iminencia_default: {x.get("iminencia_motivo")}; fator sugerido (EDF de 12 meses) {v("fator_sugerido", 4)}, para revisão')
    if pd.notna(x.get('pd_12m')) and pd.notna(x.get('pd_p_inf')):
        L.append(f'  PD implícita no spread (12 m, neutra ao risco, teto): {100 * x["pd_12m"]:.3f}% (faixa {100 * x["pd_p_inf"]:.3f}% a {100 * x["pd_p_sup"]:.3f}%)' + (f' · {x["pd_flags"]}' if isinstance(x.get('pd_flags'), str) and x['pd_flags'] else ''))
    if x.get('degrau') == '6g': L.append(f'  AVISO 6g: {AVISO_6G}')
    if x.get('alerta_snd') == True: L.append(f'  ALERTA SND: {x.get("alerta_snd_evento")}')
    if x.get('degrau') == '2b' and isinstance(x.get('filtro_2b'), str) and x['filtro_2b']: L.append(f'  filtro do 2b contra: {x["filtro_2b"]}')
    if isinstance(x.get('motivo_inconsistencia'), str) and x['motivo_inconsistencia']:
        L.append(f'  {FLAG_INCONSISTENTE}: {int(x["n_inconsistentes"])} negócio(s), R$ {x["volume_inconsistente"]:,.2f}, fora de max({FILTRO_K:g} × referência, {FILTRO_BP:g} bps): {x["motivo_inconsistencia"]}')
    if pd.notna(x.get('premio_isencao_bps')): L.append(f'  prêmio de isenção {x["premio_isencao_bps"]:+.1f} bps ({x.get("premio_nivel")}) sobre a base tributada')
    if pd.notna(x.get('emissao_implicita')):
        L.append(f'  emissão implícita {v("emissao_implicita")} × cadastro {v("emissao_cadastro")} ({v("dif_emissao_pp")} p.p.)' + (' · DIVERGENTE' if x.get('flag_emissao') == True else ''))
    if pd.notna(x.get('desvio_emissor_bps')): L.append(f'  desvio da curva do emissor {v("desvio_emissor_bps", 1)} bps (p90 do critério 3: {v("p90_emissor_bps", 1)})' + (' · ACIMA DO P90' if x.get('flag_desvio_emissor') == True else ''))
    if isinstance(x.get('flags'), str) and x['flags']: L.append(f'  observações: {x["flags"]}')
    t = justificativa_ordem(backtest_1b, x['classe']) if x.get('degrau') in ('1', '2', '2b') else ''
    ordem = x.get('ordem_fontes') if x.get('ordem_fontes') in ORDENS_FONTES else 'negocios_primeiro'
    L.append(f'  ordem das fontes primárias: {ordem} · {TEXTO_ORDEM[ordem]}')
    if t: L.append(f'  backtest 1b das fontes, mediana/p90 em bps · {t}')
    if x.get('degrau') == '1':
        s = ', '.join(f'R$ {m / 1e6:g} mi → nível {1 if mercado_ativo(x.get("dias_extra") or 0, x.get("volume_extra") or 0.0, min_volume=m) else 2}' for m in VOLUMES_SENSIBILIDADE)
        L.append(f'  sensibilidade ao volume mínimo: {s}')
    antes = x.get('nivel_cpc46_com_intragrupo')
    if antes is not None and pd.notna(antes) and pd.notna(x.get('nivel_cpc46')) and antes != x.get('nivel_cpc46'):
        L.append(f'  contando os negócios intragrupo no preço e no mercado ativo, o nível seria {antes}')
    fr = x.get('pct_intragrupo')
    L.append('  Limitações:')
    L.append('  - negócios entre empresas do mesmo grupo (classificação INTRAGRUPO da B3) não entram no critério 1 nem no mercado ativo; o boletim não identifica as partes'
             + (f' (INTRAGRUPO: {fr:.1f}% do volume do papel na janela)' if fr is not None and pd.notna(fr) else ''))
    L.append(f'  - {LIMITACAO_B3}')
    if x.get('sem_vna') == True: L.append('  - CRI/CRA sem VNA público: o PU é indicativo (calculado sobre nominal de 1.000)')
    return '\n'.join(L)

def calcula_informado(alvo, F, curva, negocios, T, data, valor, tipo, **par):
    """Calculadora do app: o usuário informa a taxa (na forma do papel, em %) OU o PU. Devolve o outro valor, o %PU par, o spread equivalente, a emissão implícita (e a divergência do
    cadastro), a curva do emissor na duration, o desvio em bps e o degrau e o nível do CPC 46 que o critério daria ao papel (`marca`, independente do valor informado)."""
    idx, dur = alvo['indexador'], alvo['duration']
    pu = pu_de_taxa(F, curva, idx, valor) if tipo == 'taxa' else float(valor)
    taxa = float(valor) if tipo == 'taxa' else taxa_de_pu(F, curva, idx, pu)
    par_ = alvo.get('pu_par', np.nan); pct = 100 * pu / par_ if par_ > 0 else np.nan
    sp = spread_de_pu(F, curva, idx, pu, dur)
    emi = emissao_implicita(idx, taxa, pct, dur, curva); dif, flag = diverge_emissao(idx, emi, alvo.get('taxa_emissao', np.nan))
    se = alvo.get('s_emissor', np.nan); dev, p90, fl = desvio_emissor(sp, se, T, alvo['classe'])
    m = marca(alvo, F, curva, negocios, T, data, **par)
    return dict(pu=pu, taxa_pct=taxa, pct_par=pct, spread_bps=sp, emissao_implicita=emi, emissao_cadastro=alvo.get('taxa_emissao', np.nan), dif_emissao_pp=dif, flag_emissao=flag,
                curva_emissor_bps=se, curva_emissor_taxa_pct=db.taxa_de_spread(idx, se / 1e4, dur, curva) if np.isfinite(se) else np.nan, desvio_emissor_bps=dev, p90_emissor_bps=p90,
                flag_desvio_emissor=fl, degrau=m['degrau'], metodo=m['metodo'], nivel_cpc46=m['nivel_cpc46'], pu_criterio=m['pu'], spread_criterio_bps=m['spread_bps'],
                dif_criterio_bps=sp - m['spread_bps'] if np.isfinite(m['spread_bps']) else np.nan)
