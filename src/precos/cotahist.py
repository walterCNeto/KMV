"""Preços diários do COTAHIST da B3 (layout de largura fixa), com o Yahoo como contingência dos pregões cujo arquivo ainda não saiu.

Arquivos: COTAHIST_A{AAAA}.ZIP (anual) e COTAHIST_D{DDMMAAAA}.ZIP (diário), em cache em data/cotahist/raw/ (fora do git). Séries do universo em
data/cotahist/series/<TICKER>.parquet: preco_fech é o preço de tela por ação (PREULT/100/FATCOT), sem ajuste.

Para o KMV, `close` é a série ajustada PARA TRÁS por desdobramentos, grupamentos e bonificações (mesma convenção do close do Yahoo): o último preço é o de tela e
os retornos não têm o salto do evento. Proventos em dinheiro não são ajustados. Bonificação paga em OUTRA classe (classe nova da mesma raiz estreia no dia ex): fator 1 na classe que não recebeu.
Troca de código com troca de ISIN: src/precos/depara_tickers.csv (ticker_antigo, ticker_novo, data_troca, fonte, fator = multiplicador da quantidade na troca).
Decisões revisadas à mão em src/precos/eventos_manuais.csv prevalecem sobre a detecção.
Eventos detectados em data/cotahist/eventos.csv (fator = multiplicador da
quantidade de ações, como em splits_yahoo.csv: 10 = desdobramento 1:10; 0,1 = grupamento 10:1)."""
import datetime as dt, io, os, urllib.error, urllib.request, zipfile
import numpy as np, pandas as pd
import fontes

URL = 'https://bvmf.bmfbovespa.com.br/InstDados/SerHist/'
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 02 lote padrão; 05 sancionadas, 06 concordatárias, 07 recuperação extrajudicial, 08 recuperação judicial, 09 RAET, 11 intervenção (sem estes, as companhias em
# situação especial, as de maior risco de crédito, ficariam sem preço). Fracionário (96), FII (12) etc. ficam de fora; opções e termo saem pelo TPMERC.
CODBDI = ('02', '05', '06', '07', '08', '09', '11')
TPMERC_VISTA = '010'
COLUNAS = ['date', 'codbdi', 'ticker', 'especi', 'preabe', 'premax', 'premin', 'preco_fech', 'volume', 'voltot', 'fatcot', 'codisi', 'dismes']
COLUNAS_SERIE = ['ticker', 'date', 'preco_fech', 'volume', 'codisi', 'fonte', 'especi', 'dismes']
MANUAIS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eventos_manuais.csv')
DEPARA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'depara_tickers.csv')
JANELA_DIAS = 430            # dias corridos, a mesma janela pedida ao Yahoo
ATRASO_ANUAL = 10            # dias úteis sem cobertura a partir dos quais o anual do ano corrente é baixado de novo (antes disso, só diários)

# ------------------------------------------------------------------ leitura do layout
def le_linhas(linhas):
    """Registros TIPREG=01 do mercado à vista nos CODBDI aceitos. Posições do layout B3 (1-based): DATA 3-10, CODBDI 11-12, CODNEG 13-24, TPMERC 25-27, ESPECI 40-49,
    PREABE 57-69, PREMAX 70-82, PREMIN 83-95, PREULT 109-121, QUATOT 153-170, VOLTOT 171-188, FATCOT 211-217, CODISI 231-242, DISMES 243-245.
    Preços têm 2 casas implícitas e são cotados por FATCOT ações: unitário = valor/100/FATCOT."""
    out = []
    for l in linhas:
        if l[0:2] != '01' or l[24:27] != TPMERC_VISTA or l[10:12] not in CODBDI: continue
        fc = int(l[210:217]) or 1
        preco = lambda i, j: int(l[i:j]) / 100 / fc
        out.append((l[2:10], l[10:12], l[12:24].strip(), ' '.join(l[39:49].split()), preco(56, 69), preco(69, 82), preco(82, 95), preco(108, 121),
                    float(int(l[152:170])), int(l[170:188]) / 100, fc, l[230:242].strip(), l[242:245].strip()))
    D = pd.DataFrame(out, columns=COLUNAS)
    D['date'] = pd.to_datetime(D.date, format='%Y%m%d')
    return D

def le_zip(caminho):
    """Lê o ZIP; guarda o resultado em <nome>.parquet ao lado dele (o anual tem ~1 GB de texto)."""
    cache = os.path.splitext(caminho)[0] + '.parquet'
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(caminho): return pd.read_parquet(cache)
    with zipfile.ZipFile(caminho) as z, z.open(z.namelist()[0]) as f: D = le_linhas(io.TextIOWrapper(f, 'latin1'))
    D.to_parquet(cache, index=False)
    return D

# ------------------------------------------------------------------ download
def nome_anual(ano): return f'COTAHIST_A{ano}.ZIP'
def nome_diario(dia): return f'COTAHIST_D{pd.Timestamp(dia):%d%m%Y}.ZIP'

def _get(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'kmv-pipeline'})
    with urllib.request.urlopen(req, timeout=600) as r: return r.read()

def baixa(nome, pasta, get=_get, refaz=False, esperas=(5, 15), log=print):
    """Caminho do ZIP em `pasta` (baixa se não houver ou se refaz). None se indisponível; se a nova descarga falhar, fica o que já havia."""
    dest = os.path.join(pasta, nome)
    if os.path.exists(dest) and not refaz: return dest
    try:
        b = fontes.tenta(lambda: get(URL + nome), esperas=esperas, log=log, nome=nome)
        if not zipfile.is_zipfile(io.BytesIO(b)): raise fontes.SemDado('resposta não é um ZIP')
    except Exception as e:
        if not (isinstance(e, urllib.error.HTTPError) and e.code == 404): log(f'AVISO: {nome} indisponível ({type(e).__name__}: {str(e)[:80]})')
        return dest if os.path.exists(dest) else None
    os.makedirs(pasta, exist_ok=True)
    with open(dest + '.tmp', 'wb') as h: h.write(b)
    os.replace(dest + '.tmp', dest)
    return dest

def coleta(hoje, raw, get=_get, log=print):
    """(registros à vista dos pregões de [hoje - JANELA_DIAS, hoje), dias úteis sem arquivo depois da cobertura do anual)."""
    hoje = pd.Timestamp(hoje).normalize(); ini = hoje - pd.Timedelta(days=JANELA_DIAS); partes, coberto = [], ini - pd.Timedelta(days=1)
    for ano in range(ini.year, hoje.year + 1):
        f = baixa(nome_anual(ano), raw, get, log=log)
        D = le_zip(f) if f else None
        limite = min(pd.Timestamp(ano, 12, 20), hoje - pd.offsets.BDay(ATRASO_ANUAL))
        if D is not None and D.date.max() < limite:
            D = le_zip(baixa(nome_anual(ano), raw, get, refaz=True, log=log))
        if D is not None and len(D): partes.append(D); coberto = max(coberto, D.date.max())
    faltam = []
    for dia in pd.bdate_range(coberto + pd.Timedelta(days=1), hoje - pd.Timedelta(days=1)):
        f = baixa(nome_diario(dia), raw, get, esperas=(), log=log)
        if f: partes.append(le_zip(f))
        else: faltam.append(dia)  # feriado também cai aqui; nesse caso o Yahoo não traz linha
    D = pd.concat(partes, ignore_index=True) if partes else le_linhas([])
    return D[(D.date >= ini) & (D.date < hoje)].drop_duplicates(['ticker', 'date'], keep='last'), faltam

def le_depara(arq=DEPARA):
    """ticker_novo -> (ticker_antigo, data_troca, fator)."""
    if not os.path.exists(arq): return {}
    X = pd.read_csv(arq, dtype={'ticker_antigo': str, 'ticker_novo': str})
    return {x.ticker_novo: (x.ticker_antigo, pd.Timestamp(x.data_troca), float(x.fator)) for x in X.itertuples()}

def antecessores(tickers, depara):
    """Os tickers antigos (em cadeia) do de-para para os tickers pedidos."""
    out, fila = set(), list(tickers)
    while fila:
        t = fila.pop()
        if t in depara and depara[t][0] not in out: out.add(depara[t][0]); fila.append(depara[t][0])
    return out

def extrai(D, ticker, depara=None, _vistos=()):
    """Linhas do ticker, emendadas para trás com as do código anterior de mesmo CODISI (troca de código de negociação) e, na falta dele, pelo de-para."""
    depara = le_depara() if depara is None else depara
    g = D[D.ticker == ticker].sort_values('date')
    if g.empty: return g
    ant = D[(D.codisi == g.codisi.iloc[-1]) & (D.ticker != ticker) & (D.date < g.date.iloc[0])].drop_duplicates('date', keep='last')
    g = pd.concat([ant, g]).sort_values('date')
    if ticker in depara and ticker not in _vistos:
        velho, troca, _ = depara[ticker]
        if not (g.date < troca).any():
            v = extrai(D, velho, depara, (*_vistos, ticker))
            g = pd.concat([v[v.date < troca], g]).sort_values('date')
    return g.assign(ticker=ticker)

def estreias(D):
    """{(raiz, data)} das classes de ação (final 3 a 8) que começam a negociar dentro da janela com ISIN novo."""
    if D.empty: return {}
    x = D[D.ticker.str.fullmatch(r'[A-Z0-9]{4}[3-8]')]
    ini = x.groupby(['codisi']).date.min(); p = x.sort_values('date').drop_duplicates('ticker')
    p = p[(p.date > D.date.min()) & (p.date.values == ini.reindex(p.codisi).values)]
    out = {}
    for t, d in zip(p.ticker, p.date): out.setdefault((t[:4], d), set()).add(t)
    return out

# ------------------------------------------------------------------ eventos societários e ajuste
_FRACOES = sorted({float(n) for n in range(2, 11)} | {12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 150.0, 200.0, 250.0, 500.0, 1000.0} | {1.5, 2.5})
_BONUS = (1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 4 / 3, 1.40, 1.50)

def _ex(especi):
    """Marcador de 'ex' do ESPECI (ex.: 'ON EB NM' -> 'EB'); '' se não houver."""
    return next((x for x in str(especi).split()[1:] if x[0] == 'E' and len(x) > 1), '')

def _fracao(f, tol, lado=0):
    """Fração simples mais próxima do fator de quantidade f, dentro de tol em log; None se nenhuma."""
    cand = list(_BONUS) + _FRACOES
    c = min([x for x in cand + [1 / x for x in cand] if lado == 0 or (x - 1) * lado > 0], key=lambda x: abs(np.log(f / x)))  # lado: +1 só fatores > 1; -1 só < 1
    return c if abs(np.log(f / c)) <= tol else None

def detecta_eventos(g, splits=(), novas=()):
    """g: série de um ticker (date, preco_fech, especi, dismes) em ordem de data. splits: [(data, fator)] do Yahoo, só como referência do fator exato.
    Fator implícito na série = preço anterior / preço do dia. Regras, na ordem:
      0. Marcador de bonificação (B) com classe nova da mesma raiz estreando no dia (`novas`: datas): paga em outra classe, fator 1.
      1. ESPECI passa a marcar ex-bonificação/grupamento (B, G ou EX) com mudança do número de distribuição: é evento.
         Fator: o do Yahoo se compatível com o preço; senão a fração simples mais próxima.
      2. Split do Yahoo com |ln fator| > ln 1,4 entre os dois pregões e preço compatível.
      3. Número de distribuição muda sem marcador, razão > 1,8x e próxima de fração simples.
      4. Sem nada disso, só razão >= 4x e próxima de fração simples.
    Uma queda de 50% sem marcador nem distribuição não é evento.
    Retorna [dict(data, fator, razao_preco, origem)]; fator 1 = marcado, mas sem fator determinável (não ajusta)."""
    out = []; ant = None
    splits = [(pd.Timestamp(d), float(f)) for d, f in splits]
    for x in g.sort_values('date').itertuples():
        if ant is None or not (x.preco_fech > 0): ant = x if x.preco_fech > 0 else ant; continue
        imp = ant.preco_fech / x.preco_fech; lr = np.log(imp)
        ex = _ex(x.especi); novo_ex = ex != _ex(ant.especi)
        mudou = bool(x.dismes) and bool(ant.dismes) and x.dismes != ant.dismes
        # split do Yahoo datado entre os dois pregões (folga de 3 dias corridos), compatível com o preço
        ys = [f for d, f in splits if ant.date < d <= x.date + pd.Timedelta(days=3)]
        fy = float(np.prod(ys)) if ys else None
        marcado = mudou and novo_ex and ('B' in ex or 'G' in ex or ex == 'EX')
        # com o marcador da B3 a folga é maior: em grupamentos extremos de ações de centavos o preço do 1º dia se afasta muito do fator
        if fy is not None and abs(np.log(imp / fy)) > max(0.10, min(0.70 if marcado else 0.50, 0.6 * abs(np.log(fy)))): fy = None
        fator = origem = None
        if marcado and 'B' in ex and x.date in novas: fator, origem = 1.0, f'{ex} bonificacao em outra classe'
        elif marcado:
            if fy is not None: fator, origem = fy, f'{ex}+yahoo'
            else:
                # sem o Yahoo: G (grupamento) só reduz a quantidade, com razão de pelo menos 1,5x; B (bonificação/desdobramento) só aumenta
                lado = -1 if 'G' in ex else 1 if 'B' in ex else 0
                minimo = np.log(1.5) * 0.9 if 'G' in ex else 0.04
                fator = _fracao(imp, 0.30 if abs(lr) > np.log(1.6) else 0.05, lado) if abs(lr) > minimo and (lado == 0 or lr * lado > 0) else None
                origem = f'{ex}+preco' if fator else f'{ex} sem fator'; fator = fator or 1.0
        elif fy is not None and abs(np.log(fy)) > np.log(1.4) and (mudou or x.fonte == 'yahoo' or abs(lr) > np.log(1.4)): fator, origem = fy, 'yahoo+preco'
        elif mudou and not (novo_ex and ex) and abs(lr) > np.log(1.8):
            fator = _fracao(imp, 0.15); origem = 'distribuicao+preco'
        elif abs(lr) >= np.log(4) and not (novo_ex and ex):
            fator = _fracao(imp, 0.10); origem = 'preco'
        if fator is not None: out.append(dict(data=x.date, fator=fator, razao_preco=x.preco_fech / ant.preco_fech, origem=origem))
        ant = x
    return out

def eventos_serie(t, jan, splits, manuais, depara, novas):
    """Eventos da série do ticker: detecção, grupamento da troca de código (de-para) e decisões manuais, nessa ordem de precedência."""
    datas = {d for (raiz, d), ts in novas.items() if raiz == t[:4] and ts - {t}} if novas else set()
    ev = detecta_eventos(jan, splits, datas)
    if t in depara:
        _, troca, fator = depara[t]; g = jan.sort_values('date'); a, b = g[g.date < troca], g[g.date >= troca]
        if fator != 1 and len(a) and len(b):
            d = b.date.iloc[0]; ev = sorted([e for e in ev if e['data'] != d] + [dict(data=d, fator=fator, razao_preco=b.preco_fech.iloc[0] / a.preco_fech.iloc[-1], origem='depara')], key=lambda e: e['data'])
    return aplica_manuais(ev, manuais.get(t, {}))

def estimado(origem):
    """Fator tirado só do preço (sem o Yahoo nem decisão revisada)."""
    return origem == 'preco' or (origem.endswith('+preco') and origem != 'yahoo+preco')

def le_manuais(arq=MANUAIS):
    """ticker -> {data: (fator, motivo)}: decisões revisadas à mão, que prevalecem sobre a detecção (fator 1 = não ajustar)."""
    if not os.path.exists(arq): return {}
    M = {}
    for t, d, f, m in pd.read_csv(arq, dtype={'ticker': str})[['ticker', 'data', 'fator', 'motivo']].itertuples(index=False): M.setdefault(t, {})[pd.Timestamp(d)] = (float(f), m)
    return M

def aplica_manuais(eventos, manuais):
    """Troca o fator dos eventos detectados pelo revisado (manuais: {data: (fator, motivo)} do ticker). Só altera evento detectado: não cria evento."""
    return [dict(e, fator=manuais[e['data']][0], origem=f"manual: {manuais[e['data']][1]}") if e['data'] in manuais else e for e in eventos]

def ajusta(g, eventos):
    """Série no formato do pipeline (ticker, date, close, adjclose, volume): preços anteriores a cada evento divididos pelo fator e quantidade negociada
    multiplicada por ele (o volume financeiro não muda). O último preço é o de tela."""
    g = g.sort_values('date'); f = np.ones(len(g))
    for e in eventos: f[(g.date < e['data']).values] *= e['fator']
    close = g.preco_fech.values / f
    return pd.DataFrame(dict(ticker=g.ticker.values, date=pd.to_datetime(g.date).dt.date.values, close=close, adjclose=close, volume=g.volume.values * f))

# ------------------------------------------------------------------ séries persistidas e log
def junta(velha, nova):
    """Uma linha por data: COTAHIST prevalece sobre Yahoo (backfill) e, na mesma fonte, a linha nova sobre a antiga."""
    partes = [x for x in (velha, nova) if x is not None and len(x)]
    if not partes: return pd.DataFrame(columns=COLUNAS_SERIE)
    S = pd.concat(partes, ignore_index=True)
    S['_p'] = (S.fonte == 'cotahist').astype(int)
    S = S.sort_values(['date', '_p'], kind='stable').drop_duplicates('date', keep='last')
    return S[COLUNAS_SERIE].reset_index(drop=True)

def grava_eventos(arq, ticker_eventos):
    """ticker_eventos: {ticker: eventos}. Substitui no log as linhas dos tickers processados."""
    cols = ['ticker', 'data', 'fator', 'razao_preco', 'origem', 'flag']
    L = [dict(ticker=t, data=f"{e['data']:%Y-%m-%d}", fator=round(e['fator'], 10), razao_preco=round(e['razao_preco'], 6), origem=e['origem'], flag='fator_estimado' if estimado(e['origem']) else '')
         for t, ev in ticker_eventos.items() for e in ev]
    novo = pd.DataFrame(L, columns=cols)
    if os.path.exists(arq):
        v = pd.read_csv(arq, dtype={'ticker': str}); partes = [x for x in (v[~v.ticker.isin(ticker_eventos)], novo) if len(x)]
        novo = pd.concat(partes, ignore_index=True) if partes else novo
    os.makedirs(os.path.dirname(arq), exist_ok=True)
    novo.sort_values(['ticker', 'data']).to_csv(arq, index=False)

def le_splits(base=BASE):
    """ticker -> [(data, fator)] do último splits_yahoo.csv disponível."""
    for f in (os.path.join(base, 'work', 'splits_yahoo.csv'), fontes.caminho('splits_yahoo.csv', base)):
        if os.path.exists(f):
            S = {}
            for t, d, v in pd.read_csv(f, dtype={'ticker': str})[['ticker', 'data', 'fator']].itertuples(index=False): S.setdefault(t, []).append((d, v))
            return S
    return {}

class Precos:
    """Mesma interface de precos_yahoo.baixa_precos, com o COTAHIST como fonte. `yahoo(tickers, hoje, esperados, esperas)` é a contingência."""
    def __init__(self, hoje, yahoo, base=BASE, get=_get, log=print):
        self.hoje, self.yahoo, self.base, self.log, self.get = pd.Timestamp(hoje).normalize(), yahoo, base, log, get
        self.pasta = os.path.join(base, 'data', 'cotahist'); self._col = None
        self.dias_yahoo = set()  # pregões que entraram pelo Yahoo nesta rodada

    def _coleta(self):
        if self._col is None: self._col = coleta(self.hoje, os.path.join(self.pasta, 'raw'), self.get, self.log)
        return self._col

    def _serie(self, t): return os.path.join(self.pasta, 'series', f'{t}.parquet')

    def baixa_precos(self, tickers, esperados=(), esperas=()):
        D, faltam = self._coleta(); Y = {}
        if faltam:
            self.log(f'COTAHIST sem arquivo para {len(faltam)} dia(s) útil(eis) ({", ".join(f"{d:%d/%m}" for d in faltam[-5:])}); buscando no Yahoo')
            for y in self.yahoo(list(tickers), self.hoje.date(), esperados, esperas)[0]:
                y = y.assign(date=pd.to_datetime(y.date)); y = y[y.date.isin(faltam)]
                if len(y): Y[y.ticker.iloc[0]] = y
        depara, novas = le_depara(), estreias(D)
        por_codisi = D[D.codisi.isin(D.codisi[D.ticker.isin(set(tickers) | antecessores(tickers, depara))])]
        splits, manuais = le_splits(self.base), le_manuais(); out, falhas, eventos = [], [], {}
        cobertos = D.date.unique()  # pregões com arquivo do COTAHIST: neles, linha antiga do Yahoo sai (quem não negociou não tem preço nesse dia)
        for t in tickers:
            nova = extrai(por_codisi, t, depara).assign(fonte='cotahist')
            velha = pd.read_parquet(self._serie(t)) if os.path.exists(self._serie(t)) else None
            if velha is not None: velha = velha[(velha.fonte != 'yahoo') | ~velha.date.isin(cobertos)]
            if t in Y:
                codisi = nova.codisi.iloc[-1] if len(nova) else (velha.codisi.iloc[-1] if velha is not None and len(velha) else '')
                y = Y[t].assign(preco_fech=Y[t].close, codisi=codisi, fonte='yahoo', especi='', dismes='')[COLUNAS_SERIE]
                nova = y if nova.empty else pd.concat([nova[COLUNAS_SERIE], y], ignore_index=True)
            S = junta(velha, nova[COLUNAS_SERIE] if len(nova) else None)
            jan = S[(S.date >= self.hoje - pd.Timedelta(days=JANELA_DIAS)) & (S.date < self.hoje)]
            if jan.empty: falhas.append(t); continue
            os.makedirs(os.path.dirname(self._serie(t)), exist_ok=True); S.to_parquet(self._serie(t), index=False)
            self.dias_yahoo |= set(jan.date[jan.fonte == 'yahoo'])
            eventos[t] = eventos_serie(t, jan, splits.get(t, ()), manuais, depara, novas)
            out.append(ajusta(jan, eventos[t]))
        grava_eventos(os.path.join(self.pasta, 'eventos.csv'), eventos)
        return out, falhas

    def reajusta(self, tickers):
        """Recalcula o ajuste depois que a rodada atualiza o splits_yahoo.csv. Retorna {ticker: DataFrame no formato do pipeline}."""
        splits, manuais, depara, novas = le_splits(self.base), le_manuais(), le_depara(), estreias(self._coleta()[0]); out, eventos = {}, {}
        for t in tickers:
            if not os.path.exists(self._serie(t)): continue
            S = pd.read_parquet(self._serie(t)); jan = S[(S.date >= self.hoje - pd.Timedelta(days=JANELA_DIAS)) & (S.date < self.hoje)]
            eventos[t] = eventos_serie(t, jan, splits.get(t, ()), manuais, depara, novas); out[t] = ajusta(jan, eventos[t])
        grava_eventos(os.path.join(self.pasta, 'eventos.csv'), eventos)
        return out
