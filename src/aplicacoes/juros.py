"""Curva livre de risco (prefixada e IPCA), taxas efetivas anuais na base 252. Fontes, em ordem: ETTJ da ANBIMA (arquivo diário público, parâmetros Svensson); taxas referenciais DI x pré
da B3 (só prefixada); CDI plano (flag). Cache em raw/curvas/."""
import io, os, urllib.parse, urllib.request
import numpy as np, pandas as pd

URL_ANBIMA = 'https://www.anbima.com.br/informacoes/est-termo/CZ-down.asp'
URL_B3 = 'https://www2.bmf.com.br/pages/portal/bmfbovespa/lumis/lum-taxas-referenciais-bmf-ptBR.asp'
AGENTE = {'User-Agent': 'Mozilla/5.0'}
T_MIN = 126 / 252   # 1º vértice publicado da ETTJ: abaixo dele a taxa é a desse vértice (a Svensson extrapolada leva a taxa real curta a quase zero)

def baixa(url, destino, dados=None, valida=lambda b: len(b) > 0, timeout=180):
    """Baixa para `destino` se ainda não existir; só grava se `valida(bytes)`. Retorna o caminho."""
    if os.path.exists(destino): return destino
    req = urllib.request.Request(url, data=urllib.parse.urlencode(dados).encode() if dados else None, headers=AGENTE)
    with urllib.request.urlopen(req, timeout=timeout) as r: b = r.read()
    if not valida(b): raise ValueError(f'resposta inesperada de {url}')
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    with open(destino, 'wb') as f: f.write(b)
    return destino

def svensson(p, T):
    """Taxa (decimal) no prazo T em anos; p = (b1, b2, b3, b4, l1, l2) como publicados pela ANBIMA."""
    b1, b2, b3, b4, l1, l2 = p; t = np.maximum(np.asarray(T, float), 1 / 252)
    f = lambda l: (1 - np.exp(-l * t)) / (l * t)
    return b1 + b2 * f(l1) + b3 * (f(l1) - np.exp(-l1 * t)) + b4 * (f(l2) - np.exp(-l2 * t))

class Curva:
    """pre(T) e ipca(T): taxa efetiva anual (decimal) no prazo T em anos (du/252). fonte: texto; flag: '' se ETTJ da ANBIMA."""
    def __init__(self, pre, ipca, fonte, flag=''): self.pre, self.ipca, self.fonte, self.flag = pre, ipca, fonte, flag

def le_ettj(texto):
    num = lambda x: float(x.replace(',', '.'))
    linhas = texto.splitlines()
    def params(chave):
        l = next(l for l in linhas if l.startswith(chave + ';'))
        return tuple(num(x) for x in l.split(';')[1:7])
    return params('PREFIXADOS'), params('IPCA')

def ettj_anbima(data, cache, t_min=T_MIN):
    d = pd.Timestamp(data)
    arq = baixa(URL_ANBIMA, os.path.join(cache, f'ettj_{d:%Y-%m-%d}.csv'), dict(Idioma='PT', Dt_Ref=f'{d:%d/%m/%Y}', saida='csv'), lambda b: b'PREFIXADOS;' in b)
    pre, ipca = le_ettj(open(arq, encoding='latin-1').read())
    return curva_de_params(pre, ipca, d, t_min)

def curva_de_params(pre, ipca, data, t_min=T_MIN):
    corta = lambda T: np.maximum(np.asarray(T, float), t_min)
    return Curva(lambda T: svensson(pre, corta(T)), lambda T: svensson(ipca, corta(T)), f'ETTJ ANBIMA de {pd.Timestamp(data):%d/%m/%Y}')

def le_b3(html):
    """Tabela DI x pré: dias corridos e taxa base 252 (% a.a.) -> (prazos em anos, taxas decimais)."""
    T = max(pd.read_html(io.StringIO(html), flavor='lxml', decimal=',', thousands='.'), key=len)
    x = T.iloc[:, :2].apply(pd.to_numeric, errors='coerce').dropna()
    return x.iloc[:, 0].values / 365.0, x.iloc[:, 1].values / 100.0

def ettj_b3(data, cache):
    d = pd.Timestamp(data)
    url = URL_B3 + '?' + urllib.parse.urlencode(dict(Data=f'{d:%d/%m/%Y}', Data1=f'{d:%Y%m%d}', slcTaxa='PRE'))
    arq = baixa(url, os.path.join(cache, f'b3_pre_{d:%Y-%m-%d}.html'), valida=lambda b: b'<table' in b)
    t, r = le_b3(open(arq, encoding='latin-1').read())
    if len(t) < 2: raise ValueError('tabela da B3 sem vértices')
    return Curva(lambda T: np.interp(T, t, r), None, f'B3 DI x pré de {d:%d/%m/%Y}', 'curva B3 (sem curva IPCA)')

def carrega_curva(base, data, cdi_pct, log=print):
    cache = os.path.join(base, 'raw', 'curvas')
    for fonte in (ettj_anbima, ettj_b3):
        try: return fonte(data, cache)
        except Exception as e: log(f'AVISO: {fonte.__name__} falhou ({e!r:.100})')
    r = cdi_pct / 100
    return Curva(lambda T: np.full(np.shape(T), r), None, f'CDI plano {cdi_pct}% a.a.', 'CDI plano')
