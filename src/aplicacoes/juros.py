"""Curva livre de risco (prefixada e IPCA), taxas efetivas anuais na base 252, da ETTJ da ANBIMA (arquivo diário público, parâmetros Svensson). Cache em raw/curvas/; em falha, a última
ETTJ do histórico (saida/historico/anbima_ettj.parquet) dentro da tolerância de src/fontes.py."""
import glob, json, os, urllib.parse, urllib.request
import numpy as np, pandas as pd
import fontes

URL_ANBIMA = 'https://www.anbima.com.br/informacoes/est-termo/CZ-down.asp'
AGENTE = {'User-Agent': 'Mozilla/5.0'}
T_MIN = 126 / 252   # 1º vértice publicado da ETTJ: abaixo dele a taxa é a desse vértice (a Svensson extrapolada leva a taxa real curta a quase zero)

def baixa(url, destino, dados=None, valida=lambda b: len(b) > 0, timeout=180, esperas=()):
    """Baixa para `destino` se ainda não existir; só grava se `valida(bytes)`. Retorna o caminho."""
    if os.path.exists(destino): return destino
    req = urllib.request.Request(url, data=urllib.parse.urlencode(dados).encode() if dados else None, headers=AGENTE)
    def chama():
        with urllib.request.urlopen(req, timeout=timeout) as r: b = r.read()
        if not valida(b): raise fontes.SemDado(f'resposta inesperada de {url}')
        return b
    b = fontes.tenta(chama, esperas, nome=os.path.basename(destino))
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

def ettj_anbima(data, cache, t_min=T_MIN, esperas=()):
    d = pd.Timestamp(data)
    arq = baixa(URL_ANBIMA, os.path.join(cache, f'ettj_{d:%Y-%m-%d}.csv'), dict(Idioma='PT', Dt_Ref=f'{d:%d/%m/%Y}', saida='csv'), lambda b: b'PREFIXADOS;' in b, timeout=60, esperas=esperas)
    pre, ipca = le_ettj(open(arq, encoding='latin-1').read())
    return curva_de_params(pre, ipca, d, t_min)

def curva_de_params(pre, ipca, data, t_min=T_MIN):
    corta = lambda T: np.maximum(np.asarray(T, float), t_min)
    return Curva(lambda T: svensson(pre, corta(T)), lambda T: svensson(ipca, corta(T)), f'ETTJ ANBIMA de {pd.Timestamp(data):%d/%m/%Y}')

def _do_historico(base, data):
    """(curva, data) da última ETTJ gravada até a data."""
    f = os.path.join(base, 'saida', 'historico', 'anbima_ettj.parquet')
    if not os.path.exists(f): return None
    C = pd.read_parquet(f); C = C[C.data <= f'{pd.Timestamp(data):%Y-%m-%d}']
    if not len(C): return None
    dia = C.data.max(); C = C[C.data == dia].set_index('curva')[['b1', 'b2', 'b3', 'b4', 'l1', 'l2']]
    c = curva_de_params(tuple(C.loc['pre']), tuple(C.loc['ipca']), dia); c.flag = f'ETTJ em contingência ({pd.Timestamp(dia):%d/%m/%Y})'
    return c, pd.Timestamp(dia)

def carrega_curva(base, data, log=print, esperas=fontes.ESPERAS):
    """Curva da data-base; em falha, a última do histórico dentro da tolerância (acima dela, FonteDegradada)."""
    c, _ = fontes.busca('anbima_ettj', lambda: ettj_anbima(data, os.path.join(base, 'raw', 'curvas')), lambda: _do_historico(base, data), data_ref=data, esperas=esperas, log=log)
    return c

def serie_cdi(base, data, log=print):
    """CDI diário (% a.a.) até a data, para o juro corrido (SGS 4389, cache raw/cdi_4389.csv). Em falha, o cache completado com o CDI gravado nas rodadas (params_*.json), valendo o último
    valor conhecido nos dias intermediários; a data do dado é a do último valor gravado (tolerância de 'cdi_sgs')."""
    import kmv_painel as kp
    raw, data = os.path.join(base, 'raw'), pd.Timestamp(data)
    def chama():
        S = kp.cdi_sgs4389(raw, data)
        if not len(S) or fontes.defasagem('cdi_sgs', S.index.max(), data) > 1: raise fontes.SemDado('série do CDI não chegou à data-base')
        return S
    def reserva():
        f = os.path.join(raw, 'cdi_4389.csv')
        S = pd.read_csv(f, parse_dates=['data']).set_index('data').valor if os.path.exists(f) else pd.Series(dtype=float)
        for p in glob.glob(os.path.join(base, 'saida', 'historico', 'params_????-??-??.json')):
            x = json.load(open(p)); S[pd.to_datetime(x['data_cdi'], format='%d/%m/%Y')] = float(x['cdi_pct'])
        S = S.sort_index(); S = S[S.index <= data]
        if not len(S): return None
        dias = pd.bdate_range(S.index.min(), data)
        return S.reindex(S.index.union(dias)).ffill(), S.index.max()
    return fontes.busca('cdi_sgs', chama, reserva, data_ref=data, data_dado=lambda S: S.index.max(), esperas=(), log=log)[0]
