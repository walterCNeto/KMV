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
        from aplicacoes import preco
        dias = pd.date_range(S.index.min(), data)      # só dias úteis: preencher um feriado acrescentaria um dia de juro
        dias = dias[np.is_busday(dias.values.astype('datetime64[D]'), holidays=preco.FERIADOS)]
        return S.reindex(S.index.union(dias)).ffill(), S.index.max()
    return fontes.busca('cdi_sgs', chama, reserva, data_ref=data, data_dado=lambda S: S.index.max(), esperas=(), log=log)[0]

URL_IPCA = 'https://api.bcb.gov.br/dados/serie/bcdata.sgs.433/dados?formato=json&dataInicial=01/01/2000&dataFinal={fim:%d/%m/%Y}'

def serie_ipca(base, data, log=print, esperas=fontes.ESPERAS):
    """IPCA mensal (% no mês; SGS 433), indexado no 1º dia do mês, gravado em saida/historico/ipca_sgs433.csv; em falha, o gravado."""
    f = os.path.join(base, 'saida', 'historico', 'ipca_sgs433.csv'); data = pd.Timestamp(data)
    def le(): return pd.read_csv(f, parse_dates=['data']).set_index('data').valor
    def chama():
        req = urllib.request.Request(URL_IPCA.format(fim=data), headers=AGENTE)
        def pede():
            with urllib.request.urlopen(req, timeout=90) as r: return json.loads(r.read())
        j = fontes.tenta(pede, esperas, nome='SGS 433')
        S = pd.Series([float(x['valor']) for x in j], index=pd.to_datetime([x['data'] for x in j], dayfirst=True)).rename_axis('data').rename('valor')
        os.makedirs(os.path.dirname(f), exist_ok=True); S.to_csv(f)
        return S
    # o mês fechado sai por volta do dia 10 do mês seguinte: a data do dado é o fim desse prazo
    dado = lambda S: min(S.index.max() + pd.DateOffset(months=2, days=14), data)
    reserva = lambda: (le(), dado(le())) if os.path.exists(f) else None
    return fontes.busca('cdi_sgs', chama, reserva, data_ref=data, data_dado=dado, esperas=(), log=log)[0]

def flat_forward(curva, passo=126, n=80):
    """A mesma curva com interpolação flat-forward (base 252) entre os vértices da ETTJ (múltiplos de `passo` dias úteis): log do fator de desconto linear em du."""
    T = np.arange(1, n + 1) * passo / 252
    def interp(f):
        if f is None: return None
        L = T * np.log1p(np.asarray(f(T), float))
        def g(t):
            x = np.maximum(np.asarray(t, float), T[0])
            return np.expm1(np.interp(x, T, L) / x)
        return g
    return Curva(interp(curva.pre), interp(curva.ipca), curva.fonte + ' (flat-forward)', curva.flag)
