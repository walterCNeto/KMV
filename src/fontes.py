"""Contingência das fontes externas (centralizada). Toda chamada externa passa por `tenta` (4 novas tentativas com espera crescente) e cada fonte por `busca`: se a chamada falha, usa o
último dado gravado enquanto a defasagem estiver dentro da tolerância; acima dela levanta FonteDegradada. Fonte do KMV: a rodada aborta como degradada (código 2). Fonte das
aplicações: só as aplicações são puladas. O registro da rodada fica em work/fontes_rodada.jsonl e é consolidado em saida/historico/fontes_<data>.csv."""
import datetime as dt, json, os, time, urllib.error
import pandas as pd

# ------------------------------------------------------------------ tolerâncias (dias úteis 'du' ou corridos 'dc') e criticidade
TOLERANCIA = {
    'precos_yahoo': (0, 'du'),        # sem tolerância: vale a guarda de cobertura (src/qualidade.py)
    'precos_cotahist': (0, 'du'),     # idem; pregões sem arquivo entram pelo Yahoo (src/precos/cotahist.py)
    'acoes_yahoo': (10, 'du'), 'fundamentus': (10, 'du'),
    'cdi_sgs': (5, 'du'), 'ibovespa': (5, 'du'),
    'cvm': (45, 'dc'),                # ITR, DFP, FCA, IPE e cadastro
    'anbima_ettj': (3, 'du'), 'anbima_titulos': (3, 'du'), 'anbima_debentures': (3, 'du'), 'snd': (3, 'du'), 'anbima_cri_cra': (3, 'du'), 'b3_negocios': (3, 'du'),
    'cvm_securit': (90, 'dc'), 'b3_isin': (30, 'dc'),      # informe mensal de CRI/CRA e base de ISINs (cadastro_cri_cra.py)
}
FONTES_KMV = ('precos_yahoo', 'precos_cotahist','acoes_yahoo', 'fundamentus', 'cdi_sgs', 'ibovespa', 'cvm')      # as demais são das aplicações
ESPERAS = (10, 30, 60, 120)           # s antes de cada nova tentativa

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLUNAS = ['fonte', 'status', 'data_dado', 'defasagem', 'unidade', 'tolerancia', 'criticidade', 'mensagem', 'registrado_em']

class SemDado(ValueError):
    """Resposta válida do servidor, mas sem o dado (dia não publicado, página sem o conteúdo): não adianta repetir."""

class FonteDegradada(Exception):
    def __init__(self, fonte, mensagem):
        super().__init__(f'{fonte}: {mensagem}'); self.fonte = fonte; self.critica = fonte in FONTES_KMV

def definitivo(e):
    """Erros que não se resolvem repetindo: dado inexistente e HTTP 4xx (exceto 408 e 429)."""
    return isinstance(e, SemDado) or (isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500 and e.code not in (408, 429))

def tenta(fn, esperas=ESPERAS, dorme=None, log=print, nome=''):
    """Chama fn(); em falha transitória repete depois de cada espera. Levanta o último erro."""
    for i in range(len(esperas) + 1):
        try: return fn()
        except Exception as e:
            if definitivo(e) or i == len(esperas): raise
            log(f'  {nome or "fonte"}: falha ({type(e).__name__}: {str(e)[:80]}); tentativa {i + 2}/{len(esperas) + 1} em {esperas[i]} s')
            (dorme or time.sleep)(esperas[i])

def defasagem(fonte, data_dado, data_ref=None):
    """Dias (úteis ou corridos, conforme a fonte) entre a data do dado e a referência (padrão: hoje)."""
    d, r = pd.Timestamp(data_dado).normalize(), pd.Timestamp(data_ref or dt.date.today()).normalize()
    if TOLERANCIA[fonte][1] == 'dc': return max((r - d).days, 0)
    return max(len(pd.bdate_range(d, r)) - (1 if d.day_of_week < 5 else 0), 0) if d <= r else 0

def arquivo_registro(base=None): return os.path.join(base or BASE, 'work', 'fontes_rodada.jsonl')

def registra(fonte, status, data_dado=None, data_ref=None, mensagem='', base=None):
    """status: ok | contingência | falha."""
    tol, un = TOLERANCIA[fonte]
    r = dict(fonte=fonte, status=status, data_dado=None if data_dado is None else f'{pd.Timestamp(data_dado):%Y-%m-%d}',
             defasagem=None if data_dado is None else defasagem(fonte, data_dado, data_ref), unidade=un, tolerancia=tol,
             criticidade='KMV' if fonte in FONTES_KMV else 'aplicações', mensagem=str(mensagem)[:200], registrado_em=dt.datetime.now().isoformat(timespec='seconds'))
    f = arquivo_registro(base); os.makedirs(os.path.dirname(f), exist_ok=True)
    for i in range(20):      # no Windows o antivírus ou o indexador podem travar o arquivo por um instante
        try:
            with open(f, 'a', encoding='utf-8') as h: h.write(json.dumps(r, ensure_ascii=False) + '\n')
            break
        except PermissionError:
            if i == 19: raise
            time.sleep(0.25)
    return r

def busca(fonte, chama, reserva=None, data_dado=None, data_ref=None, esperas=ESPERAS, dorme=None, log=print, base=None):
    """(valor, registro). chama(): valor novo. reserva(): (valor, data do dado) do último dado gravado, ou None. data_dado: data do dado novo (ou função do valor); padrão: a referência."""
    try:
        v = tenta(chama, esperas, dorme, log, fonte)
    except Exception as e:
        erro = f'{type(e).__name__}: {str(e)[:120]}'
        try: r = reserva() if reserva else None
        except Exception as e2: log(f'AVISO: {fonte}: reserva ilegível ({e2!r:.80})'); r = None
        tol, un = TOLERANCIA[fonte]
        if r is None:
            registra(fonte, 'falha', None, data_ref, erro, base); raise FonteDegradada(fonte, f'falhou e não há dado gravado ({erro})') from e
        v, d = r; lag = defasagem(fonte, d, data_ref)
        if lag > tol:
            registra(fonte, 'falha', d, data_ref, erro, base)
            raise FonteDegradada(fonte, f'falhou e o último dado ({pd.Timestamp(d):%d/%m/%Y}) tem {lag} {un} de defasagem, acima da tolerância de {tol} ({erro})') from e
        log(f'AVISO: {fonte}: em contingência com o dado de {pd.Timestamp(d):%d/%m/%Y} ({lag} {un}); {erro}')
        return v, registra(fonte, 'contingência', d, data_ref, erro, base)
    d = data_dado(v) if callable(data_dado) else (data_dado or data_ref or dt.date.today())
    return v, registra(fonte, 'ok', d, data_ref, '', base)

# ------------------------------------------------------------------ último dado gravado (raw/contingencia/)
def caminho(nome, base=None): return os.path.join(base or BASE, 'raw', 'contingencia', nome)

def salva_ultimo(nome, df, data=None, base=None):
    f = caminho(nome, base); os.makedirs(os.path.dirname(f), exist_ok=True)
    df.to_csv(f, index=False); json.dump(dict(data=f'{pd.Timestamp(data or dt.date.today()):%Y-%m-%d}'), open(f + '.json', 'w'))

def le_ultimo(nome, base=None, **kw):
    """(DataFrame, data) do último dado salvo; None se não há."""
    f = caminho(nome, base)
    if not os.path.exists(f) or not os.path.exists(f + '.json'): return None
    return pd.read_csv(f, **kw), pd.Timestamp(json.load(open(f + '.json'))['data'])

# ------------------------------------------------------------------ registro consolidado e avisos
def limpa(base=None):
    f = arquivo_registro(base)
    if os.path.exists(f): os.remove(f)

def tabela(base=None):
    """Uma linha por fonte: o último registro ruim (contingência ou falha); sem nenhum, o último."""
    f = arquivo_registro(base)
    if not os.path.exists(f): return pd.DataFrame(columns=COLUNAS)
    D = pd.DataFrame([json.loads(l) for l in open(f, encoding='utf-8') if l.strip()], columns=COLUNAS)
    D['_p'] = D.status.map({'ok': 0, 'contingência': 1, 'falha': 2})
    return D.sort_values(['fonte', '_p'], kind='stable').drop_duplicates('fonte', keep='last').drop(columns='_p').reset_index(drop=True)

def grava(hist, data, base=None):
    """saida/historico/fontes_<data>.csv; funde com o que já houver da mesma data (o registro novo da fonte substitui o antigo)."""
    D = tabela(base)
    if not len(D): return D
    f = os.path.join(hist, f'fontes_{data}.csv'); os.makedirs(hist, exist_ok=True)
    if os.path.exists(f):
        v = pd.read_csv(f); D = pd.concat([v[~v.fonte.isin(D.fonte)], D], ignore_index=True)
    D.sort_values('fonte').to_csv(f, index=False)
    return D

def fora_do_normal(D): return D[D.status != 'ok'] if len(D) else D

def avisos(D):
    """Uma frase por fonte em contingência ou falha."""
    out = []
    for x in fora_do_normal(D).itertuples():
        quando = 'sem dado gravado' if pd.isna(x.data_dado) else f'dado de {pd.Timestamp(x.data_dado):%d/%m/%Y}, defasagem de {int(x.defasagem)} {"dias úteis" if x.unidade == "du" else "dias corridos"}'
        out.append(f'{x.fonte} ({x.status}): {quando}; motivo: {x.mensagem}')
    return out

def flag(D, fontes=None):
    """Texto da coluna de flag do resultado: '' se todas as fontes (ou as pedidas) estão ok."""
    x = fora_do_normal(D)
    if fontes is not None: x = x[x.fonte.isin(fontes)]
    return '; '.join(f'{f} ({s})' for f, s in zip(x.fonte, x.status))
