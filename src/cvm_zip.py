"""Zips da CVM em disco (raw/zips/): baixa quando falta e, para os anos recentes, rebaixa se o arquivo local tem mais de 1 dia ou se o tamanho/Last-Modified do
servidor mudou. Usado por run_all.py (extração para o KMV) e por build_cvm.py (escores), que assim compartilham o mesmo arquivo."""
import datetime as dt, json, os, time, urllib.request
import fontes

MAX_IDADE = 24 * 3600  # s

def _get(url):
    def chama():
        with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'kmv-pipeline', 'Cache-Control': 'no-cache'}), timeout=180) as r: return r.read()
    return fontes.tenta(chama, nome=url.split('/')[-1])

def _head(url):
    """(tamanho, Last-Modified) do servidor; (None, None) se a consulta falhar."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'kmv-pipeline'}), timeout=30) as r:
            return r.headers.get('Content-Length'), r.headers.get('Last-Modified')
    except Exception: return None, None

def obtem_zip(url, dest, recente=True, agora=None, get=_get, head=_head):
    """Caminho local do zip e se foi baixado agora. Ano antigo (recente=False): só baixa se não existir. Ano recente: rebaixa se o arquivo local tem mais de
    1 dia ou se tamanho/Last-Modified do servidor diferem dos gravados no último download (sidecar `dest + '.json'`); sem resposta do servidor, mantém o local."""
    agora = time.time() if agora is None else agora; meta = dest + '.json'
    if os.path.exists(dest):
        if not recente: return dest, False
        velho = agora - os.path.getmtime(dest) > MAX_IDADE
        if not velho:
            tam, lm = head(url); m = json.load(open(meta)) if os.path.exists(meta) else {}
            if tam is None or (m.get('tamanho') == tam and m.get('last_modified') == lm): return dest, False
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try: dados = get(url)
    except Exception as e:
        if not os.path.exists(dest): raise
        d = dt.date.fromtimestamp(os.path.getmtime(dest)); lag = fontes.defasagem('cvm', d)
        msg = f'{os.path.basename(dest)}: {type(e).__name__}: {str(e)[:80]}'
        if lag > fontes.TOLERANCIA['cvm'][0]:
            fontes.registra('cvm', 'falha', d, mensagem=msg); raise fontes.FonteDegradada('cvm', f'{msg}; zip local com {lag} dias') from e
        fontes.registra('cvm', 'contingência', d, mensagem=msg); return dest, False
    tam, lm = head(url)
    open(dest + '.tmp', 'wb').write(dados); os.replace(dest + '.tmp', dest)  # só substitui o arquivo antigo com o download completo
    json.dump(dict(tamanho=tam, last_modified=lm), open(meta, 'w'))
    return dest, True
