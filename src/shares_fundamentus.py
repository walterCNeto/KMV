"""Terceira fonte de quantidade de ações: Fundamentus (https://www.fundamentus.com.br/detalhes.php?papel=<TICKER>).
Uso: python shares_fundamentus.py <work_dir>  ->  work/fundamentus.csv
Um GET por ticker σ_E (ticker mais líquido de cada CNPJ em work/precos.csv), 1 req/s, cache em work/fundamentus/<TICKER>.html válido por 7 dias.
Falha de rede ou de leitura nunca quebra o pipeline: o ticker fica sem dado (ou usa o cache vencido) e o script sai com código 0."""
import html as _html, os, re, sys, time, urllib.request
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fontes

URL = 'https://www.fundamentus.com.br/detalhes.php?papel={}'
UA = 'kmv-pipeline (pesquisa academica: Merton/KMV em empresas da B3; 1 req/s)'
VALIDADE = 7 * 24 * 3600
INTERVALO = 1.0
CAMPOS = {'Nro. Ações': 'nro_acoes', 'Valor de mercado': 'valor_mercado', 'Data últ cot': 'data_ult_cot', 'Últ balanço processado': 'ult_balanco',
          'Dív. Bruta': 'div_bruta', 'Dív. Líquida': 'div_liquida', 'Patrim. Líq': 'patrimonio_liquido', 'Vol $ méd (2m)': 'vol_med_2m',
          'Setor': 'setor', 'Subsetor': 'subsetor'}
NUM = {'nro_acoes', 'valor_mercado', 'div_bruta', 'div_liquida', 'patrimonio_liquido', 'vol_med_2m'}
DATA = {'data_ult_cot', 'ult_balanco'}
COLUNAS = ['ticker'] + list(CAMPOS.values()) + ['cache']

def _rotulo_valor(h):
    """{rótulo: texto} de todas as células <span class="txt">rótulo</span></td><td class="data..."><span class="txt">valor</span></td>."""
    par = re.findall(r'<span class="txt">([^<]+)</span>\s*</td>\s*<td class="data[^"]*">\s*<span class="txt">(.*?)</span>\s*</td>', h, flags=re.S)
    out = {}
    for k, v in par:
        out.setdefault(_html.unescape(k).strip(), _html.unescape(re.sub(r'<[^>]+>', '', v)).strip())
    return out

def _num(s):
    """'12.888.700.000' -> 12888700000.0; '-1.234,5' -> -1234.5; vazio/'-' -> NaN."""
    s = (s or '').strip().replace('.', '').replace(',', '.')
    try: return float(s)
    except ValueError: return np.nan

def _data(s):
    try: return pd.to_datetime(s, format='%d/%m/%Y').date().isoformat()
    except (ValueError, TypeError): return None

def parse(h):
    """Campos de interesse de uma página detalhes.php (já decodificada). Rótulo ausente -> NaN/None."""
    d = _rotulo_valor(h); r = {}
    for rot, col in CAMPOS.items():
        v = d.get(rot)
        r[col] = _num(v) if col in NUM else _data(v) if col in DATA else (v or None)
    return r

ESTADO = dict(seguidas=0, fora_do_ar=False, erro='', vencidos=[])
SEGUIDAS = 5

def baixa(t, pasta):
    """Devolve (html, origem): origem 'cache', 'rede' ou 'cache vencido'; (None, None) se não houver nada."""
    f = os.path.join(pasta, f'{t}.html')
    if os.path.exists(f) and time.time() - os.path.getmtime(f) < VALIDADE:
        return open(f, encoding='latin-1').read(), 'cache'
    def chama():
        time.sleep(INTERVALO)  # 1 req/s
        req = urllib.request.Request(URL.format(t), headers={'User-Agent': UA})
        with urllib.request.urlopen(req, timeout=30) as resp: b = resp.read()
        if 'Nro. A' not in b.decode('latin-1'): raise fontes.SemDado('página sem os dados esperados')
        return b
    if not ESTADO['fora_do_ar']:
        try:
            b = fontes.tenta(chama, fontes.ESPERAS if ESTADO['seguidas'] == SEGUIDAS - 1 else (), nome='fundamentus')
            open(f, 'wb').write(b); ESTADO['seguidas'] = 0
            return b.decode('latin-1'), 'rede'
        except fontes.SemDado as e: print(f'  fundamentus {t}: {e}')
        except Exception as e:
            ESTADO['erro'] = f'{type(e).__name__}: {str(e)[:80]}'; ESTADO['seguidas'] += 1; ESTADO['fora_do_ar'] = ESTADO['seguidas'] >= SEGUIDAS
            print(f'  fundamentus {t}: falha ({ESTADO["erro"]})')
    if os.path.exists(f):
        ESTADO['vencidos'].append(os.path.getmtime(f)); return open(f, encoding='latin-1').read(), 'cache vencido'
    return None, None

def registra(D, n):
    """Status da fonte: em contingência quando mais da metade veio de cache vencido ou faltou; acima da tolerância, falha (código 2)."""
    ruins = n - int(D.cache.isin(['rede', 'cache']).sum())
    if not n or ruins <= n / 2: fontes.registra('fundamentus', 'ok', pd.Timestamp.today()); return 0
    d = pd.Timestamp(float(np.median(ESTADO['vencidos'])), unit='s') if ESTADO['vencidos'] else None
    ok = d is not None and len(D) >= n / 2 and fontes.defasagem('fundamentus', d) <= fontes.TOLERANCIA['fundamentus'][0]
    fontes.registra('fundamentus', 'contingência' if ok else 'falha', d, mensagem=ESTADO['erro'] or 'sem dado')
    return 0 if ok else 2

def tickers_sigma(W):
    """Ticker σ_E de cada CNPJ: o de maior volume financeiro (close × volume) em precos.csv."""
    tk = pd.read_csv(os.path.join(W, 'tickers.csv'), dtype=str)
    P = pd.read_csv(os.path.join(W, 'precos.csv'), usecols=['ticker', 'close', 'volume'])
    P = P[(P.volume > 0) & (P.close > 0)]
    vf = (P.close * P.volume).groupby(P.ticker).sum()
    tk = tk[tk.ticker.isin(vf.index)].assign(vf=lambda d: d.ticker.map(vf))
    return sorted(tk.sort_values('vf', ascending=False).drop_duplicates('cnpj').ticker)

def main(W):
    pasta = os.path.join(W, 'fundamentus'); os.makedirs(pasta, exist_ok=True)
    rows = []
    try: tks = tickers_sigma(W)
    except Exception as e:
        print('fundamentus: sem lista de tickers (', e, ')'); tks = []
    for t in tks:
        try:
            h, origem = baixa(t, pasta)
            if h is None: continue
            rows.append(dict(ticker=t, **parse(h), cache=origem))
        except Exception as e: print(f'  fundamentus {t}: erro de leitura ({e})')
    D = pd.DataFrame(rows, columns=COLUNAS)
    D.to_csv(os.path.join(W, 'fundamentus.csv'), index=False)
    codigo = registra(D, len(tks))
    print('fundamentus:', len(D), 'de', len(tks), 'tickers sigma_E;', D.cache.value_counts().to_dict(), '| com Nro. Ações:', int(D.nro_acoes.gt(0).sum()))
    return codigo

if __name__ == '__main__':
    try: codigo = main(sys.argv[1])
    except Exception as e:
        print('fundamentus: falha geral (', e, ')'); fontes.registra('fundamentus', 'falha', mensagem=repr(e)); codigo = 2
    sys.exit(codigo)
