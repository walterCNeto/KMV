"""Ações em circulação segundo o yfinance, por ticker, e splits (grupamentos/desdobramentos) registrados.
Uso: python shares_yahoo.py <work_dir>  ->  work/shares_yahoo.csv (ticker, shares, fonte) e work/splits_yahoo.csv (ticker, data, fator; fator < 1 = grupamento)"""
import sys, os, pandas as pd, yfinance as yf
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fontes
W = sys.argv[1]
tk = sorted(set(pd.read_csv(os.path.join(W, 'tickers.csv'), dtype=str).ticker))

def um(t):
    try:
        y = yf.Ticker(t + '.SA')
        try:
            v = y.fast_info['shares']
            if v and v > 0: return t, float(v), 'fast_info.shares'
        except Exception: pass
        try:
            inf = y.info
            if inf.get('sharesOutstanding'): return t, float(inf['sharesOutstanding']), 'info.sharesOutstanding'
            if inf.get('marketCap') and inf.get('currentPrice'): return t, inf['marketCap'] / inf['currentPrice'], 'marketCap/preço'
        except Exception: pass
    except Exception: pass
    return t, float('nan'), 'sem dado'

def splits(t):
    try: return [(t, i.date().isoformat(), float(v)) for i, v in yf.Ticker(t + '.SA').splits.items() if v and v > 0]
    except Exception: return []

def chama():
    with ThreadPoolExecutor(16) as ex: res = list(ex.map(um, tk))
    D = pd.DataFrame(res, columns=['ticker', 'shares', 'fonte'])
    if D.shares.notna().mean() < 0.5: raise ValueError(f'só {D.shares.notna().mean():.0%} dos tickers com quantidade')
    with ThreadPoolExecutor(16) as ex: SP = [x for l in ex.map(splits, tk) for x in l]
    return D, pd.DataFrame(SP, columns=['ticker', 'data', 'fator'])

def reserva():
    a, b = fontes.le_ultimo('shares_yahoo.csv'), fontes.le_ultimo('splits_yahoo.csv')
    if a is not None and b is not None: return (a[0], b[0]), a[1]
    R = sorted(__import__('glob').glob(os.path.join(fontes.BASE, 'saida', 'historico', 'resultado_????-??-??.csv')))  # sem arquivo salvo: o resultado da última rodada
    if not R: return None
    x = pd.read_csv(R[-1]).dropna(subset=['ticker', 'shares_yahoo'])
    return (pd.DataFrame(dict(ticker=x.ticker, shares=x.shares_yahoo, fonte='última rodada')), pd.DataFrame(columns=['ticker', 'data', 'fator'])), pd.Timestamp(R[-1][-14:-4])

try: (D, SP), reg = fontes.busca('acoes_yahoo', chama, reserva)
except fontes.FonteDegradada as e: print('ERRO:', e); sys.exit(2)
if reg['status'] == 'ok': fontes.salva_ultimo('shares_yahoo.csv', D); fontes.salva_ultimo('splits_yahoo.csv', SP)
D.to_csv(os.path.join(W, 'shares_yahoo.csv'), index=False); SP.to_csv(os.path.join(W, 'splits_yahoo.csv'), index=False)
print('shares yahoo:', D.fonte.value_counts().to_dict(), '| splits:', len(SP), 'em', SP.ticker.nunique(), 'tickers')
