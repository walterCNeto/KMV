"""Ações em circulação segundo o yfinance, por ticker, e splits (grupamentos/desdobramentos) registrados.
Uso: python shares_yahoo.py <work_dir>  ->  work/shares_yahoo.csv (ticker, shares, fonte) e work/splits_yahoo.csv (ticker, data, fator; fator < 1 = grupamento)"""
import sys, os, pandas as pd, yfinance as yf
from concurrent.futures import ThreadPoolExecutor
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

with ThreadPoolExecutor(16) as ex: res = list(ex.map(um, tk))
D = pd.DataFrame(res, columns=['ticker', 'shares', 'fonte']); D.to_csv(os.path.join(W, 'shares_yahoo.csv'), index=False)
print('shares yahoo:', D.fonte.value_counts().to_dict())
with ThreadPoolExecutor(16) as ex: SP = [x for l in ex.map(splits, tk) for x in l]
pd.DataFrame(SP, columns=['ticker', 'data', 'fator']).to_csv(os.path.join(W, 'splits_yahoo.csv'), index=False)
print('splits yahoo:', len(SP), 'em', len({x[0] for x in SP}), 'tickers')
