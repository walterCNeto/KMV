"""Ações em circulação segundo o yfinance, por ticker. Uso: python shares_yahoo.py <work_dir>  ->  work/shares_yahoo.csv (ticker, shares, fonte)"""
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

with ThreadPoolExecutor(16) as ex: res = list(ex.map(um, tk))
D = pd.DataFrame(res, columns=['ticker', 'shares', 'fonte']); D.to_csv(os.path.join(W, 'shares_yahoo.csv'), index=False)
print('shares yahoo:', D.fonte.value_counts().to_dict())
