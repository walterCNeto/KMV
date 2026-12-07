"""Download de preços do Yahoo com tentativas e reserva pelo histórico (usado por run_all.py)."""
import datetime as dt, glob, os, time, pandas as pd, yfinance as yf

def historico_precos(hist):
    """Preços do histórico (precos_*.parquet): ticker -> DataFrame da rodada mais recente que o contém."""
    H = {}
    for f in sorted(glob.glob(os.path.join(hist, 'precos_*.parquet')), reverse=True):
        for t, g in pd.read_parquet(f).groupby('ticker'): H.setdefault(t, g)
    return H

def parse_lote(d, lote):
    """DataFrames por ticker (sem .SA) dos que vieram com preço em d."""
    out = []
    if d is None or d.empty: return out
    for x in lote:
        if x not in d.columns.get_level_values(0): continue
        q = d[x].dropna(subset=['Close']).reset_index()
        if q.empty: continue
        out.append(pd.DataFrame(dict(ticker=x[:-3], date=q['Date'].dt.date, close=q['Close'], adjclose=q['Adj Close'], volume=q['Volume'])))
    return out

def baixa_lote(tickers, hoje, esperados, esperas, download=yf.download, dorme=time.sleep):
    """Baixa um lote; os tickers sem preço são pedidos de novo (espera crescente `esperas`) enquanto algum deles estiver em `esperados`.
    Retorna (DataFrames, tickers ainda sem preço)."""
    out, pend = [], list(tickers)
    for tent in range(len(esperas) + 1):
        if tent:
            print(f'  {len(pend)} ticker(s) sem preço; nova tentativa {tent}/{len(esperas)} em {esperas[tent - 1]} s'); dorme(esperas[tent - 1])
        lote = [x + '.SA' for x in pend]
        try: d = download(lote, start=hoje - dt.timedelta(days=430), end=hoje, auto_adjust=False, group_by='ticker', progress=False, threads=True)
        except Exception as ex: print('  erro no download:', repr(ex)[:120]); d = None
        novos = parse_lote(d, lote); out += novos
        ok = {n.ticker.iloc[0] for n in novos}; pend = [t for t in pend if t not in ok]
        if not pend or not (set(pend) & set(esperados)): break
    return out, pend

def baixa_precos(tickers, hoje, esperados, esperas, **kw):
    out, falhas = [], []
    for i in range(0, len(tickers), 50):
        o, p = baixa_lote(tickers[i:i + 50], hoje, esperados, esperas, **kw); out += o; falhas += p
        print(f'preços {min(i + 50, len(tickers))}/{len(tickers)}')
    return out, falhas

def recupera_historico(sem_preco, L, HP, max_defasagem):
    """Para cada ticker sem preço, usa o histórico se o último pregão dele tiver <= max_defasagem pregões de defasagem (calendário = datas baixadas em L)."""
    cal = sorted({d for x in L for d in x.date}); out, rec = [], []
    for t in sem_preco:
        g = HP.get(t)
        if g is None or not cal: continue
        if sum(1 for d in cal if d > max(g.date)) <= max_defasagem: out.append(g); rec.append(t)
    return out, rec
