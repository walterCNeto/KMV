"""Tentativas do download do Yahoo e reserva pelo histórico (sem rede)."""
import datetime as dt, os, sys, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import precos_yahoo as py

HOJE = dt.date(2026, 12, 7)
def _df(tks, n=5):
    idx = pd.bdate_range(end='2026-12-04', periods=n, name='Date')
    cols = pd.MultiIndex.from_product([[t + '.SA' for t in tks], ['Close', 'Adj Close', 'Volume']])
    return pd.DataFrame(1.0, index=idx, columns=cols)

def test_retentativas_com_espera_crescente():
    chamadas, esperas = [], []
    def dl(lote, **kw):
        chamadas.append(lote); return _df(['AAAA3']) if len(chamadas) == 3 else pd.DataFrame()  # só a 3ª tentativa traz preço
    out, pend = py.baixa_lote(['AAAA3'], HOJE, {'AAAA3'}, (5, 15, 45), download=dl, dorme=esperas.append)
    assert len(chamadas) == 3 and esperas == [5, 15] and pend == [] and out[0].ticker.iloc[0] == 'AAAA3'

def test_sem_esperado_nao_espera():
    esperas = []
    out, pend = py.baixa_lote(['ZZZZ3'], HOJE, set(), (5, 15, 45), download=lambda l, **k: pd.DataFrame(), dorme=esperas.append)
    assert pend == ['ZZZZ3'] and esperas == []

def test_esgota_tres_tentativas_e_excecao():
    esperas = []
    def dl(lote, **kw): raise RuntimeError('timeout')
    out, pend = py.baixa_lote(['AAAA3'], HOJE, {'AAAA3'}, (5, 15, 45), download=dl, dorme=esperas.append)
    assert esperas == [5, 15, 45] and pend == ['AAAA3'] and out == []

def test_reserva_do_historico_limite_de_5_pregoes():
    L = [py.parse_lote(_df(['OKOK3'], 20), ['OKOK3.SA'])[0]]  # calendário baixado: 20 pregões até 04/12
    cal = sorted(L[0].date)
    h = lambda ate: pd.DataFrame(dict(ticker='X', date=[d for d in cal if d <= ate], close=1.0, adjclose=1.0, volume=1.0))
    HP = {'RECE3': h(cal[-6]), 'VELH3': h(cal[-7])}  # 5 e 6 pregões de defasagem
    out, rec = py.recupera_historico(['RECE3', 'VELH3', 'NADA3'], L, HP, 5)
    assert rec == ['RECE3']
