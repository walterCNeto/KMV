import os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import listagem as L

def test_empate_na_mesma_fca_e_deterministico():
    F = pd.DataFrame({'cnpj': ['1', '1'], 'ticker': ['GSHP3'] * 2, 'referencia': ['2025-05-31'] * 2, 'inicio': ['2007-07-01'] * 2, 'fim': ['2021-07-15', None]})
    a = L.intervalos(F).fim.iloc[0]; b = L.intervalos(F.iloc[::-1]).fim.iloc[0]
    assert a == b == pd.Timestamp('2026-05-31')      # vence o registro em aberto (referencia + 1 ano)
