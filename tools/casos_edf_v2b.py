"""Casos e efeito da v2b na última rodada: lê três resultado.csv da mesma data (atual, v2, v2b) e grava work/edf_v2/v2b_{casos,dia}.csv. Os casos são os 10 maiores movimentos da v2 e a Mateus.
Uso: python tools/casos_edf_v2b.py <resultado_atual.csv> <resultado_v2.csv> <resultado_v2b.csv>"""
import os, sys
import numpy as np, pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(BASE, 'src'))
import migracao as mg

CASOS = ('CTAX3', 'SNSY5', 'HETA4', 'NEXP3', 'IFCM3', 'FASA3', 'FHER3', 'WEST3', 'BDLL4', 'PMAM3', 'GMAT3'); DIR = os.path.join(BASE, 'work', 'edf_v2')

def main(*arquivos):
    R = [pd.read_csv(f, dtype={'cnpj': str}) for f in arquivos]; R = [x[x.status == 'analisada'].set_index('cnpj') for x in R]; A, V, B = R
    X = A[['ticker', 'empresa']].copy(); X['sinal'] = B.sinal_estresse.reindex(X.index).fillna('')
    for n, r in zip(('atual', 'v2', 'v2b'), R):
        r = r.reindex(X.index); X[f'dp_bi_{n}'] = r.DP / 1e9; X[f'dd_{n}'] = r.DD; X[f'edf_pct_{n}'] = 100 * r.EDF; X[f'grau_{n}'] = mg.edf_para_grau(r.EDF.values)
    X.to_csv(os.path.join(DIR, 'v2b_dia.csv')); C = X.set_index('ticker').loc[list(CASOS)]; C.to_csv(os.path.join(DIR, 'v2b_casos.csv'))
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); print(C.drop(columns='empresa').round(3).to_string())
    ordem = list(mg.carrega_escala().grau)
    for n in ('atual', 'v2', 'v2b'):
        d = X[f'grau_{n}'].map(ordem.index) - X.grau_atual.map(ordem.index)
        print(n, f'EDF mediana {X[f"edf_pct_{n}"].median():.3f}% | mudam de grau {int((d != 0).sum())} (melhoram {int((d < 0).sum())}, pioram {int((d > 0).sum())})', X[f'grau_{n}'].value_counts().reindex(ordem).tolist())
    s = X.sinal != ''; print('com sinal:', int(s.sum()), 'de', len(X), {m: int(X.sinal.str.contains(m).sum()) for m in ('evento', 'pl_negativo', 'g7')})

if __name__ == '__main__': main(*sys.argv[1:4])
