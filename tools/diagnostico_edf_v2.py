"""Item 1 do estudo da EDF v2: mudança mediana de DD e EDF (mapa DD→EDF vigente fixo) de cada variante contra a atual, na última rodada, por setor e por grau atual. Grava work/edf_v2/diagnostico_*.csv.
Uso: python tools/diagnostico_edf_v2.py"""
import os, sys
import numpy as np, pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(BASE, 'src'), os.path.join(BASE, 'tools')]
import edf, migracao as mg
from estudo_edf_v2 import DIR, VARIANTES
from provisao import pd as pdm

def tabela(X, por):
    """Medianas pareadas por companhia: DD e EDF atuais, e por variante ΔDD e EDF_variante/EDF_atual."""
    g = X.groupby(por); T = pd.DataFrame(dict(n=g.size(), DD=g.DD_atual_bruta.median(), EDF_pct=100 * g.EDF_atual_bruta.median()))
    for v in VARIANTES:
        if v == 'atual_bruta': continue
        T[f'dDD_{v}'] = g[f'dDD_{v}'].median(); T[f'dEDF_pp_{v}'] = 100 * g[f'dEDF_{v}'].median()
    return T

def main():
    H = os.path.join(BASE, 'saida', 'historico'); D = pd.read_parquet(os.path.join(DIR, 'dia.parquet')); D = D[D.status == 'analisada'].copy(); d = pdm.ultima(H, 'resultado_{}.csv')
    R = pd.read_csv(os.path.join(H, f'resultado_{d}.csv'), dtype={'cnpj': str}).drop_duplicates('cnpj').set_index('cnpj'); D['setor'] = D.cnpj.map(R.setor).fillna('sem setor'); D['DD_atual_bruta'] = D.DD
    for v in VARIANTES: D[f'EDF_{v}'] = edf.prob(edf.carrega_calibragem()['modelos']['A'], D.rename(columns={'DD': '_'}).rename(columns={f'DD_{v}': 'DD'}))
    for v in VARIANTES: D[f'dDD_{v}'] = D[f'DD_{v}'] - D.DD_atual_bruta; D[f'dEDF_{v}'] = D[f'EDF_{v}'] - D.EDF_atual_bruta
    D['grau'] = mg.edf_para_grau(D.EDF_atual_bruta.values); D['total'] = 'todas'
    for n in ('total', 'grau', 'setor'):
        T = tabela(D, n); T.to_csv(os.path.join(DIR, f'diagnostico_{n}.csv')); print(f'\n{n} ({d})'); print((T[T.n >= 5] if n == 'setor' else T).round(3).to_string())
if __name__ == '__main__': pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); main()
