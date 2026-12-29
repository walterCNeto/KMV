"""Existe mapa logístico que atenda à calibragem por grau (ii, na versão com Wilson 95%) e à razão PD_Q/EDF (o antigo critério iii) ao mesmo tempo? Grade fina de (a, b), b < 0, avaliada no próprio teste (limite otimista: escolhe olhando o
resultado), para as seis variantes de DD. Grava work/edf_v2/limite.csv. Uso: python tools/limite_edf_v2.py"""
import os
import numpy as np, pandas as pd
import avalia_edf_v2 as a
import edf, matrizes as mz, migracao as mg
from provisao import pd as pdm

def main():
    A, _, _ = a.amostra(); te = A[A.data > pd.Timestamp(edf.CORTE_TREINO)]; Q, _ = a.pd_q(); y = te.y.values; k = len(a.GRAUS); cortes = mg.carrega_escala().edf_min.values
    D = pd.read_parquet(os.path.join(a.DIR, 'dia.parquet')); D = D[D.status == 'analisada']; D['c'] = pdm.cnpj14(D.cnpj).values; D['DD_atual_bruta'] = D.DD; D = D.drop_duplicates('c').set_index('c')
    grau = lambda p: np.searchsorted(cortes, p, side='right') - 1; L = []
    for v in a.VARIANTES:
        d = edf.wins_dd(te[f'DD_{v}'].values); x = Q.assign(d=Q.cnpj.map(D[f'DD_{v}'])).dropna(subset=['d']); q, dq = x.q.values, edf.wins_dd(x.d.values)
        for c0 in np.arange(-7, 0.001, 0.05):
            for b in np.arange(-1.2, -0.019, 0.02):
                p = np.maximum(edf._expit(c0 + b * d), edf.EDF_PISO); g = grau(p); n = np.bincount(g, minlength=k); s = np.bincount(g, y, k); m = np.bincount(g, p, k); falha = 0
                for i in np.flatnonzero(n >= a.N_GRAU): lo, hi = mz.wilson(s[i], n[i]); falha += not lo <= m[i] / n[i] <= hi
                e = np.maximum(edf._expit(c0 + b * dq), edf.EDF_PISO); ge = grau(e); r = {i: np.median(q[ge == i] / e[ge == i]) for i in range(k) if (ge == i).sum() >= a.N_PAPEIS}
                f = np.exp(-6 * np.polyfit(list(r), np.log(list(r.values())), 1)[0]) if len(r) >= 3 else np.nan
                L.append((v, c0, b, falha, int((n >= a.N_GRAU).sum()), min(r.values()), len(r), f, p.mean() / y.mean()))
    R = pd.DataFrame(L, columns=['variante', 'a', 'b', 'graus_fora_ii', 'graus_teste', 'razao_min', 'graus_razao', 'fator_g1_g7', 'nivel']); R.to_csv(os.path.join(a.DIR, 'limite.csv'), index=False)
    for v, g in R.groupby('variante', sort=False):
        ii, r1 = g.graus_fora_ii == 0, g.razao_min >= 1; iii = r1 & g.fator_g1_g7.between(1 / a.TENDENCIA, a.TENDENCIA); n = g[r1]
        print(f'{v:14} mapas {len(g)} | (ii) {ii.sum()} | razão>=1 {r1.sum()} | (iii) {iii.sum()} | (ii)+razão>=1 {(ii & r1).sum()} | (ii)+(iii) {(ii & iii).sum()} | com (ii): maior razão mínima {g.razao_min[ii].max():.3f} | com razão>=1: menos graus fora de (ii) {n.graus_fora_ii.min()}, EDF média/taxa entre {n.nivel.min():.3f} e {n.nivel.max():.3f}')
        if (ii & r1).any(): print(g[ii & r1].round(3).to_string())
main()
