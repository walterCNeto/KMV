"""Observações MENSAIS de DD para a persistência do SICR: o painel do KMV é trimestral, e estes pontos são calculados com o mesmo método (kmv_painel.processa_empresa) nas datas
data-base − k meses (k = 1..MESES), completando os preços do painel com os da rodada diária (work/precos.csv, work/ibov.csv). Grava saida/historico/kmv_mensal.parquet (cnpj, data, DD),
acumulando as datas já calculadas; a EDF sai do DD na leitura, com a calibragem vigente. Precisa de raw/ e work/ (só na máquina que roda o KMV). Confere a data-base contra a rodada.

Uso (depois de cada rodada): python src/provisao/painel_mensal.py"""
import os, sys
import numpy as np, pandas as pd

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); BASE = os.path.dirname(SRC)
if SRC not in sys.path: sys.path.insert(0, SRC)
import kmv_painel as kp, edf as edf_mod
from provisao import pd as pdm

MESES = 5            # observações anteriores à data-base (cobre sicr_persistencia_meses até MESES + 1)
ARQUIVO = os.path.join(BASE, 'saida', 'historico', pdm.ARQUIVO_MENSAL)

def contexto(datas):
    """Contexto do painel com preços e Ibovespa estendidos pelos da rodada diária."""
    ctx = kp.carrega(BASE, list(datas))
    D = pd.read_csv(os.path.join(BASE, 'work', 'precos.csv'), parse_dates=['date']); D['split'] = 0.0
    ex = {t: g.set_index('date')[['close', 'volume', 'split']] for t, g in D.groupby('ticker')}
    for t, p in list(ctx.PX.items()):
        if t in ex: ctx.PX[t] = pd.concat([p, ex[t][ex[t].index > p.index.max()]])
    ib = pd.read_csv(os.path.join(BASE, 'work', 'ibov.csv'), parse_dates=['date']).set_index('date').close
    ctx.IB = pd.concat([ctx.IB, ib[ib.index > ctx.IB.index.max()]]).sort_index()
    return ctx

def main():
    B = pdm.carrega_base(os.path.join(BASE, 'saida', 'historico')); db = pd.Timestamp(B.data)
    datas = sorted(db - pd.DateOffset(months=k) for k in range(1, MESES + 1)); ctx = contexto(datas + [db])
    nomes = {pdm.cnpj14([c]).iloc[0]: c for c in ctx.B}; L = []
    for c in sorted(nomes):
        if nomes[c] not in ctx.I: continue
        try: o = kp.processa_empresa(ctx, nomes[c])
        except Exception as ex: print(f'AVISO: {c}: {repr(ex)[:80]}'); continue
        if len(o) and "DD" in o: L += [(c, r.data, float(r.DD)) for r in o[(o.status == 'analisada') & o.DD.notna()].itertuples()]
    X = pd.DataFrame(L, columns=['cnpj', 'data', 'DD'])
    hoje = X[X.data == db].copy(); cal = edf_mod.carrega_calibragem()
    r = B.edf.reindex(hoje.cnpj).values / edf_mod.prob(cal['modelos']['A'], pd.DataFrame(dict(DD=hoje.DD.values, zem=np.nan))); r = pd.Series(r).dropna()
    print(f'conferência na data-base {B.data}: {len(r)} companhias, razão EDF da rodada / ponto mensal: mediana {r.median():.3f}, p25 {r.quantile(.25):.3f}, p75 {r.quantile(.75):.3f}')
    if not (len(r) > 100 and abs(r.median() - 1) < 0.02 and r.quantile(.25) > 0.95 and r.quantile(.75) < 1.05): raise SystemExit('ERRO: o método mensal não reproduz a rodada; arquivo não gravado')
    X = X[X.data < db]
    if os.path.exists(ARQUIVO):
        A = pd.read_parquet(ARQUIVO); X = pd.concat([A[~A.data.isin(X.data.unique())], X], ignore_index=True)
    X = X.sort_values(['data', 'cnpj']).reset_index(drop=True); X.to_parquet(ARQUIVO, index=False)
    print(f'{ARQUIVO}: {len(X)} linhas, datas {[str(d.date()) for d in sorted(X.data.unique())]}')

if __name__ == '__main__':
    main()
