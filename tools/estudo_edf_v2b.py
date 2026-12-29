"""Estudo da EDF v2b: ponto de default operacional que mantém sempre as obrigações fiscais e trabalhistas, retira fornecedores e adiantamentos de clientes e, para quem tem sinal de
estresse (src/estresse.py), é o da versão atual. Só grava em work/edf_v2/. Precisa do painel de tools/estudo_edf_v2.py (DD atual e v2). Sem paralelismo.
    python tools/estudo_edf_v2b.py contas       passivos operacionais com a parte comercial, dos zips em raw/zips/  -> work/edf_v2/operacionais.parquet
    python tools/estudo_edf_v2b.py painel [n]   DD sem a parte comercial no painel trimestral, n companhias por lote (retomável)  -> work/edf_v2/painel_v2b/
    python tools/estudo_edf_v2b.py dia          o mesmo na data da última rodada  -> work/edf_v2/dia_v2b.parquet
    python tools/estudo_edf_v2b.py avalia       critérios (i) e (ii), razão PD_Q/EDF e significância da diferença de AUC  -> work/edf_v2/v2b_*.csv"""
import glob, os, sys, time
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(BASE, 'src')); sys.path.insert(0, os.path.join(BASE, 'tools'))
import avalia_edf_v2 as av, edf, estresse, estudo_edf_v2 as es, kmv_painel as kp, matrizes as mz, migracao as mg
from passivo_operacional import dp_sem_comercial

PASTA = os.path.join(es.DIR, 'painel_v2b'); DIA = os.path.join(es.DIR, 'dia_v2b.parquet'); EVENTOS = os.path.join(BASE, 'saida', 'historico', 'eventos_credito.csv')
VP = {'semcom_bruta': (dp_sem_comercial, 'bruta')}
VERSOES = {'atual': 'DD_atual_bruta', 'v2': 'DD_oper_bruta', 'v2b': 'DD_v2b'}

def contas():
    cache = os.path.join(es.DIR, 'contas')
    for f in glob.glob(os.path.join(cache, '*.parquet')):      # cache anterior à parte comercial: refaz
        if 'COM_PC' not in pd.read_parquet(f).columns: os.remove(f)
    es.contas()

def painel(lote=None):
    os.makedirs(PASTA, exist_ok=True); es._prepara()
    ctx = kp.carrega(BASE, kp.datas_trimestrais()); nome = lambda c: ''.join(ch for ch in c if ch.isdigit()) + '.parquet'
    pend = [c for c in ctx.cnpjs if not os.path.exists(os.path.join(PASTA, nome(c)))]; lote = lote or len(pend) or 1; t0 = time.time(); print(len(ctx.cnpjs), 'companhias,', len(pend), 'a calcular', flush=True)
    for i in range(0, len(pend), lote):
        for c in pend[i:i + lote]:
            df = kp.processa_empresa(ctx, c, variantes=VP); tmp = os.path.join(PASTA, nome(c)); df.to_parquet(tmp + '.tmp', index=False); os.replace(tmp + '.tmp', tmp)
        print(f'  {min(i + lote, len(pend))}/{len(pend)} ({time.time() - t0:.0f} s)', flush=True)

def dia():
    from provisao import painel_mensal as pm, pd as pdm
    es._prepara(); db = pd.Timestamp(pdm.ultima(os.path.join(BASE, 'saida', 'historico'), 'resultado_{}.csv')); ctx = pm.contexto([db])
    D = pd.concat([x for x in (kp.processa_empresa(ctx, c, variantes=VP) for c in ctx.cnpjs) if len(x)], ignore_index=True); D.to_parquet(DIA, index=False); print(db.date(), D.status.value_counts().to_dict())

def com_v2b(X, E, coeficientes=None):
    """Acrescenta os sinais de estresse (vistos em X.data, com X.PL e a EDF atual de X.DD_atual_bruta) e DD_v2b."""
    m = coeficientes or edf.carrega_calibragem()['modelos']['A']; e = edf.prob(m, pd.DataFrame(dict(DD=X.DD_atual_bruta.astype(float).values)))
    S = estresse.sinais(X.cnpj, X.data, X.PL, e, E); S.index = X.index; X = pd.concat([X, S], axis=1)
    X['DD_v2b'] = np.where(X.estresse, X.DD_atual_bruta, X.DD_semcom_bruta); return X

def auc_pesos(score, y, W):
    """AUC (empates valem 1/2) para cada linha de pesos de observação W (B × n): P(score do default > score do não default)."""
    u, i = np.unique(np.asarray(score, float), return_inverse=True); o = np.argsort(i, kind='stable'); ini = np.searchsorted(i[o], np.arange(len(u))); y = np.asarray(y, float)[o]; W = W[:, o]
    p, n = np.add.reduceat(W * y, ini, axis=1), np.add.reduceat(W * (1 - y), ini, axis=1); antes = np.cumsum(n, axis=1) - n
    return (p * (antes + 0.5 * n)).sum(axis=1) / (p.sum(axis=1) * n.sum(axis=1))

def bootstrap_auc(y, scores, cnpj, n_boot=av.N_BOOT, semente=av.SEMENTE, lote=200):
    """Diferença de AUC entre cada par de scores, com as mesmas companhias sorteadas: observada, IC95 (percentil) e p bilateral (2 × a menor cauda em torno de zero)."""
    c = pd.factorize(np.asarray(cnpj))[0]; m = c.max() + 1; rng = np.random.default_rng(semente); A = {k: [] for k in scores}
    for a in range(0, n_boot, lote):
        W = rng.multinomial(m, np.full(m, 1 / m), size=min(lote, n_boot - a)).astype(float)[:, c]
        for k, s in scores.items(): A[k].append(auc_pesos(s, y, W))
    A = {k: np.concatenate(v) for k, v in A.items()}; um = np.ones((1, len(c))); obs = {k: auc_pesos(s, y, um)[0] for k, s in scores.items()}; L = []; K = list(scores)
    for j, a in enumerate(K):
        for b in K[j + 1:]:
            d = A[b] - A[a]; d = d[np.isfinite(d)]; p = min(1.0, 2 * min((1 + (d <= 0).sum()) / (1 + len(d)), (1 + (d >= 0).sum()) / (1 + len(d))))
            L.append(dict(de=a, para=b, auc_de=obs[a], auc_para=obs[b], dif=obs[b] - obs[a], inf=np.percentile(d, 2.5), sup=np.percentile(d, 97.5), p=p, n_boot=len(d)))
    return pd.DataFrame(L)

def avalia():
    A, _, _ = av.amostra()
    N = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(PASTA, '*.parquet'))], ignore_index=True); N['data'] = pd.to_datetime(N.data)
    A = A.merge(N[['cnpj', 'data', 'DD', 'DD_semcom_bruta']].rename(columns={'DD': 'DD_conf'}), on=['cnpj', 'data'], how='left', validate='one_to_one')
    assert np.allclose(A.DD_conf, A.DD_atual_bruta, atol=1e-6, equal_nan=False), 'a DD atual do painel novo difere da do estudo anterior'
    sem = int(A.DD_semcom_bruta.isna().sum()); A = A[A.DD_semcom_bruta.notna()].reset_index(drop=True); E = estresse.eventos(EVENTOS); A = com_v2b(A, E)
    corte = pd.Timestamp(edf.CORTE_TREINO); tr = A[A.data + pd.DateOffset(months=12) <= corte]; te = A[A.data > corte].reset_index(drop=True); y = te.y.values
    print(f'amostra {len(A)} (sem DD nova: {sem}); treino {len(tr)} ({int(tr.y.sum())}), teste {len(te)} ({int(y.sum())}, {te.cnpj[y == 1].nunique()} cias)')
    print('teste: fração com sinal', {k: round(float(te[k].mean()), 3) for k in (*estresse.MOTIVOS, 'estresse')}, '| defaults com sinal', int(te.y[te.estresse].sum()))
    Di = pd.read_parquet(os.path.join(es.DIR, 'dia.parquet')); Di = Di[Di.status == 'analisada']; Di = Di.merge(pd.read_parquet(DIA)[['cnpj', 'DD_semcom_bruta']], on='cnpj', how='left')
    Di['DD_atual_bruta'] = Di.DD; Di['data'] = pd.to_datetime(Di.data); Di = com_v2b(Di.reset_index(drop=True), E)
    from provisao import pd as pdm; Di['c'] = pdm.cnpj14(Di.cnpj).values; Di = Di.drop_duplicates('c').set_index('c'); Q, _ = av.pd_q()
    R, G, Z, P = [], [], [], {}
    for v, col in VERSOES.items():
        for m in av.MAPAS:
            f = av.mapa(m, tr[col].values, tr.y.values, tr.cnpj.values); p = f(te[col].values); g = av.por_grau(y, p, te.cnpj); r = g[g.ok.notna()]
            full = av.mapa(m, A[col].values, A.y.values, A.cnpj.values); T = av.razoes(Q, pd.Series(full(Di[col].values), index=Di.index).where(Di[col].notna()))
            R.append(dict(versao=v, mapa=m, auc=mz.auc(y == 1, p), brier=edf.brier(y, p), edf_media=p.mean(), taxa=y.mean(), graus_ok=f'{int(r.ok.astype(bool).sum())}/{len(r)}', c2=bool(r.ok.astype(bool).all()),
                          **{f'r_{x}': T.razao[x] for x in av.GRAUS})); G.append(g.assign(versao=v, mapa=m)); Z.append(T.reset_index(names='grau').assign(versao=v, mapa=m))
            if m == 'atual': P[v] = p
    R = pd.DataFrame(R); ref = R[(R.versao == 'atual') & (R.mapa == 'atual')].auc.iloc[0]; R['c1'] = R.auc >= ref - av.FOLGA_AUC; R['aceita'] = R.c1 & R.c2
    S = bootstrap_auc(y, P, te.cnpj)
    for n, x in (('resumo', R), ('graus', pd.concat(G)), ('razoes', pd.concat(Z)), ('auc', S)): x.to_csv(os.path.join(es.DIR, f'v2b_{n}.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); print(R.round(3).to_string(index=False)); print(S.round(3).to_string(index=False))
    g = pd.concat(G); print(g[g.mapa == 'atual'][['versao', 'grau', 'n', 'defaults', 'edf_media', 'taxa', 'inf', 'sup', 'ok']].round(4).to_string(index=False))

if __name__ == '__main__': {'contas': contas, 'painel': lambda: painel(int(sys.argv[2]) if len(sys.argv) > 2 else None), 'dia': dia, 'avalia': avalia}[sys.argv[1]]()
