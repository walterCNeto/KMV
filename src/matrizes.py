"""Matrizes de PD por escore contábil: cruzam os escores (saida/historico/escores_<data>.csv e escores_painel.parquet) com a PD do Merton/KMV (corte atual) e com os
defaults observados (painel histórico). Saída: saida/historico/matrizes_<data-base>.csv, formato longo (escore, tipo_matriz, linha, coluna, metrica, valor, n_obs, aviso).
Default observado de um balanço = default da companhia (eventos_credito.csv, situacao = default, sem terceiro) nos 12 meses após o DT_RECEB do balanço.
Uso: python src/matrizes.py <base> <data-base AAAA-MM-DD>"""
import math, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import escores as es

N_MIN = 10  # faixas com menos observações ficam marcadas
JANELA_MESES = 12
FAIXAS_PD = [(0.0, 0.001, '< 0,1%'), (0.001, 0.01, '0,1–1%'), (0.01, 0.05, '1–5%'), (0.05, 0.20, '5–20%'), (0.20, np.inf, '> 20%')]
ORDEM_ZONAS = {'altman_z': ['distress', 'cinzenta', 'segura'], 'altman_zl': ['distress', 'cinzenta', 'segura'], 'altman_zll': ['distress', 'cinzenta', 'segura'],
               'altman_zem': ['distress', 'cinzenta', 'segura'], 'springate': ['insolvente', 'solvente'], 'zmijewski': ['insolvente', 'solvente'],
               'kanitz': ['insolvente', 'penumbra', 'solvente'], 'z_estab': ['< 0', '0–10', '10–30', '> 30']}
NAO_FIN = [k for k in es.SCORES if k != 'z_estab']
RISCO = {k: -1.0 for k in es.SCORES}; RISCO['zmijewski'] = 1.0; RISCO['z_estab_roa_trim'] = -1.0  # sinal que torna "maior = mais arriscado"
COLS = ['escore', 'tipo_matriz', 'linha', 'coluna', 'metrica', 'valor', 'n_obs', 'aviso']

def wilson(k, n, z=1.959964):
    """Intervalo de Wilson a 95% para uma proporção k/n; (nan, nan) se n = 0."""
    if n <= 0: return float('nan'), float('nan')
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)

def auc(y, risco):
    """AUC (Mann-Whitney, empates valem 1/2): probabilidade de um default ter risco maior que um não default. NaN se falta uma das classes. NaN no risco é descartado."""
    y = np.asarray(y, dtype=bool); r = np.asarray(risco, dtype=float); ok = np.isfinite(r); y, r = y[ok], r[ok]
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0: return float('nan')
    rk = pd.Series(r).rank().values
    return float((rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def defaults_eventos(path):
    """Defaults da base limpa: situacao = default e terceiro falso. DataFrame (cnpj, data)."""
    E = pd.read_csv(path, dtype=str)
    E = E[(E.situacao == 'default') & (E.terceiro != 'True')]
    return pd.DataFrame({'cnpj': E.cnpj, 'data': pd.to_datetime(E.data_entrega)}).drop_duplicates().reset_index(drop=True)

def default_em_12m(cnpjs, dt_receb, D, meses=JANELA_MESES):
    """Booleano por balanço: a companhia teve default em (dt_receb, dt_receb + 12 meses]."""
    X = pd.DataFrame({'cnpj': list(cnpjs), 'r': pd.to_datetime(list(dt_receb))}); X['i'] = range(len(X))
    X['fim'] = X.r + pd.DateOffset(months=meses)
    m = X.merge(D, on='cnpj'); m = m[(m.data > m.r) & (m.data <= m.fim)]
    out = np.zeros(len(X), dtype=bool); out[m.i.unique()] = True
    return out

class Longo:
    """Acumula as linhas do formato longo."""
    def __init__(self): self.L = []
    def add(self, escore, tipo, linha, coluna, metrica, valor, n_obs=None):
        v = float(valor) if valor is not None and not pd.isna(valor) else float('nan')
        self.L.append((escore, tipo, str(linha), str(coluna), metrica, v, n_obs, f'n<{N_MIN}' if n_obs is not None and n_obs < N_MIN else ''))
    def df(self): return pd.DataFrame(self.L, columns=COLS)

def _faixa(p):
    return next((n for lo, hi, n in FAIXAS_PD if lo <= p < hi), None) if pd.notna(p) else None

def matriz_corte_zona(L, C, score):
    """a) Corte atual, por zona: n, PD_RN e PD_RW (média, mediana, p25, p75) e DD mediano. `C`: corte com PD_RN, PD_RW, DD. Financeiras: só n."""
    zonas = ORDEM_ZONAS[score]; z = C[f'zona_{score}']
    for zn in zonas:
        g = C[z == zn]; n = len(g); L.add(score, 'a_corte_zona', zn, '', 'n', n, n)
        if score == 'z_estab': continue
        for col in ('PD_RN', 'PD_RW'):
            s = g[col].dropna()
            for nome, v in (('media', s.mean()), ('mediana', s.median()), ('p25', s.quantile(.25)), ('p75', s.quantile(.75))): L.add(score, 'a_corte_zona', zn, col, nome, v if len(s) else np.nan, n)
        L.add(score, 'a_corte_zona', zn, 'DD', 'mediana', g.DD.median() if g.DD.notna().any() else np.nan, n)

def matriz_concordancia(L, C, score):
    """b) Zona do escore × faixa de PD_RN (contagem e % na linha) e Spearman entre o escore e o DD."""
    A = C[C.PD_RN.notna()].copy(); A['faixa'] = A.PD_RN.map(_faixa)
    for zn in ORDEM_ZONAS[score]:
        g = A[A[f'zona_{score}'] == zn]; n = len(g)
        for _, _, f in FAIXAS_PD:
            k = int((g.faixa == f).sum()); L.add(score, 'b_concordancia', zn, f, 'n', k, n); L.add(score, 'b_concordancia', zn, f, 'pct_linha', k / n if n else np.nan, n)
    ok = A[[score, 'DD']].dropna()
    rho = spearmanr(ok[score], ok.DD)[0] if len(ok) >= 3 and ok[score].nunique() > 1 and ok.DD.nunique() > 1 else np.nan
    L.add(score, 'b_spearman', f'{score} × DD', '', 'rho', rho, len(ok)); L.add(score, 'b_spearman', f'{score} × DD', '', 'n', len(ok), len(ok))

def matriz_painel(L, P, score, y):
    """c) Painel: por zona, n de balanços, defaults em 12 meses, taxa observada e intervalo de Wilson a 95%. `y`: default em 12 meses por balanço (alinhado a P)."""
    zp = P[f'zona_{score}']; res = {}
    for zn in ORDEM_ZONAS[score] + ['Total']:
        m = zp.notna() if zn == 'Total' else (zp == zn); n = int(m.sum()); k = int(y[m.values].sum()); lo, hi = wilson(k, n); res[zn] = (n, k)
        for nome, v in (('n_balancos', n), ('n_defaults', k), ('taxa', k / n if n else np.nan), ('wilson_inf', lo), ('wilson_sup', hi)): L.add(score, 'c_painel_taxa', zn, '', nome, v, n)
    return res

def comparacao_PQ(L, score, C, res):
    """Compara a taxa observada por zona (P, painel) com a PD_RN média das companhias do corte atual na mesma zona (Q)."""
    for zn in ORDEM_ZONAS[score]:
        n, k = res.get(zn, (0, 0)); p = k / n if n else np.nan; g = C[C[f'zona_{score}'] == zn].PD_RN.dropna(); q = g.mean() if len(g) else np.nan
        L.add(score, 'c_comparacao_PQ', zn, '', 'taxa_observada_P', p, n); L.add(score, 'c_comparacao_PQ', zn, '', 'PD_RN_media_Q', q, len(g))
        L.add(score, 'c_comparacao_PQ', zn, '', 'razao_Q_sobre_P', q / p if p and p == p and q == q else np.nan, min(n, len(g)))

def auc_linhas(L, P, yp, C, yc):
    """d) AUC de cada escore no painel (default em 12 meses) e no corte atual (grupo de referência), com a PD_RN e a PD_RW no corte (mesma amostra de analisadas)."""
    for k in list(es.SCORES) + ['z_estab_roa_trim']:
        for onde, D, y in (('painel', P, yp), ('corte', C, yc)):
            if k not in D: continue
            fin = k.startswith('z_estab'); m = (D.financeira == fin).values & D[k].notna().values
            if onde == 'corte' and not fin: m &= D.PD_RN.notna().values  # mesma amostra de analisadas da PD
            yy = y[m]; a = auc(yy, RISCO[k] * D[k].values[m]); n1 = int(yy.sum())
            L.L.append((k, 'd_auc', onde, '', 'auc', a, int(m.sum()), f'defaults<{N_MIN}' if n1 < N_MIN else '')); L.add(k, 'd_auc', onde, '', 'n_defaults', n1, int(m.sum()))
    A = C[C.PD_RN.notna()]
    for col in ('PD_RN', 'PD_RW'):
        yy = yc[C.PD_RN.notna().values]; a = auc(yy, A[col].values)
        L.L.append((col, 'd_auc', 'corte', '', 'auc', a, len(A), f'defaults<{N_MIN}' if int(yy.sum()) < N_MIN else '')); L.add(col, 'd_auc', 'corte', '', 'n_defaults', int(yy.sum()), len(A))

def constroi(P, C, D, ref_corte, data_base, listada=None):
    """Monta o DataFrame longo. P: painel; C: corte com PD_RN, PD_RW e DD; D: defaults (cnpj, data); ref_corte: grupo de referência do corte (booleano alinhado a C);
    listada: booleano por balanço do painel (ações listadas na data); só balanços listados e com janela de 12 meses completa até a data-base entram."""
    P = P.copy(); db = pd.Timestamp(data_base)
    ok = (pd.to_datetime(P.dt_receb) <= db - pd.DateOffset(months=JANELA_MESES))
    if listada is not None: ok &= np.asarray(listada)
    P = P[ok].reset_index(drop=True); yp = default_em_12m(P.cnpj, P.dt_receb, D)
    L = Longo()
    for k in es.SCORES:
        fin = k == 'z_estab'; Ck = C[C.financeira == fin]; Pk = P[P.financeira == fin]; yk = yp[(P.financeira == fin).values]
        matriz_corte_zona(L, Ck, k)
        if not fin: matriz_concordancia(L, Ck, k)
        res = matriz_painel(L, Pk, k, yk)
        if not fin: comparacao_PQ(L, k, Ck, res)
    auc_linhas(L, P, yp, C, np.asarray(ref_corte, dtype=bool))
    return L.df()

def main(base, data_base):
    import conhecidos, listagem
    hist = os.path.join(base, 'saida', 'historico'); work = os.path.join(base, 'work'); raw = os.path.join(base, 'raw')
    P = pd.read_parquet(os.path.join(hist, 'escores_painel.parquet'))
    C = pd.read_csv(os.path.join(hist, f'escores_{data_base}.csv'), dtype={'cnpj': str})
    R = pd.read_csv(os.path.join(work, 'resultado.csv'), dtype={'cnpj': str}); R['raiz'] = R.ticker.fillna(R.tickers_fca.fillna('').str.split(',').str[0]).str[:4]
    A = R[R.status == 'analisada'].drop_duplicates('cnpj').set_index('cnpj')
    for c in ('PD_RN', 'PD_RW', 'DD'): C[c] = C.cnpj.map(A[c])
    ref = R.assign(ref=conhecidos.caso_conhecido(R, data_base)).drop_duplicates('cnpj').set_index('cnpj').ref
    ref_corte = C.cnpj.map(ref).fillna(False).astype(bool).values
    D = defaults_eventos(os.path.join(hist, 'eventos_credito.csv'))
    ano = pd.Timestamp(data_base).year
    I = listagem.intervalos(listagem.le_fca(raw, 2010, ano, ano - 1))
    cad = pd.read_csv(os.path.join(raw, 'cad_cia_aberta.csv'), sep=';', encoding='latin1', dtype=str).drop_duplicates('CNPJ_CIA', keep='last').set_index('CNPJ_CIA').DT_CANCEL
    listada = listagem.listada_em(P.cnpj, P.dt_receb, I, cad)
    M = constroi(P, C, D, ref_corte, data_base, listada)
    M.to_csv(os.path.join(hist, f'matrizes_{data_base}.csv'), index=False)
    print(f'matrizes: {len(M)} linhas; painel com ações listadas: {int(listada.sum())} de {len(P)} balanços; defaults na base: {len(D)}')
    return M

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
