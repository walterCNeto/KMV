"""Avaliação das variantes da EDF v2 (tools/estudo_edf_v2.py): seis DD × três mapas (atual, logístico reestimado, isotônico), fora da amostra por tempo, contra os três critérios de aceite. Só leitura de
saida/historico; grava work/edf_v2/avaliacao_*.csv. Uso: python tools/avalia_edf_v2.py
Critérios de aceite: (i) AUC fora da amostra >= AUC da vigente − 0,010; (ii) em todo grau com N_GRAU observações ou mais no teste, EDF média dentro do intervalo de 95% da taxa observada, por bootstrap
em blocos por companhia (N_BOOT reamostragens). Grau sem default no teste: o bootstrap degenera em [0; 0] e vale o Wilson. Entre as aprovadas, a de maior AUC; a até EMPATE_AUC dela, a de menor mudança
mediana absoluta da EDF na última rodada. Monitoramento, sem reprovar: razão mediana PD_Q/EDF por grau (debêntures fora do piso). Ela foi o critério (iii) da primeira avaliação (razão >= 1 em todo grau
com N_PAPEIS papéis e fator G1/G7 até TENDENCIA) e foi rebaixada porque contradiz (ii): nos graus ruins a taxa de default observada já supera a PD_Q (tools/limite_edf_v2.py)."""
import json, glob, os, sys
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(BASE, 'src')); sys.path.insert(0, os.path.join(BASE, 'tools'))
import edf, kmv_painel as kp, matrizes as mz, migracao as mg
from estudo_edf_v2 import DIR, PASTA, VARIANTES

HIST = os.path.join(BASE, 'saida', 'historico')
MAPAS = ('atual', 'logit', 'iso'); N_GRAU, N_PAPEIS, TENDENCIA, FOLGA_AUC = 100, 10, 2.0, 0.010; N_BOOT, SEMENTE, EMPATE_AUC = 2000, 2026, 0.005
ANOS_WF = range(2016, 2026)      # janela expansível: treina com rótulos fechados até o fim do ano anterior e testa no ano
GRAUS = list(mg.carrega_escala().grau)

def amostra():
    """Painel com default em 12 meses (mesma regra do run_painel.py), só com DD nas seis variantes. Colunas DD_<variante>, y, cnpj, data."""
    P = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(PASTA, '*.parquet'))], ignore_index=True)
    f = os.path.join(HIST, 'eventos_credito.csv'); base = max(os.path.basename(x)[10:20] for x in glob.glob(os.path.join(HIST, 'resultado_????-??-??.csv')))
    P, _ = kp.monta_amostra(P, mz.defaults_eventos(f), kp.episodios_abertos(f), base); P['DD_atual_bruta'] = P.DD; P['data'] = pd.to_datetime(P.data)
    P = P[(P.status == 'analisada') & P.default_12m.notna()]; c = [f'DD_{v}' for v in VARIANTES]; tot = P[c].notna().sum()
    A = P[P[c].notna().all(axis=1)].copy(); A['y'] = A.default_12m.astype(float); return A, tot, P

def mapa(nome, dd, y, cnpj):
    """Função DD -> EDF estimada em (dd, y); 'atual' ignora a amostra (coeficientes vigentes, estimados na amostra toda: no teste, favorece a vigente)."""
    if nome == 'iso':
        x, t = edf.isotonica(edf.wins_dd(dd), y); return lambda d: np.maximum(t[np.clip(np.searchsorted(x, edf.wins_dd(d), side='right') - 1, 0, len(x) - 1)], edf.EDF_PISO)
    m = edf.carrega_calibragem()['modelos']['A'] if nome == 'atual' else edf.ajusta(pd.DataFrame(dict(DD=dd, y=y, cnpj=cnpj)), 'A'); return lambda d: edf.prob(m, pd.DataFrame(dict(DD=np.asarray(d, float))))

def ic_blocos(y, g, cnpj, n_boot=N_BOOT, semente=SEMENTE):
    """{grau: (inf, sup)} de 95% da taxa de default por bootstrap de companhias inteiras (percentil); reamostragens sem observação no grau ficam de fora."""
    c = pd.factorize(np.asarray(cnpj))[0]; m = c.max() + 1; pesos = np.random.default_rng(semente).multinomial(m, np.full(m, 1 / m), size=n_boot).astype(float); out = {}
    for x in pd.unique(np.asarray(g)):
        k = np.asarray(g) == x; n, d = pesos @ np.bincount(c[k], minlength=m), pesos @ np.bincount(c[k], np.asarray(y, float)[k], m); out[x] = tuple(np.percentile(d[n > 0] / n[n > 0], [2.5, 97.5]))
    return out

def por_grau(y, p, cnpj):
    X = pd.DataFrame(dict(y=np.asarray(y), p=p, c=np.asarray(cnpj), g=mg.edf_para_grau(p))); L = []; B = ic_blocos(X.y, X.g, X.c)
    for g in GRAUS:
        x = X[X.g == g]; n, k = len(x), int(x.y.sum()); wi, ws = mz.wilson(k, n); lo, hi = B[g] if k else (wi, ws); m = float(x.p.mean()) if n else np.nan
        L.append(dict(grau=g, n=n, defaults=k, cias_default=x.c[x.y == 1].nunique(), edf_media=m, taxa=k / n if n else np.nan, inf=lo, sup=hi, wilson_inf=wi, wilson_sup=ws, ok=bool(lo <= m <= hi) if n >= N_GRAU else None))
    return pd.DataFrame(L)

def pd_q():
    """Debêntures com PD_Q observada no mercado na última rodada, sem as do piso: (papel, cnpj do KMV em 14 dígitos, pd_q). ℓ, prêmio e LGD da calibragem de spread vigente (mantidos fixos entre as variantes)."""
    from alertas import sinais; from aplicacoes import pd_implicita as pdi
    B = sinais.carrega_base(HIST); P = B.papeis; R = pdi.por_papel(P, B.cal, B.cal.get('porte'), B.premios, B.intervalos, B.qp, B.subs)
    ok = R.pd_12m.notna() & ~R.pd_flags.fillna('').str.contains('piso') & (P.tipo == 'debênture') & (P.cnpj_kmv.fillna('') != '')
    return pd.DataFrame(dict(papel=P.papel[ok], cnpj=P.cnpj_kmv[ok], q=R.pd_12m[ok])), B

def razoes(Q, E):
    """Razão mediana PD_Q/EDF por grau. E: Série EDF por cnpj de 14 dígitos."""
    x = Q.assign(e=Q.cnpj.map(E)).dropna(subset=['e']); x['g'] = mg.edf_para_grau(x.e.values); x['r'] = x.q / x.e; g = x.groupby('g')
    return pd.DataFrame(dict(razao=g.r.median(), papeis=g.size(), emissores=g.cnpj.nunique())).reindex(GRAUS)

def tendencia(T):
    """Fator entre G1 e G7 do ajuste log-linear (MQO nos graus com amostra)."""
    x = T[T.papeis >= N_PAPEIS]
    return float(np.exp(-6 * np.polyfit([GRAUS.index(g) for g in x.index], np.log(x.razao.values), 1)[0])) if len(x) >= 3 else np.nan

def escolhe(R):
    """Índice da campeã entre as aceitas (None se não há): maior AUC; em empate até EMPATE_AUC, a menor mudança mediana absoluta da EDF."""
    x = R[R.aceita]; return None if x.empty else x[x.auc >= x.auc.max() - EMPATE_AUC].mud_abs_pp.idxmin()

def main():
    A, tot, _ = amostra(); from provisao import pd as pdm
    print('linhas com DD por variante:', tot.to_dict(), '| amostra comum:', len(A), 'defaults', int(A.y.sum()), 'cias', A.cnpj[A.y == 1].nunique())
    corte = pd.Timestamp(edf.CORTE_TREINO); tr = A[A.data + pd.DateOffset(months=12) <= corte]; te = A[A.data > corte]; print(f'treino {len(tr)} ({int(tr.y.sum())}), teste {len(te)} ({int(te.y.sum())}, {te.cnpj[te.y == 1].nunique()} cias)')
    D = pd.read_parquet(os.path.join(DIR, 'dia.parquet')); D = D[D.status == 'analisada']; D['c'] = pdm.cnpj14(D.cnpj).values; D['DD_atual_bruta'] = D.DD; D = D.drop_duplicates('c').set_index('c'); Q, B0 = pd_q(); E0 = pd.Series(mapa('atual', None, None, None)(D.DD.values), index=D.index)
    R, G, Z, DEC = [], [], [], []; y = te.y.values
    for v in VARIANTES:
        col = f'DD_{v}'
        for m in MAPAS:
            f = mapa(m, tr[col].values, tr.y.values, tr.cnpj.values); p = f(te[col].values); g = por_grau(y, p, te.cnpj); r = g[g.ok.notna()]
            wf = [(b.y.values, mapa(m, a[col].values, a.y.values, a.cnpj.values)(b[col].values)) for ano in ANOS_WF for a, b in [(A[A.data + pd.DateOffset(months=12) <= pd.Timestamp(ano - 1, 12, 31)], A[A.data.dt.year == ano])] if len(b)]
            yw, pw = np.concatenate([a for a, _ in wf]), np.concatenate([b for _, b in wf])
            full = mapa(m, A[col].values, A.y.values, A.cnpj.values); E = pd.Series(full(D[col].values), index=D.index).where(D[col].notna()); T = razoes(Q, E); s = T[T.papeis >= N_PAPEIS]; t = tendencia(T)
            dec = edf.decis(y, p); dec['ok'] = (dec.wilson_inf <= dec.EDF_media) & (dec.EDF_media <= dec.wilson_sup)
            R.append(dict(variante=v, mapa=m, auc=mz.auc(y == 1, p), brier=edf.brier(y, p), edf_media=p.mean(), taxa=y.mean(), auc_wf=mz.auc(yw == 1, pw), brier_wf=edf.brier(yw, pw), decis_ok=int(dec.ok.sum()), graus_ok=f'{int(r.ok.astype(bool).sum())}/{len(r)}',
                          c2=bool(r.ok.astype(bool).all()), **{f'r_{x}': T.razao[x] for x in GRAUS}, min_razao=s.razao.min(), fator_g1_g7=t, mud_pp=100 * (E - E0).median(), mud_abs_pp=100 * (E - E0).abs().median()))
            k = dict(variante=v, mapa=m); G.append(g.assign(**k)); Z.append(T.reset_index(names='grau').assign(**k)); DEC.append(dec.assign(**k))
    R = pd.DataFrame(R); ref = R[(R.variante == 'atual_bruta') & (R.mapa == 'logit')].auc.iloc[0]; R['c1'] = R.auc >= ref - FOLGA_AUC; R['aceita'] = R.c1 & R.c2; ch = escolhe(R); R['campea'] = R.index == ch
    for n, x in (('resumo', R), ('graus', pd.concat(G)), ('razoes', pd.concat(Z)), ('decis', pd.concat(DEC))): x.to_csv(os.path.join(DIR, f'avaliacao_{n}.csv'), index=False)
    gq = Q.q.groupby(mg.edf_para_grau(Q.cnpj.map(B0.edf).values)).median(); esc = mg.carrega_escala().set_index('grau')      # números do relatório (relatorio/tabelas.py)
    json.dump(dict(data=B0.data, n_treino=len(tr), defaults_treino=int(tr.y.sum()), n_teste=len(te), defaults_teste=int(te.y.sum()), cias_default_teste=int(te.cnpj[te.y == 1].nunique()),
                   pd_q_pior_pct=100 * float(gq[GRAUS[-1]]), taxa_pior_pct=100 * float(esc.pd_grau[GRAUS[-1]])), open(os.path.join(DIR, 'avaliacao_amostra.json'), 'w'), indent=1)
    pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40); print(R.round(3).to_string(index=False)); return R

if __name__ == '__main__': main()
