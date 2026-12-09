"""Calibragem DD→EDF: mapeamento empírico da distância até o default (DD) do Merton/KMV para a frequência de default observada em 12 meses, estimado no painel trimestral
(saida/historico/kmv_painel.parquet, run_painel.py). A PD_RN = N(−DD) supõe retorno gaussiano e cauda fina; a EDF é a probabilidade que a amostra de fato mostra para cada DD
(abordagem de Crosbie e Bohn 2003 e da EDF do Moody's KMV).
  Modelo A: logit(EDF) = a + b·DD, com DD winsorizado em [DD_MIN, DD_MAX].
  Modelo B: logit(EDF) = a + b·DD + c·Z″-EM (só onde há Z″-EM): mede o ganho de somar o balanço ao preço.
Erro-padrão agrupado por companhia (as observações trimestrais da mesma companhia não são independentes). EDF mínima de EDF_PISO.
Validação fora do tempo: estima só com o que era observável até CORTE_TREINO (a janela de 12 meses do rótulo precisa ter fechado) e testa de CORTE_TREINO em diante.
Saída: src/edf_calibragem.json (lido por kmv.py e run_all.py) e saida/historico/edf_calibragem_*.csv|txt. Uso: python src/edf.py <base>"""
import datetime as dt, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matrizes as mz

EDF_PISO = 0.0005                    # 0,05%: piso da EDF (nenhuma companhia tem risco zero)
DD_MIN, DD_MAX = -2.0, 10.0          # winsorização do DD antes do ajuste e da aplicação
CORTE_TREINO = '2019-12-31'          # validação fora do tempo: treina até aqui, testa depois
JANELA_MESES = 12
CAMINHO = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'edf_calibragem.json')
ZEM_PCT = (1.0, 99.0)                # winsorização do Z″-EM nos percentis da amostra de treino
BINS_DD = [-np.inf, 0, 0.5, 1, 1.5, 2, 3, 4, 6, np.inf]
SINAL = 'DD fora da faixa da calibragem'
DD_BAIXO = 1.0                       # abaixo disso o modelo A subestima a taxa observada (edf_dd_baixo)
UTILIDADE = {'Energia Elétrica', 'Saneamento, Serv. Água e Gás', 'Petróleo e Gás'}   # setores de utilidade pública e energia: o Z″-EM tende a classificá-los em distress
ZEM_ATIPICO = 20.0                   # |Z″-EM| acima disso indica balanço atípico

# ------------------------------------------------------------------ regressão logística com erro-padrão agrupado
def _expit(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))

def logit(X, y, grupos=None, maxit=100, tol=1e-10):
    """Logística por máxima verossimilhança (Newton-Raphson). X: matriz (n × k) sem a constante; y: 0/1; grupos: identificador do cluster (erro-padrão robusto agrupado, com a correção
    de amostra pequena G/(G−1)·(N−1)/(N−k) do Stata). Retorna dict(coef, se, cov, n, k, grupos, loglik, convergiu); a primeira posição de coef é a constante."""
    X = np.asarray(X, dtype=float).reshape(len(y), -1); y = np.asarray(y, dtype=float); n = len(y)
    Z = np.column_stack([np.ones(n), X]); k = Z.shape[1]; b = np.zeros(k); ok = False
    for _ in range(maxit):
        p = _expit(Z @ b); W = p * (1 - p)
        H = (Z * W[:, None]).T @ Z + 1e-10 * np.eye(k); g = Z.T @ (y - p)
        passo = np.linalg.solve(H, g); b = b + passo
        if np.max(np.abs(passo)) < tol: ok = True; break
    p = _expit(Z @ b); W = p * (1 - p); H = (Z * W[:, None]).T @ Z + 1e-10 * np.eye(k); Hi = np.linalg.inv(H)
    if grupos is None: grupos = np.arange(n)
    codigos = pd.factorize(np.asarray(grupos))[0]; G = codigos.max() + 1
    S = np.zeros((G, k)); np.add.at(S, codigos, Z * (y - p)[:, None])
    meio = S.T @ S; corr = (G / (G - 1)) * ((n - 1) / (n - k)) if G > 1 and n > k else 1.0
    cov = corr * Hi @ meio @ Hi
    ll = float(np.sum(y * np.log(np.clip(p, 1e-300, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-300, 1))))
    return dict(coef=b, se=np.sqrt(np.diag(cov)), cov=cov, n=n, k=k, grupos=int(G), loglik=ll, convergiu=ok)

def isotonica(x, y):
    """Regressão isotônica decrescente de y em x (pool adjacent violators): taxa de default não crescente no DD. Retorna (x ordenados únicos, ajuste)."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    ux, inv = np.unique(x, return_inverse=True); s = np.bincount(inv, weights=y); c = np.bincount(inv).astype(float)
    B = []   # blocos [soma de y, contagem, nº de pontos distintos]
    for si, ci in zip(s, c):
        B.append([si, ci, 1])
        while len(B) > 1 and B[-2][0] / B[-2][1] < B[-1][0] / B[-1][1]:   # taxa que sobe com o DD viola a ordem: funde os blocos
            b2 = B.pop(); B[-1][0] += b2[0]; B[-1][1] += b2[1]; B[-1][2] += b2[2]
    return ux, np.concatenate([[b[0] / b[1]] * b[2] for b in B])

# ------------------------------------------------------------------ amostra e modelos
def amostra(P, E):
    """Linhas do painel com KMV estimado e rótulo de default em 12 meses, com o Z″-EM do balanço vigente (NaN onde não há). Colunas: cnpj, data, DD, y, zem."""
    A = P[(P.status == 'analisada') & P.default_12m.notna() & P.DD.notna()].copy()
    e = E[['cnpj', 'data_balanco', 'altman_zem']].drop_duplicates(['cnpj', 'data_balanco'])
    A = A.merge(e, left_on=['cnpj', 'dt_refer'], right_on=['cnpj', 'data_balanco'], how='left')
    return pd.DataFrame(dict(cnpj=A.cnpj.values, data=pd.to_datetime(A.data).values, DD=A.DD.astype(float).values, y=A.default_12m.astype(float).values, zem=A.altman_zem.astype(float).values))

def wins_dd(dd): return np.clip(np.asarray(dd, dtype=float), DD_MIN, DD_MAX)

def _matriz(df, modelo, zlim):
    x = wins_dd(df.DD)[:, None]
    if modelo == 'B': x = np.column_stack([x[:, 0], np.clip(df.zem.values, zlim[0], zlim[1])])
    return x

def ajusta(df, modelo='A', zlim=None):
    """Estima o modelo ('A' ou 'B') em df (colunas DD, y, zem, cnpj). No B, só as linhas com Z″-EM. Retorna dict com coeficientes, erros-padrão, n, defaults, companhias com default e zlim."""
    if modelo == 'B':
        df = df[df.zem.notna()]
        if zlim is None: zlim = tuple(np.percentile(df.zem, ZEM_PCT))
    f = logit(_matriz(df, modelo, zlim), df.y.values, df.cnpj.values)
    nomes = ['const', 'DD'] + (['Z_EM'] if modelo == 'B' else [])
    z = f['coef'] / f['se']
    from scipy.stats import norm
    return dict(modelo=modelo, termos=nomes, coef=[float(v) for v in f['coef']], erro_padrao=[float(v) for v in f['se']], z=[float(v) for v in z], p_valor=[float(2 * norm.sf(abs(v))) for v in z],
                n=int(f['n']), defaults=int(df.y.sum()), companhias=int(f['grupos']), companhias_default=int(df.cnpj[df.y == 1].nunique()), loglik=f['loglik'], convergiu=bool(f['convergiu']),
                zem_limites=[float(zlim[0]), float(zlim[1])] if zlim is not None else None)

def prob(mod, df):
    """EDF (com o piso) de df segundo o modelo ajustado `mod`; NaN onde faltam DD (ou Z″-EM no B)."""
    zl = mod.get('zem_limites'); b = np.array(mod['coef']); dd = np.asarray(df.DD, dtype=float)
    z = b[0] + b[1] * wins_dd(dd)
    if mod['modelo'] == 'B': z = z + b[2] * np.clip(np.asarray(df.zem, dtype=float), zl[0], zl[1])
    return np.maximum(_expit(z), EDF_PISO) * np.where(np.isfinite(z), 1.0, np.nan)

def ajusta_ttc(mod, df, alvo):
    """Alternativa documentada e NÃO aplicada: desloca o intercepto do modelo para que a EDF média em df (com o piso) iguale a taxa de longo prazo `alvo` (tendência central, TTC). Bisseção.
    Retorna (delta do intercepto, EDF média resultante em df)."""
    def media(d): m = dict(mod, coef=[mod['coef'][0] + d] + list(mod['coef'][1:])); return float(np.nanmean(prob(m, df)))
    lo, hi = -5.0, 5.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if media(mid) < alvo: lo = mid
        else: hi = mid
    d = (lo + hi) / 2; return d, media(d)

def brier(y, p): y = np.asarray(y, dtype=float); return float(np.mean((np.asarray(p) - y) ** 2))

def decis(y, p, n_grupos=10):
    """Tabela por decil da EDF: n, defaults, EDF média, taxa observada e Wilson 95%."""
    d = pd.DataFrame(dict(y=np.asarray(y, dtype=float), p=np.asarray(p, dtype=float))); d['g'] = pd.qcut(d.p.rank(method='first'), n_grupos, labels=False)
    L = []
    for g, x in d.groupby('g'):
        k = int(x.y.sum()); lo, hi = mz.wilson(k, len(x)); L.append(dict(decil=int(g) + 1, n=len(x), defaults=k, EDF_media=float(x.p.mean()), taxa_observada=k / len(x), wilson_inf=lo, wilson_sup=hi))
    return pd.DataFrame(L)

def curva_dd(df, modA, iso):
    """Taxa observada por faixa de DD (Wilson), DD médio, EDF do modelo A e da isotônica (média da faixa)."""
    f = pd.cut(df.DD, BINS_DD, right=False); L = []
    ix, iy = iso
    for fx, g in df.groupby(f, observed=True):
        k = int(g.y.sum()); lo, hi = mz.wilson(k, len(g))
        L.append(dict(faixa_DD=str(fx), DD_medio=float(g.DD.mean()), n=len(g), defaults=k, taxa_observada=k / len(g), wilson_inf=lo, wilson_sup=hi, EDF_modelo_A=float(prob(modA, g).mean()),
                      isotonica=float(np.interp(wins_dd(g.DD), ix, iy).mean())))
    return pd.DataFrame(L)

def fora_do_tempo(A, corte=CORTE_TREINO):
    """Validação fora do tempo. Treino: observações cujo rótulo (default em 12 meses após t) já estava fechado em `corte` (t + 12 meses <= corte), sem nenhuma informação posterior;
    teste: observações com t > corte. Estima A e B no treino (com a winsorização do Z″-EM do treino) e mede no teste AUC, Brier, tendência central e decis (B na mesma amostra do B)."""
    corte = pd.Timestamp(corte)
    tr = A[A.data + pd.DateOffset(months=JANELA_MESES) <= corte]; te = A[A.data > corte]
    out = dict(corte=str(corte.date()), n_treino=len(tr), defaults_treino=int(tr.y.sum()), n_teste=len(te), defaults_teste=int(te.y.sum()),
               ultima_data_treino=str(tr.data.max().date()), primeira_data_teste=str(te.data.min().date()))
    mA = ajusta(tr, 'A'); mB = ajusta(tr, 'B'); res = dict(A=mA, B=mB)
    pA = prob(mA, te); out['A'] = dict(auc=mz.auc(te.y.values.astype(bool), pA), brier=brier(te.y, pA), edf_media=float(pA.mean()), taxa_media=float(te.y.mean()))
    out['A']['brier_base'] = brier(te.y, np.full(len(te), tr.y.mean()))   # referência: prever a taxa média do treino
    out['A']['bss'] = 1 - out['A']['brier'] / out['A']['brier_base']        # Brier skill score contra a taxa do treino
    out['A']['calibragem_na_media'] = out['A']['edf_media'] / out['A']['taxa_media']   # EDF média / taxa média observada (1 = calibrada na média)
    d_ttc, m_ttc = ajusta_ttc(mA, tr, float(tr.y.mean()))                    # TTC: intercepto ajustado à taxa média do treino e aplicado no teste
    out['ttc'] = dict(alvo=float(tr.y.mean()), delta_intercepto=d_ttc, edf_media_teste=float(np.nanmean(prob(dict(mA, coef=[mA['coef'][0] + d_ttc] + mA['coef'][1:]), te))), edf_media_treino=m_ttc)
    tb = te[te.zem.notna()]; pAb = prob(mA, tb); pB = prob(mB, tb); yb = tb.y.values.astype(bool)
    out['B_amostra'] = dict(n=len(tb), defaults=int(tb.y.sum()))
    out['A_na_amostra_B'] = dict(auc=mz.auc(yb, pAb), brier=brier(tb.y, pAb), edf_media=float(pAb.mean()), taxa_media=float(tb.y.mean()))
    out['B'] = dict(auc=mz.auc(yb, pB), brier=brier(tb.y, pB), edf_media=float(pB.mean()), taxa_media=float(tb.y.mean()))
    out['zem_so'] = dict(auc=mz.auc(yb, -tb.zem.values))
    return out, res, decis(te.y, pA), decis(tb.y, pB), (te, pA)

def calibra(P, E, data_estimacao=None):
    """Estima os modelos A e B na amostra completa e a validação fora do tempo. Retorna (json, tabelas: dict de DataFrames)."""
    A = amostra(P, E); full = dict(A=ajusta(A, 'A'), B=ajusta(A, 'B'))
    ix, iy = isotonica(wins_dd(A.DD), A.y.values)
    pA = prob(full['A'], A); aucA = mz.auc(A.y.values.astype(bool), pA)
    Ab = A[A.zem.notna()]; pAb, pBb = prob(full['A'], Ab), prob(full['B'], Ab); yb = Ab.y.values.astype(bool)
    full['A']['auc'] = aucA; full['A']['brier'] = brier(A.y, pA)
    d_ttc, m_ttc = ajusta_ttc(full['A'], A, float(A.y.mean())); full['A']['ttc'] = dict(alvo=float(A.y.mean()), delta_intercepto=d_ttc, edf_media_resultante=m_ttc, edf_media_sem_ajuste=float(pA.mean()))
    full['B']['auc'] = mz.auc(yb, pBb); full['B']['brier'] = brier(Ab.y, pBb); full['B']['auc_A_mesma_amostra'] = mz.auc(yb, pAb); full['B']['brier_A_mesma_amostra'] = brier(Ab.y, pAb)
    oot, res, dec_A, dec_B, _ = fora_do_tempo(A)
    dd = A.DD.values
    J = dict(data_estimacao=data_estimacao or dt.date.today().isoformat(), periodo=[str(A.data.min().date()), str(A.data.max().date())], n=int(len(A)), defaults=int(A.y.sum()),
             companhias=int(A.cnpj.nunique()), companhias_default=int(A.cnpj[A.y == 1].nunique()), janela_meses=JANELA_MESES, edf_piso=EDF_PISO, dd_winsor=[DD_MIN, DD_MAX],
             dd_observado=[float(dd.min()), float(dd.max())], dd_p1_p99=[float(np.percentile(dd, 1)), float(np.percentile(dd, 99))],
             modelos=dict(A=full['A'], B=full['B']), fora_do_tempo=dict(oot, coef_treino=dict(A=res['A'], B=res['B'])))
    tabelas = dict(curva=curva_dd(A, full['A'], (ix, iy)), isotonica=pd.DataFrame(dict(DD=ix, taxa_isotonica=iy)), decis_teste_A=dec_A, decis_teste_B=dec_B)
    return J, tabelas

def relatorio(J, T):
    """Texto de validação da calibragem."""
    f = lambda x, n=3: '–' if x is None or pd.isna(x) else f'{x:.{n}f}'; pc = lambda x: '–' if pd.isna(x) else f'{100 * x:.2f}%'
    L = [f'Calibragem DD→EDF (estimada em {J["data_estimacao"]}): painel {J["periodo"][0]} a {J["periodo"][1]}, {J["n"]} observações, {J["defaults"]} com default em 12 meses '
         f'({J["companhias_default"]} companhias com default de {J["companhias"]}). EDF mínima {pc(J["edf_piso"])}; DD winsorizado em [{J["dd_winsor"][0]:g}; {J["dd_winsor"][1]:g}].',
         'O número efetivo de observações independentes de default é o de companhias com default (as linhas da mesma companhia se repetem), por isso o erro-padrão é agrupado por companhia.', '']
    for k in ('A', 'B'):
        m = J['modelos'][k]
        L.append(f'Modelo {k} ({"logit(EDF) = a + b·DD" if k == "A" else "logit(EDF) = a + b·DD + c·Z″-EM"}): n = {m["n"]}, defaults = {m["defaults"]} ({m["companhias_default"]} companhias), AUC = {f(m["auc"])}, Brier = {f(m["brier"], 4)}')
        for t, c, s, z, p in zip(m['termos'], m['coef'], m['erro_padrao'], m['z'], m['p_valor']): L.append(f'   {t:<6}{c:>10.4f}  (EP agrupado {s:.4f}; z = {z:.2f}; p = {p:.4f})')
        if k == 'B': L.append(f'   na mesma amostra, o modelo A tem AUC {f(m["auc_A_mesma_amostra"])} e Brier {f(m["brier_A_mesma_amostra"], 4)}; Z″-EM winsorizado em [{m["zem_limites"][0]:.2f}; {m["zem_limites"][1]:.2f}]')
    o = J['fora_do_tempo']
    L += ['', f'Validação fora do tempo: estima com t + 12 meses ≤ {o["corte"]} ({o["n_treino"]} observações, {o["defaults_treino"]} defaults, até {o["ultima_data_treino"]}) e testa em t > {o["corte"]} '
          f'({o["n_teste"]} observações, {o["defaults_teste"]} defaults, a partir de {o["primeira_data_teste"]}).',
          f'  {"":<28}{"n":>7}{"defaults":>9}{"AUC":>8}{"Brier":>9}{"EDF média":>11}{"taxa média":>12}',
          f'  {"A (amostra do teste)":<28}{o["n_teste"]:>7}{o["defaults_teste"]:>9}{f(o["A"]["auc"]):>8}{f(o["A"]["brier"], 4):>9}{pc(o["A"]["edf_media"]):>11}{pc(o["A"]["taxa_media"]):>12}',
          f'  {"A (amostra do B)":<28}{o["B_amostra"]["n"]:>7}{o["B_amostra"]["defaults"]:>9}{f(o["A_na_amostra_B"]["auc"]):>8}{f(o["A_na_amostra_B"]["brier"], 4):>9}{pc(o["A_na_amostra_B"]["edf_media"]):>11}{pc(o["A_na_amostra_B"]["taxa_media"]):>12}',
          f'  {"B (amostra do B)":<28}{o["B_amostra"]["n"]:>7}{o["B_amostra"]["defaults"]:>9}{f(o["B"]["auc"]):>8}{f(o["B"]["brier"], 4):>9}{pc(o["B"]["edf_media"]):>11}{pc(o["B"]["taxa_media"]):>12}',
          f'  Brier de referência (taxa média do treino como previsão única): {f(o["A"]["brier_base"], 4)}; Brier skill score do modelo A contra essa referência: {f(o["A"]["bss"], 4)}; AUC do Z″-EM sozinho na amostra do B: {f(o["zem_so"]["auc"])}.',
          f'  Calibragem na média (EDF média / taxa média observada) no teste: {f(o["A"]["calibragem_na_media"], 2)}.',
          f'  Alternativa não aplicada (TTC): intercepto deslocado em {f(o["ttc"]["delta_intercepto"], 3)} para igualar a EDF média do treino à taxa média do treino ({pc(o["ttc"]["alvo"])}); no teste a EDF média passaria de {pc(o["A"]["edf_media"])} para {pc(o["ttc"]["edf_media_teste"])} (taxa observada {pc(o["A"]["taxa_media"])}).',
          f'  Amostra completa: o mesmo ajuste desloca o intercepto em {f(J["modelos"]["A"]["ttc"]["delta_intercepto"], 3)} e leva a EDF média de {pc(J["modelos"]["A"]["ttc"]["edf_media_sem_ajuste"])} a {pc(J["modelos"]["A"]["ttc"]["edf_media_resultante"])} (taxa média {pc(J["modelos"]["A"]["ttc"]["alvo"])}).']
    for nome, T_ in (('A', T['decis_teste_A']), ('B', T['decis_teste_B'])):
        L += ['', f'Tabela por decil da EDF do modelo {nome} no teste (EDF média × taxa observada, Wilson 95%):', f'  {"decil":>5}{"n":>6}{"defaults":>9}{"EDF média":>11}{"observada":>11}{"Wilson 95%":>20}']
        L += [f'  {r.decil:>5}{r.n:>6}{r.defaults:>9}{pc(r.EDF_media):>11}{pc(r.taxa_observada):>11}{(pc(r.wilson_inf) + " a " + pc(r.wilson_sup)):>20}' for r in T_.itertuples()]
    L += ['', 'Curva de calibragem (amostra completa): taxa observada por faixa de DD, EDF do modelo A e isotônica:', f'  {"faixa de DD":<14}{"n":>6}{"defaults":>9}{"observada":>11}{"Wilson 95%":>20}{"EDF A":>9}{"isotônica":>11}']
    L += [f'  {r.faixa_DD:<14}{r.n:>6}{r.defaults:>9}{pc(r.taxa_observada):>11}{(pc(r.wilson_inf) + " a " + pc(r.wilson_sup)):>20}{pc(r.EDF_modelo_A):>9}{pc(r.isotonica):>11}' for r in T['curva'].itertuples()]
    return '\n'.join(L)

def grava(base, J, T):
    hist = os.path.join(base, 'saida', 'historico')
    for f in (CAMINHO, os.path.join(hist, 'edf_calibragem.json')): json.dump(J, open(f, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)   # cópia em saida/historico: o app lê só dali
    T['curva'].to_csv(os.path.join(hist, 'edf_calibragem_curva.csv'), index=False); T['isotonica'].to_csv(os.path.join(hist, 'edf_calibragem_isotonica.csv'), index=False)
    T['decis_teste_A'].to_csv(os.path.join(hist, 'edf_calibragem_decis_A.csv'), index=False); T['decis_teste_B'].to_csv(os.path.join(hist, 'edf_calibragem_decis_B.csv'), index=False)
    txt = relatorio(J, T); open(os.path.join(hist, 'edf_calibragem.txt'), 'w', encoding='utf-8').write(txt + '\n'); return txt

# ------------------------------------------------------------------ aplicação na rodada diária
def carrega_calibragem(path=CAMINHO):
    """Calibragem gravada (dict) ou None se ainda não foi estimada."""
    return json.load(open(path, encoding='utf-8')) if os.path.exists(path) else None

def aplica(R, cal, zem=None):
    """Acrescenta a R (resultado do KMV) as colunas EDF (modelo A), EDF_DD_Z (modelo B, onde há Z″-EM) e edf_flag (DD fora da faixa observada na calibragem). `zem`: Série Z″-EM indexada por cnpj
    (ou None: só o modelo A). A EDF só existe onde há DD (status analisada)."""
    R = R.copy(); dd = pd.to_numeric(R.DD, errors='coerce')
    d = pd.DataFrame(dict(DD=dd.values, zem=(R.cnpj.map(zem).astype(float).values if zem is not None else np.nan)))
    R['EDF'] = prob(cal['modelos']['A'], d)
    R['EDF_DD_Z'] = prob(cal['modelos']['B'], d) if zem is not None else np.nan
    R['edf_dd_baixo'] = np.where(dd.notna() & (dd < DD_BAIXO), 'DD < 1: o modelo A subestima a taxa observada', '')
    lo, hi = cal['dd_observado']; R['edf_flag'] = np.where(dd.notna() & ((dd < lo) | (dd > hi)), SINAL, '')
    return R

def divergencias(C):
    """Casos em que o balanço e o preço discordam, no corte atual. C: DataFrame com zona_altman_zem, PD_RN, altman_zem e setor (e EDF, flags, ticker). Retorna C filtrado com `divergencia`
    ('mercado vê risco que o balanço não mostra': Z″-EM seguro ou cinzento e PD_RN > 20%; 'balanço em distress que o mercado não vê': Z″-EM em distress e PD_RN < 1%), `tipo` (a mesma
    classificação, curta) e `vies_escore`, só no segundo tipo: 'setor de utilidade/energia' ou 'balanço atípico (|Z″-EM| > 20)', provável viés do escore e não do mercado."""
    z = C.zona_altman_zem; p = C.PD_RN
    a = z.isin(['segura', 'cinzenta']) & (p > 0.20); b = (z == 'distress') & (p < 0.01)
    D = C[a | b].copy(); D['divergencia'] = np.where(a[a | b], 'mercado vê risco que o balanço não mostra', 'balanço em distress que o mercado não vê')
    D['tipo'] = np.where(a[a | b], 'mercado_vê_risco', 'balanço_distress')
    ut = D.setor.isin(UTILIDADE); at = D.altman_zem.abs() > ZEM_ATIPICO; dist = D.tipo == 'balanço_distress'
    D['vies_escore'] = np.select([dist & ut & at, dist & ut, dist & at], ['setor de utilidade/energia; balanço atípico (|Z″-EM| > 20)', 'setor de utilidade/energia', 'balanço atípico (|Z″-EM| > 20)'], '')
    return D

def grava_divergencias(C, caminho):
    """Grava as divergências do corte (tipo, cnpj, ticker, setor, Z″-EM e zona, PD_RN, EDF, liquidez, viés do escore). C: corte com as colunas de divergencias() mais `flags`."""
    D = divergencias(C); D['liquidez'] = np.where(D['flags'].fillna('').str.contains('ilíquido'), 'ilíquido', 'líquido')
    D = D.sort_values(['tipo', 'PD_RN'], ascending=[True, False])[['tipo', 'cnpj', 'ticker', 'setor', 'altman_zem', 'zona_altman_zem', 'PD_RN', 'EDF', 'liquidez', 'vies_escore']]
    D.to_csv(caminho, index=False); return D

def aplica_rodada(base, data):
    """Passo da rodada diária (run_all.py, depois dos escores): acrescenta EDF, EDF_DD_Z (Z″-EM do corte, escores_<data>.csv) e edf_flag a work/resultado.csv e a saida/historico/resultado_<data>.csv."""
    cal = carrega_calibragem()
    if cal is None: print('AVISO: sem src/edf_calibragem.json; EDF não calculada (rode python run_painel.py ou python src/edf.py).'); return None
    hist = os.path.join(base, 'saida', 'historico'); fe = os.path.join(hist, f'escores_{data}.csv')
    zem = None
    if os.path.exists(fe):
        e = pd.read_csv(fe, dtype={'cnpj': str}); zem = e.drop_duplicates('cnpj').set_index('cnpj').altman_zem
    for f in (os.path.join(base, 'work', 'resultado.csv'), os.path.join(hist, f'resultado_{data}.csv')):
        R = pd.read_csv(f, dtype={'cnpj': str}).drop(columns=['EDF', 'EDF_DD_Z', 'edf_flag', 'edf_dd_baixo'], errors='ignore'); aplica(R, cal, zem).to_csv(f, index=False)
    R = pd.read_csv(os.path.join(base, 'work', 'resultado.csv'), dtype={'cnpj': str}); a = R[R.status == 'analisada']
    if os.path.exists(fe):
        E = pd.read_csv(fe, dtype={'cnpj': str}); C = E[E.financeira == False].merge(a[['cnpj', 'DD', 'PD_RN', 'EDF', 'flags']], on='cnpj')
        Dv = grava_divergencias(C, os.path.join(hist, f'divergencias_{data}.csv')); print(f'divergências: {len(Dv)} ({int((Dv.tipo == "mercado_vê_risco").sum())} mercado vê risco; {int((Dv.tipo == "balanço_distress").sum())} balanço em distress)')
    print(f'EDF: {int(a.EDF.notna().sum())} companhias (modelo A), {int(a.EDF_DD_Z.notna().sum())} também com Z″-EM (modelo B); {int((a.edf_flag.fillna("") != "").sum())} com DD fora da faixa da calibragem ({cal["data_estimacao"]})')
    return R

def main(base):
    hist = os.path.join(base, 'saida', 'historico')
    P = pd.read_parquet(os.path.join(hist, 'kmv_painel.parquet')); E = pd.read_parquet(os.path.join(hist, 'escores_painel.parquet'))
    J, T = calibra(P, E); print(grava(base, J, T))

if __name__ == '__main__':
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if len(sys.argv) > 2 and sys.argv[1] == 'aplica': aplica_rodada(sys.argv[2], sys.argv[3])
    else: main(sys.argv[1] if len(sys.argv) > 1 else raiz)
