"""Migração de EDF por escala mestra (cap. 3 de Löffler & Posch, via literatura.py). Escala de 9 graus por EDF (src/escala_mestra.csv: cortes editáveis e PD por grau; grau g tem
edf_min <= EDF < edf_max). A EDF (modelo A da calibragem DD→EDF) só atribui o grau, em duas versões: pontual (EDF do trimestre) e suavizada (média das EDFs estimadas nos últimos
4 trimestres, o corrente inclusive).

Eventos para a censura à direita (credrisk v1.1.0, censura=True): uma linha por companhia e trimestre com estimativa. O grau não é repetido em trimestre sem estimativa: a companhia é
censurada na última estimativa e, se voltar a ter KMV, abre um novo período (ID próprio). O default (primeira data na base limpa de eventos) é a linha D, absorvente, na data do evento,
no último período: conta como transição do último grau para D se ocorrer até 4 trimestres depois da última estimativa, ainda que haja trimestres sem estimativa no meio (inclui quem saiu
do painel por causa do default); acima disso, fica fora. Companhia sem grau antes do default não entra (não há estado de origem). Default depois da última data do painel fica fora: os sobreviventes não são observados
além dela.
Tempo em anos, com origem em 2010-09-30 (trimestre = 0,25). Cohort anual: o curso lê o estado nas datas 0, 1, 2…; para aproveitar todos os trimestres, cada companhia entra em 4 cópias
deslocadas de 0, 0,25, 0,5 e 0,75 ano (os pares de datas não se sobrepõem). Gerador: histórico sem deslocamento, tempo contínuo.

PD do grau (coluna pd_grau): taxa de default em 12 meses observada no grau, tornada monotônica por PAV (pool de graus adjacentes), com intervalo de Wilson do grupo. Graus que
ficam sem default depois do PAV recebem máx(Pluto-Tasche a 50% de confiança, 0,05%): para o grau g, 1 − 0,5^(1/n), com n = observações de g e dos graus sem default piores que g
(Pluto e Tasche, 2005, restrito ao bloco sem default); a coluna pd_metodo registra o que valeu. A curva de PD
acumulada usa essa PD: na matriz anual (cohort ou exp(Q)) a coluna D vira pd_grau, o restante da linha é reescalado para somar 1 − pd_grau, e PD_h = (P^h)_{g,D}.

Saída em saida/historico/: migracao_edf_cohort.csv, migracao_edf_hazard.csv, migracao_edf_suav_cohort.csv, migracao_edf_suav_hazard.csv (matrizes estimadas, sem a PD do grau),
pd_acumulada_migracao.csv, migracao_edf_comparacao.csv; e as colunas pd_grau* de src/escala_mestra.csv. Uso: python src/migracao.py [base]"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edf, literatura as lt, matrizes as mz

ESCALA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'escala_mestra.csv')
ORIGEM = pd.Timestamp('2010-09-30')
HORIZONTES = list(range(1, 11))
DESLOCAMENTOS = (0.0, 0.25, 0.5, 0.75)
VERSOES = {'pontual': '', 'suavizada': '_suav'}   # versão -> sufixo dos arquivos e da coluna de PD
JANELA_SUAV = 4                                   # trimestres
JANELA_SAIDA = 4                                  # trimestres entre a última estimativa e o default
PT_CONFIANCA = 0.50                               # Pluto-Tasche, graus sem default
PD_PISO = 0.0005

def carrega_escala(path=ESCALA):
    """Escala mestra (DataFrame grau, edf_min, edf_max, pd_ref). Valida: cortes contíguos e crescentes, começando em 0 e terminando em 1."""
    e = pd.read_csv(path)
    assert e.edf_min.iloc[0] == 0 and e.edf_max.iloc[-1] == 1 and np.allclose(e.edf_max.values[:-1], e.edf_min.values[1:]) and (np.diff(e.edf_min.values) > 0).all(), 'escala_mestra.csv: cortes inválidos'
    return e

def rotulos(escala): return list(escala.grau) + ['D']

def edf_para_grau(edf_, escala=None):
    """Grau (rótulo) de cada EDF; NaN onde a EDF é NaN."""
    escala = carrega_escala() if escala is None else escala
    x = np.asarray(edf_, dtype=float); i = np.searchsorted(escala.edf_min.values, x, side='right') - 1
    return np.where(np.isfinite(x), np.asarray(escala.grau)[np.clip(i, 0, len(escala) - 1)], None)

def tempo_anos(datas):
    """Anos desde ORIGEM, por meses (fim de trimestre = múltiplo exato de 0,25); dias dentro do mês entram como fração."""
    d = pd.to_datetime(pd.Series(datas)); dim = d.dt.days_in_month
    return (((d.dt.year - ORIGEM.year) * 12 + (d.dt.month - ORIGEM.month)) + (d.dt.day - dim) / dim).values / 12.0

def suaviza(A, n=JANELA_SUAV):
    """Média da EDF nas observações da companhia nos últimos n trimestres de calendário (o corrente inclusive; usa as que houver)."""
    q = pd.PeriodIndex(A.data, freq='Q').astype('int64')
    X = pd.DataFrame(dict(cnpj=A.cnpj.values, q=q, EDF=A.EDF.values), index=A.index)
    m = X.reset_index().merge(X[['cnpj', 'q', 'EDF']], on='cnpj', suffixes=('', '_j'))
    m = m[(m.q_j <= m.q) & (m.q_j > m.q - n)]
    return m.groupby('index').EDF_j.mean().reindex(A.index)

def painel_edf(P, cal=None, escala=None, versao='pontual'):
    """Linhas analisadas do kmv_painel com EDF (modelo A) e grau. Colunas do painel + EDF (pontual), EDF_grau (a que atribui o grau), grau."""
    cal = edf.carrega_calibragem() if cal is None else cal; escala = carrega_escala() if escala is None else escala
    A = P[(P.status == 'analisada') & P.DD.notna()].copy(); A['data'] = pd.to_datetime(A.data)
    A['EDF'] = edf.prob(cal['modelos']['A'], A); A['EDF_grau'] = A.EDF if versao == 'pontual' else suaviza(A)
    A['grau'] = edf_para_grau(A.EDF_grau.values, escala); return A

def eventos(P, A, D):
    """Linhas da censura (ver docstring): (O, F, info). O: cnpj, data, grau, periodo (um por trimestre com estimativa, antes do default; trimestre sem estimativa abre novo período);
    F: cnpj, data, periodo dos defaults que entram; info: contagem das companhias com default por destino."""
    ult = A.data.max(); d1 = D.groupby('cnpj').data.min()
    L = P[['cnpj', 'data']].copy(); L['data'] = pd.to_datetime(L.data); L = L[L.data <= ult]
    O = A[['cnpj', 'data', 'grau']].sort_values(['cnpj', 'data'], kind='stable')
    O = O[O.cnpj.map(d1).isna() | (O.data < O.cnpj.map(d1))].copy()
    q = pd.Series(pd.PeriodIndex(O.data, freq='Q').astype('int64'), index=O.index)
    O['periodo'] = (q.groupby(O.cnpj).diff() > 1).astype(int).groupby(O.cnpj).cumsum()
    fim = O.groupby('cnpj')[['data', 'periodo']].last(); dd = d1.reindex(fim.index).dropna()
    entra = dd[(dd <= ult) & (dd <= fim.data.reindex(dd.index) + pd.offsets.QuarterEnd(JANELA_SAIDA))]
    fora = d1.drop(entra.index); ate = fora <= ult; graduada = fora.index.isin(O.cnpj)
    info = dict(companhias_com_default=len(d1), entram=len(entra),
                fora_apos_ultima_data=int((~ate).sum()),
                fora_mais_de_4_trimestres=int((ate & graduada).sum()),
                fora_so_grau_depois_do_default=int((ate & fora.index.isin(A.cnpj) & ~graduada).sum()),
                fora_listada_sem_estimativa=int((ate & ~fora.index.isin(A.cnpj) & fora.index.isin(L.cnpj)).sum()),
                fora_do_painel=int((ate & ~fora.index.isin(L.cnpj)).sum()))
    F = entra.rename_axis('cnpj').rename('data').reset_index(); F['periodo'] = F.cnpj.map(fim.periodo).astype(int)
    return O, F, info

def historico(O, F, rot, desloca=0.0, sufixo=''):
    """Histórico no formato do curso (ID = cnpj#periodo, Data, Estado)."""
    idx = {g: i for i, g in enumerate(rot)}; ident = lambda X: X.cnpj + '#' + X.periodo.astype(str) + sufixo
    H = pd.DataFrame(dict(ID=ident(O), Data=tempo_anos(O.data) - desloca, Estado=O.grau.map(idx).astype(int).values))
    Hd = pd.DataFrame(dict(ID=ident(F), Data=tempo_anos(F.data) - desloca, Estado=len(rot) - 1))
    return pd.concat([H, Hd], ignore_index=True).sort_values(['ID', 'Data'], kind='stable').reset_index(drop=True)

def historico_cohort(O, F, rot):
    """4 cópias deslocadas (ver docstring do módulo), IDs 'cnpj#periodo|k'."""
    return pd.concat([historico(O, F, rot, s, f'|{k}') for k, s in enumerate(DESLOCAMENTOS)], ignore_index=True)

def pav(k, n):
    """Pool adjacent violators: taxa não decrescente. Retorna (pd, k do grupo, n do grupo) por grau; grau sem observação entra no grupo anterior."""
    blocos = []   # [k, n, graus]
    for ki, ni in zip(k, n):
        blocos.append([float(ki), float(ni), 1])
        while len(blocos) > 1 and (blocos[-1][1] == 0 or blocos[-2][1] == 0 or blocos[-2][0] / blocos[-2][1] > blocos[-1][0] / blocos[-1][1]):
            b = blocos.pop(); blocos[-1] = [blocos[-1][0] + b[0], blocos[-1][1] + b[1], blocos[-1][2] + b[2]]
    K = np.repeat([b[0] for b in blocos], [b[2] for b in blocos]); N = np.repeat([b[1] for b in blocos], [b[2] for b in blocos])
    return K / N, K, N

def pd_sem_default(p, n, conf=PT_CONFIANCA, piso=PD_PISO):
    """Depois do PAV: graus com PD zero recebem máx(Pluto-Tasche, piso); n acumulado do grau até o último grau sem default. Retorna (pd, método)."""
    p = np.array(p, float); n = np.asarray(n, float); zero = p == 0
    metodo = np.full(len(p), 'PAV', dtype=object)
    for i in np.flatnonzero(zero):
        m = n[i:][zero[i:]].sum(); pt = 1 - (1 - conf) ** (1 / m) if m > 0 else 0.0
        p[i] = max(pt, piso); metodo[i] = 'piso 0,05%' if pt < piso else 'Pluto-Tasche 50%'
    return np.maximum.accumulate(p), metodo

def calibra_pd(P1, pd_grau):
    """Matriz anual com a coluna D trocada pela PD do grau; o resto de cada linha é reescalado."""
    M = P1.values.astype(float).copy(); p = np.asarray(pd_grau, float); resto = M[:-1, :-1].sum(axis=1)
    M[:-1, :-1] *= np.where(resto > 0, (1 - p) / np.where(resto > 0, resto, 1), 0)[:, None]; M[:-1, -1] = np.where(resto > 0, p, 1)
    return pd.DataFrame(M, index=P1.index, columns=P1.columns)

def _acumulada(M):
    return pd.DataFrame({h: np.linalg.matrix_power(M.values, h)[:-1, -1] for h in HORIZONTES}, index=M.index[:-1]).stack()

def _versao(P, D, escala, cal, rot, versao):
    A = painel_edf(P, cal, escala, versao); O, F, info = eventos(P, A, D)
    anos = float(np.ceil(tempo_anos([A.data.max()])[0]))
    Pc = lt.matriz_cohort(historico_cohort(O, F, rot), rot, anos=anos); Q = lt.gerador(historico(O, F, rot), rot, anos=float(tempo_anos([A.data.max()])[0]))
    Ph = lt.matriz_do_gerador(Q, rot, 1.0)
    B = A[A.default_12m.notna()]; g = B.groupby('grau')
    C = pd.DataFrame(dict(n_obs=g.size(), defaults_12m=g.default_12m.sum(), edf_media=g.EDF.mean())).reindex(escala.grau)
    C[['n_obs', 'defaults_12m']] = C[['n_obs', 'defaults_12m']].fillna(0)
    C['taxa_observada'] = C.defaults_12m / C.n_obs
    p, K, N = pav(C.defaults_12m, C.n_obs); w = [mz.wilson(k, n) for k, n in zip(K, N)]
    p, metodo = pd_sem_default(p, C.n_obs)
    C['pd_grau'] = p; C['pd_grau_inf'] = [a for a, _ in w]; C['pd_grau_sup'] = [b for _, b in w]; C['pd_metodo'] = metodo
    C['pd_ref'] = escala.set_index('grau').pd_ref; C['pd_cohort_1a'] = Pc['D'].reindex(escala.grau); C['pd_hazard_1a'] = Ph['D'].reindex(escala.grau)
    C['diag_cohort'] = pd.Series(np.diag(Pc.values)[:-1], index=escala.grau); C['diag_hazard'] = pd.Series(np.diag(Ph.values)[:-1], index=escala.grau)
    L = pd.concat([_acumulada(calibra_pd(Pc, p)).rename('pd_cohort'), _acumulada(calibra_pd(Ph, p)).rename('pd_hazard'),
                   _acumulada(Pc).rename('pd_cohort_matriz'), _acumulada(Ph).rename('pd_hazard_matriz')], axis=1).rename_axis(['grau', 'horizonte']).reset_index()
    L['horizonte'] = L.horizonte.astype(float); L.insert(0, 'versao', versao)
    for col in ('pd_cohort', 'pd_hazard'):
        for h in (5,): C[f'{col}_{h}a'] = L[L.horizonte == h].set_index('grau')[col].reindex(escala.grau)
    C.index.name = 'grau'; C = C.reset_index(); C.insert(0, 'versao', versao)
    per = O.groupby('cnpj').periodo.max() + 1
    info.update(n_obs=len(O), n_companhias=len(per), n_periodos=int(per.sum()), companhias_com_retorno=int((per > 1).sum()))
    return dict(A=A, O=O, F=F, P1_cohort=Pc, Q=Q, P1_hazard=Ph, pd_acum=L, comparacao=C, info=info)

def migracao(P, D, escala=None, cal=None):
    """Executa o cap. 3 no painel. Retorna o dict da versão pontual (A, O, F, P1_cohort, Q, P1_hazard, pd_acum, comparacao, info), com pd_acum e comparacao das duas versões
    empilhadas (coluna versao) e, em `versoes`, o dict de cada versão."""
    escala = carrega_escala() if escala is None else escala; rot = rotulos(escala)
    V = {v: _versao(P, D, escala, cal, rot, v) for v in VERSOES}
    R = dict(V['pontual'], versoes=V)
    for k in ('pd_acum', 'comparacao'): R[k] = pd.concat([V[v][k] for v in VERSOES], ignore_index=True)
    return R

def grava_escala(R, path=ESCALA):
    """Grava em escala_mestra.csv a PD do grau (pontual, com Wilson) e a da versão suavizada; os cortes e pd_ref ficam como estão."""
    e = pd.read_csv(path)
    for v, suf in VERSOES.items():
        C = R['versoes'][v]['comparacao'].set_index('grau')
        for col in ('pd_grau', 'pd_grau_inf', 'pd_grau_sup'): e[col + suf] = C[col].reindex(e.grau).round(6).values
        e['pd_metodo' + suf] = C.pd_metodo.reindex(e.grau).values
    e.to_csv(path, index=False, lineterminator='\n')

def grava(R, hist):
    for v, suf in VERSOES.items():
        for nome, m in (('cohort', 'P1_cohort'), ('hazard', 'P1_hazard')):
            R['versoes'][v][m].rename_axis('grau').reset_index().to_csv(os.path.join(hist, f'migracao_edf{suf}_{nome}.csv'), index=False)
    R['pd_acum'].to_csv(os.path.join(hist, 'pd_acumulada_migracao.csv'), index=False); R['comparacao'].to_csv(os.path.join(hist, 'migracao_edf_comparacao.csv'), index=False)

def main(base):
    hist = os.path.join(base, 'saida', 'historico')
    P = pd.read_parquet(os.path.join(hist, 'kmv_painel.parquet')); D = mz.defaults_eventos(os.path.join(hist, 'eventos_credito.csv'))
    R = migracao(P, D); grava(R, hist); grava_escala(R); return R

if __name__ == '__main__':
    R = main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    pd.set_option('display.width', 250); print(R['info']); print(R['comparacao'].round(4).to_string(index=False))
