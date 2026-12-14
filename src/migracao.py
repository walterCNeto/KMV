"""Migração de EDF por escala mestra (cap. 3 de Löffler & Posch, via literatura.py). Escala de 10 graus por EDF (src/escala_mestra.csv: cortes editáveis e PD de referência por grau;
grau g tem edf_min <= EDF < edf_max). Histórico por companhia: um estado por trimestre do kmv_painel (status analisada, EDF do modelo A da calibragem DD→EDF), default absorvente na
primeira data de default da base limpa de eventos (observações do trimestre em diante são descartadas). Tempo em anos, com origem em 2010-09-30 (trimestre = 0,25).
Cohort anual: o curso lê o estado nas datas 0, 1, 2… ; para aproveitar todos os trimestres, cada companhia entra em 4 cópias deslocadas de 0, 0,25, 0,5 e 0,75 ano (as contagens dos 4
pares de datas se somam, sem sobreposição). Gerador: histórico sem deslocamento, tempo contínuo. Defaults depois da última data do painel ficam de fora.
Saída: saida/historico/migracao_edf_cohort.csv, migracao_edf_hazard.csv, pd_acumulada_migracao.csv, migracao_edf_comparacao.csv. Uso: python src/migracao.py [base]"""
import calendar, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edf, literatura as lt, matrizes as mz

ESCALA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'escala_mestra.csv')
ORIGEM = pd.Timestamp('2010-09-30')
HORIZONTES = list(range(1, 11))
DESLOCAMENTOS = (0.0, 0.25, 0.5, 0.75)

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

def painel_edf(P, cal=None, escala=None):
    """Linhas analisadas do kmv_painel com EDF (modelo A) e grau. Colunas do painel + EDF, grau."""
    cal = edf.carrega_calibragem() if cal is None else cal; escala = carrega_escala() if escala is None else escala
    A = P[(P.status == 'analisada') & P.DD.notna()].copy(); A['data'] = pd.to_datetime(A.data)
    A['EDF'] = edf.prob(cal['modelos']['A'], A); A['grau'] = edf_para_grau(A.EDF.values, escala); return A

def historico(A, D, rot, desloca=0.0, sufixo=''):
    """Histórico no formato do curso (ID, Data, Estado) a partir de A (painel_edf) e D (defaults_eventos). Retorna (historico, n_companhias_com_default, n_defaults_sem_historico)."""
    ult = A.data.max(); idx = {g: i for i, g in enumerate(rot)}
    d1 = D[D.data <= ult].groupby('cnpj').data.min()
    O = A[['cnpj', 'data', 'grau']].copy(); O['dd'] = O.cnpj.map(d1)
    O = O[O.dd.isna() | (O.data < O.dd)]
    H = pd.DataFrame(dict(ID=O.cnpj + sufixo, Data=tempo_anos(O.data) - desloca, Estado=O.grau.map(idx).astype(int).values))
    com = d1[d1.index.isin(O.cnpj)]; sem = int((~d1.index.isin(A.cnpj)).sum())
    F = pd.DataFrame(dict(ID=com.index + sufixo, Data=tempo_anos(com.values) - desloca, Estado=len(rot) - 1))
    H = pd.concat([H, F], ignore_index=True).sort_values(['ID', 'Data'], kind='stable').reset_index(drop=True)
    return H, len(com), sem

def historico_cohort(A, D, rot):
    """4 cópias deslocadas (ver docstring do módulo), IDs 'cnpj|k'."""
    return pd.concat([historico(A, D, rot, s, f'|{k}')[0] for k, s in enumerate(DESLOCAMENTOS)], ignore_index=True)

def migracao(P, D, escala=None, cal=None):
    """Executa o cap. 3 no painel. Retorna dict: A (painel com grau), P1_cohort, Q, P1_hazard (DataFrames grau × [graus, D]), pd_acum (long), comparacao, info."""
    escala = carrega_escala() if escala is None else escala; rot = rotulos(escala); A = painel_edf(P, cal, escala)
    Hc = historico_cohort(A, D, rot); Hg, n_def, sem = historico(A, D, rot)
    Pc = lt.matriz_cohort(Hc, rot, anos=15.0); Q = lt.gerador(Hg, rot, anos=float(tempo_anos([A.data.max()])[0]))
    Ph = lt.matriz_do_gerador(Q, rot, 1.0); pdh = lt.pd_acumulada_gerador(Q, rot, HORIZONTES)
    pdc = pd.DataFrame({f'{h:g}a': np.linalg.matrix_power(Pc.values, h)[:, -1] for h in HORIZONTES}, index=rot)
    L = pd.concat([pdc.stack().rename('pd_cohort'), pdh.stack().rename('pd_hazard')], axis=1).reset_index(); L.columns = ['grau', 'horizonte', 'pd_cohort', 'pd_hazard']
    L['horizonte'] = L.horizonte.str.rstrip('a').astype(float); L = L[L.grau != 'D']
    B = A[A.default_12m.notna()]; g = B.groupby('grau')
    C = pd.DataFrame(dict(n_obs=g.size(), defaults_12m=g.default_12m.sum(), edf_media=g.EDF.mean())).reindex(escala.grau)
    C['taxa_observada'] = C.defaults_12m / C.n_obs
    w = [mz.wilson(k, n) if n > 0 else (np.nan, np.nan) for k, n in zip(C.defaults_12m.fillna(0), C.n_obs.fillna(0))]
    C['wilson_inf'] = [a for a, _ in w]; C['wilson_sup'] = [b for _, b in w]
    C['pd_ref'] = escala.set_index('grau').pd_ref; C['pd_cohort_1a'] = Pc['D'].reindex(escala.grau); C['pd_hazard_1a'] = Ph['D'].reindex(escala.grau)
    C['diag_cohort'] = pd.Series(np.diag(Pc.values)[:-1], index=escala.grau); C['diag_hazard'] = pd.Series(np.diag(Ph.values)[:-1], index=escala.grau)
    C['pd_cohort_5a'] = pdc['5a'].reindex(escala.grau); C['pd_hazard_5a'] = pdh['5a'].reindex(escala.grau); C.index.name = 'grau'
    info = dict(n_obs=len(A), n_companhias=A.cnpj.nunique(), companhias_default=n_def, defaults_sem_historico=sem)
    return dict(A=A, P1_cohort=Pc, Q=Q, P1_hazard=Ph, pd_acum=L.reset_index(drop=True), comparacao=C.reset_index(), info=info)

def grava(R, hist):
    R['P1_cohort'].rename_axis('grau').reset_index().to_csv(os.path.join(hist, 'migracao_edf_cohort.csv'), index=False)
    R['P1_hazard'].rename_axis('grau').reset_index().to_csv(os.path.join(hist, 'migracao_edf_hazard.csv'), index=False)
    R['pd_acum'].to_csv(os.path.join(hist, 'pd_acumulada_migracao.csv'), index=False); R['comparacao'].to_csv(os.path.join(hist, 'migracao_edf_comparacao.csv'), index=False)

def main(base):
    hist = os.path.join(base, 'saida', 'historico')
    P = pd.read_parquet(os.path.join(hist, 'kmv_painel.parquet')); D = mz.defaults_eventos(os.path.join(hist, 'eventos_credito.csv'))
    R = migracao(P, D); grava(R, hist); return R

if __name__ == '__main__':
    R = main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    pd.set_option('display.width', 250); print(R['info']); print(R['comparacao'].round(4).to_string(index=False))
