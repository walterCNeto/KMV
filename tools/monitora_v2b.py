"""Monitoramento da v2b em paralelo, por semana, sobre saida/historico/resultado_v2b_<data>.csv e o resultado oficial da mesma data.
Retrato da semana = última rodada dela. Janela da semana = do retrato até o da semana seguinte (a última fica aberta até a data de referência). Em cada janela entram as companhias
sem default nos 365 dias até o retrato; default = evento novo da CVM (saida/historico/defaults.csv) a partir de 30/12/2026 e depois do retrato.
  AUC e calibragem: acumuladas sobre os pares companhia-semana; esperados = soma de EDF × dias da janela / 365.
  Migração: graus da v2b contra os da atual no retrato. Estabilidade: quantas trocam de grau contra o retrato da semana anterior, em cada versão.
Uso: python tools/monitora_v2b.py [pasta do histórico] [--ate AAAA-MM-DD] [--csv saida.csv]"""
import argparse, glob, os, re, sys
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, 'src'))
import matrizes as mz, migracao

INICIO = pd.Timestamp('2026-12-30')
VERSOES = ('atual', 'v2b')

def digitos(s): return s.astype(str).str.replace(r'\D', '', regex=True)

def retratos(hist):
    """{semana (sexta): (data da última rodada, DataFrame cnpj, ticker, EDF_atual, EDF_v2b, grau_atual, grau_v2b)}."""
    fs = {}
    for f in sorted(glob.glob(os.path.join(hist, 'resultado_v2b_????-??-??.csv'))):
        d = pd.Timestamp(re.search(r'(\d{4}-\d{2}-\d{2})\.csv$', f).group(1))
        if os.path.exists(os.path.join(hist, f'resultado_{d.date()}.csv')): fs[d.to_period('W-FRI').end_time.normalize()] = (d, f)
    out = {}
    for s, (d, f) in sorted(fs.items()):
        V = pd.read_csv(f, dtype={'cnpj': str}); R = pd.read_csv(os.path.join(hist, f'resultado_{d.date()}.csv'), dtype={'cnpj': str}).drop_duplicates('cnpj')
        V = V.rename(columns={'EDF': 'EDF_v2b', 'grau': 'grau_v2b'}).merge(R[['cnpj', 'EDF']].rename(columns={'EDF': 'EDF_atual'}), on='cnpj')
        out[s] = (d, V.dropna(subset=['EDF_atual', 'EDF_v2b']))
    return out

def monitora(snaps, D, escala, ate):
    """Uma linha por semana. D: defaults (cnpj, data_evento)."""
    D = D.assign(cnpj=digitos(D.cnpj), data_evento=pd.to_datetime(D.data_evento)); g = {k: i for i, k in enumerate(escala.grau)}
    semanas = list(snaps); obs, L, ant = [], [], None
    for i, s in enumerate(semanas):
        d, V = snaps[s]; fim = snaps[semanas[i + 1]][0] if i + 1 < len(semanas) else max(pd.Timestamp(ate), d)
        ja = set(D.cnpj[(D.data_evento <= d) & (D.data_evento > d - pd.Timedelta(days=365))])
        novos = set(D.cnpj[(D.data_evento > d) & (D.data_evento <= fim) & (D.data_evento >= INICIO)])
        Vd = V.assign(c=digitos(V.cnpj)); risco = Vd[~Vd.c.isin(ja)]
        dias = max((fim - max(d, INICIO - pd.Timedelta(days=1))).days, 0)
        if dias: obs.append(risco.assign(y=risco.c.isin(novos).astype(int), expo=dias / 365))
        O = pd.concat(obs) if obs else None; dif = V.grau_v2b.map(g) - V.grau_atual.map(g)
        x = dict(semana=s.date().isoformat(), rodada=d.date().isoformat(), companhias=len(V), defaults_semana=int(obs[-1].y.sum()) if dias else 0, defaults_acum=int(O.y.sum()) if O is not None else 0,
                 melhoram=int((dif < 0).sum()), pioram=int((dif > 0).sum()))
        for v in VERSOES:
            tem = O is not None and 0 < O.y.sum() < len(O); esp = float((O[f'EDF_{v}'] * O.expo).sum()) if O is not None else np.nan
            x[f'auc_{v}'] = mz.auc((O.y == 1).values, O[f'EDF_{v}'].values) if tem else np.nan
            x[f'esperados_{v}'] = esp; x[f'obs_esp_{v}'] = x['defaults_acum'] / esp if O is not None and esp > 0 else np.nan
            if ant is None: x[f'trocam_{v}'] = np.nan
            else:
                m = V[['cnpj', f'grau_{v}']].merge(ant[['cnpj', f'grau_{v}']], on='cnpj', suffixes=('', '_ant'))
                x[f'trocam_{v}'] = int((m[f'grau_{v}'] != m[f'grau_{v}_ant']).sum())
        L.append(x); ant = V
    return pd.DataFrame(L)

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('hist', nargs='?', default=os.path.join(BASE, 'saida', 'historico')); ap.add_argument('--ate', default=str(pd.Timestamp.today().date())); ap.add_argument('--csv')
    a = ap.parse_args(argv); snaps = retratos(a.hist)
    if not snaps: print(f'sem resultado_v2b_*.csv em {a.hist}: rode run_all.py'); return None
    escala = migracao.carrega_escala(); T = monitora(snaps, pd.read_csv(os.path.join(a.hist, 'defaults.csv'), dtype=str), escala, a.ate)
    f3 = lambda v: '—' if pd.isna(v) else f'{v:.3f}'
    print(f'Eventos novos da CVM desde {INICIO.date():%d/%m/%Y}, até {a.ate}\n\nAUC e calibragem (acumuladas até a semana)')
    print(T[['semana', 'rodada', 'companhias', 'defaults_semana', 'defaults_acum', 'auc_atual', 'auc_v2b', 'esperados_atual', 'esperados_v2b', 'obs_esp_atual', 'obs_esp_v2b']].to_string(index=False, float_format=f3, na_rep='—'))
    print('\nMigração entre versões (v2b contra atual) e estabilidade (trocas de grau contra a semana anterior)')
    print(T[['semana', 'melhoram', 'pioram', 'trocam_atual', 'trocam_v2b']].to_string(index=False, float_format=lambda v: f'{v:.0f}', na_rep='—'))
    V = list(snaps.values())[-1][1]; graus = list(escala.grau)
    print('\nMatriz do último retrato (linhas: grau atual; colunas: grau v2b)')
    print(pd.crosstab(V.grau_atual, V.grau_v2b).reindex(index=graus, columns=graus, fill_value=0).to_string())
    if a.csv: T.to_csv(a.csv, index=False)
    return T

if __name__ == '__main__':
    try: sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception: pass
    main()
