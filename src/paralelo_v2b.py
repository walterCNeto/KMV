"""EDF v2b em execução paralela na rodada diária: com a versão oficial 'atual', calcula só a DD, a EDF e o grau da v2b, com o mesmo mapa DD→EDF e a mesma escala.
Lê work/paralelo_insumos.pkl (séries gravadas por kmv.py), work/empresas_v2b.csv (parte comercial, de build_cvm.py) e o resultado oficial já gravado. Grava somente
saida/historico/resultado_v2b_<data>.csv e imprime um resumo de 3 linhas (run.log). Nada da rodada oficial (marcação, alertas, provisão, app) lê este arquivo.
Uso: python src/paralelo_v2b.py <base> <data>"""
import os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edf, estresse, kmv_nucleo as nuc, migracao, passivo_operacional as po

ARQUIVO = 'resultado_v2b_{}.csv'
COLUNAS = ['cnpj', 'ticker', 'DD', 'EDF', 'grau', 'sinal_estresse', 'grau_atual']

def dd_sem_comercial(Es, sE, D, r, data_trunc):
    try: V, sV = nuc.resolve(Es, sE, D, r, data_trunc, {}, [])[:2]
    except Exception: return np.nan
    return (np.log(V / D) + (r - 0.5 * sV ** 2) * nuc.T) / (sV * np.sqrt(nuc.T))

def calcula(R, C, insumos, E, cal, escala):
    """R: resultado oficial (com EDF); C: cnpj, PC, PNC, PL, COM_PC, COM_PNC; insumos: o pickle de kmv.py; E: eventos de estresse. Quem tem sinal de estresse, ou não tem
    parte comercial, fica com a DD oficial. Retorna COLUNAS."""
    A = R[(R.status == 'analisada') & R.DD.notna()].drop_duplicates('cnpj'); C = C.drop_duplicates('cnpj').set_index('cnpj'); L = []
    for a in A.itertuples():
        b = C.loc[a.cnpj]; DD = float(a.DD)
        sinal = estresse.motivos(a.cnpj, insumos['data'], b.PL, DD, E)
        D = po.dp_sem_comercial(b)
        if not sinal and D != po.dp_atual(b):
            Es, sE, trunc = insumos['series'][a.cnpj]; DD = dd_sem_comercial(Es, sE, D, insumos['r'], trunc)
        L.append(dict(cnpj=a.cnpj, ticker=a.ticker, DD=DD, sinal_estresse=sinal, EDF_atual=a.EDF))
    X = pd.DataFrame(L)
    X['EDF'] = edf.prob(cal['modelos']['A'], X); X['grau'] = migracao.edf_para_grau(X.EDF.values, escala); X['grau_atual'] = migracao.edf_para_grau(X.EDF_atual.values, escala)
    return X

def resumo(X, escala, data, segundos):
    """As 3 linhas do run.log."""
    pct = lambda v: f'{100 * v:.3f}%'
    Y = X.dropna(subset=['EDF', 'EDF_atual']); g = {k: i for i, k in enumerate(escala.grau)}
    d = Y.grau.map(g) - Y.grau_atual.map(g); top = Y.assign(m=(Y.EDF - Y.EDF_atual).abs()).sort_values(['m', 'ticker'], ascending=[False, True]).head(5)
    return [f'v2b paralela {data}: mediana da EDF atual {pct(Y.EDF_atual.median())}, v2b {pct(Y.EDF.median())} ({len(Y)} companhias; tempo extra {segundos:.0f} s)',
            f'v2b paralela: {int((d != 0).sum())} mudam de grau ({int((d < 0).sum())} melhoram, {int((d > 0).sum())} pioram); {int((Y.sinal_estresse != "").sum())} com sinal de estresse',
            'v2b paralela: maiores movimentos da EDF: ' + '; '.join(f'{x.ticker} {pct(x.EDF_atual)} -> {pct(x.EDF)} ({x.grau_atual}->{x.grau})' for x in top.itertuples())]

def main(base, data):
    t0 = time.time(); work, hist = os.path.join(base, 'work'), os.path.join(base, 'saida', 'historico')
    destino = os.path.join(hist, ARQUIVO.format(data))
    if os.path.exists(destino): os.remove(destino)      # não deixa o de uma rodada anterior da mesma data se esta falhar
    R = pd.read_csv(os.path.join(hist, f'resultado_{data}.csv'), dtype={'cnpj': str}); C = pd.read_csv(os.path.join(work, 'empresas_v2b.csv'), dtype={'cnpj': str})
    insumos = pd.read_pickle(os.path.join(work, 'paralelo_insumos.pkl')); escala = migracao.carrega_escala()
    if insumos['data'].date().isoformat() != data: raise ValueError(f'insumos de {insumos["data"].date()}, rodada de {data}')
    X = calcula(R, C, insumos, estresse.eventos(os.path.join(hist, 'eventos_credito.csv')), edf.carrega_calibragem(), escala)
    X[COLUNAS].to_csv(destino, index=False)
    print('\n'.join(resumo(X, escala, data, time.time() - t0 + float(C.segundos.iloc[0]))))

if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
