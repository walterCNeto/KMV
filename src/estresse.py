"""Sinal de estresse da EDF v2b: evento de crédito na CVM nos últimos 24 meses, patrimônio líquido negativo ou EDF da versão atual no pior grau (G7). Tudo visto na data t.
Evento: qualquer linha da base de eventos (RJ, recuperação extrajudicial, falência, default, vencimento antecipado, reestruturação), sem as de terceiro, as marcadas 'excluir' e as que
são só waiver de covenant."""
import functools, os
import numpy as np, pandas as pd
import edf, migracao

ARQUIVO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'saida', 'historico', 'eventos_credito.csv')

JANELA_MESES = 24
FORA = {'waiver_covenant'}
MOTIVOS = ('evento', 'pl_negativo', 'g7')

def eventos(path):
    """(cnpj, data) dos eventos que contam como estresse."""
    E = pd.read_csv(path, dtype=str)
    ok = (E.terceiro != 'True') & (E.revisao != 'excluir') & np.array([bool(set(str(c).split('|')) - FORA) for c in E.categorias])
    return pd.DataFrame({'cnpj': E.cnpj[ok], 'data': pd.to_datetime(E.data_entrega[ok])}).drop_duplicates().reset_index(drop=True)

@functools.lru_cache(maxsize=1)
def _eventos_do_repositorio(): return eventos(ARQUIVO)

def _digitos(cnpjs): return [''.join(ch for ch in str(c) if ch.isdigit()) for c in cnpjs]

def com_evento(cnpjs, datas, E, meses=JANELA_MESES):
    """Booleano: a companhia tem evento em (t - meses, t]."""
    E = E.assign(cnpj=_digitos(E.cnpj)); X = pd.DataFrame({'cnpj': _digitos(cnpjs), 't': pd.to_datetime(list(datas))}); X['i'] = range(len(X)); X['ini'] = X.t - pd.DateOffset(months=meses)
    m = X.merge(E, on='cnpj'); m = m[(m.data <= m.t) & (m.data > m.ini)]
    out = np.zeros(len(X), dtype=bool); out[m.i.unique()] = True; return out

def pior_grau(edf, escala=None):
    escala = migracao.carrega_escala() if escala is None else escala
    p = np.asarray(edf, float); return np.isfinite(p) & (np.nan_to_num(p) >= escala.edf_min.values[-1])

def sinais(cnpjs, datas, PL, edf_atual, E):
    """Uma coluna booleana por motivo e 'estresse' (qualquer um). PL ou EDF ausentes não acionam."""
    X = pd.DataFrame(dict(evento=com_evento(cnpjs, datas, E), pl_negativo=np.asarray(pd.to_numeric(pd.Series(list(PL)), errors='coerce') < 0), g7=pior_grau(edf_atual)))
    X['estresse'] = X[list(MOTIVOS)].any(axis=1); return X

def motivos(cnpj, data, PL, DD_atual, E=None):
    """Sinais de uma companhia na data, como 'evento; pl_negativo; g7' ('' = sem estresse). DD_atual: a da versão atual, levada à EDF pela calibragem vigente."""
    cal = edf.carrega_calibragem(); dd = float(DD_atual) if DD_atual is not None and np.isfinite(DD_atual) else np.nan
    p = edf.prob(cal['modelos']['A'], pd.DataFrame(dict(DD=[dd])))[0] if cal is not None and np.isfinite(dd) else np.nan
    X = sinais([cnpj], [data], [PL], [p], _eventos_do_repositorio() if E is None else E)
    return '; '.join(m for m in MOTIVOS if X[m].iloc[0])
