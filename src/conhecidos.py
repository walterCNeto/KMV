"""Casos conhecidos de RJ/estresse (grupo de referência da verificação de consistência). Fonte única, usada por relatorio.py, app.py e relatorio/."""
import os, pandas as pd

DEFAULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'saida', 'historico', 'defaults.csv')
MESES_DEFAULT = 24  # default (src/eventos_credito.py) nos últimos 24 meses até a data-base conta como caso conhecido

CONHECIDOS = ['AZUL', 'GOLL', 'AMER', 'OIBR', 'LIGT', 'AMBP', 'AGXY', 'SEQL', 'AERI', 'IFCM', 'RCSL', 'TEKA', 'OSXB',
              'CVCB', 'CASH', 'RAIZ', 'BHIA', 'GFSA', 'TCSA', 'RPMG', 'SGPS', 'CTNM', 'HBTS', 'MRFG']
OVR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'overrides.csv')

def overrides():
    """Overrides manuais (raiz, flag, observacao)."""
    return pd.read_csv(OVR, dtype=str).dropna(subset=['raiz']) if os.path.exists(OVR) else pd.DataFrame(columns=['raiz', 'flag', 'observacao'])

def raizes():
    """Raízes de ticker (4 letras) dos casos conhecidos: lista fixa + overrides manuais."""
    return sorted(set(CONHECIDOS) | set(overrides().raiz))

def adiciona_raiz(R):
    R['raiz'] = R.ticker.fillna(R.tickers_fca.fillna('').str.split(',').str[0]).str[:4]
    return R

def defaults(path=DEFAULTS):
    """Defaults da base de eventos de crédito (cnpj, data_evento, tipo, link); vazio se o arquivo não existe."""
    if not os.path.exists(path): return pd.DataFrame(columns=['cnpj', 'data_evento', 'tipo', 'link'])
    return pd.read_csv(path, dtype=str).assign(data_evento=lambda d: pd.to_datetime(d.data_evento))

def cnpjs_default_recente(data, meses=MESES_DEFAULT, path=DEFAULTS):
    """CNPJs com default em (data - meses, data]; `data` é a data-base da rodada."""
    D = defaults(path); fim = pd.Timestamp(data); ini = fim - pd.DateOffset(months=meses)
    return set(D.cnpj[(D.data_evento > ini) & (D.data_evento <= fim)])

def caso_conhecido(R, data=None):
    """Série booleana: raiz na lista/overrides, flag de RJ/falência ou reestruturação externa, ou default nos últimos 24 meses até `data` (padrão: hoje)."""
    raiz = R.ticker.fillna(R.tickers_fca.fillna('').str.split(',').str[0]).str[:4]
    recente = R.cnpj.isin(cnpjs_default_recente(data if data is not None else pd.Timestamp.today().normalize()))
    return raiz.isin(raizes()) | R['flags'].fillna('').str.contains('RJ/falência|reestruturação externa') | recente
