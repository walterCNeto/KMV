"""Casos conhecidos de RJ/estresse (grupo de referência da verificação de consistência). Fonte única, usada por relatorio.py, app.py e artigo/."""
import os, pandas as pd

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

def caso_conhecido(R):
    """Série booleana: raiz na lista/overrides ou flag de RJ/falência ou reestruturação externa."""
    raiz = R.ticker.fillna(R.tickers_fca.fillna('').str.split(',').str[0]).str[:4]
    return raiz.isin(raizes()) | R['flags'].fillna('').str.contains('RJ/falência|reestruturação externa')
