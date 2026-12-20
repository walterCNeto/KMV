"""Fontes de preços diários. A chave `fonte_precos` ("cotahist" | "yahoo") fica em src/precos/config.json; a variável de ambiente KMV_FONTE_PRECOS tem prioridade."""
import json, os

FONTES = ('cotahist', 'yahoo')
CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json')

def fonte_precos(config=CONFIG):
    v = os.environ.get('KMV_FONTE_PRECOS')
    if not v:
        v = 'yahoo'
        if os.path.exists(config):
            with open(config, encoding='utf-8') as h: v = json.load(h).get('fonte_precos', 'yahoo')
    if v not in FONTES: raise ValueError(f'fonte_precos inválida: {v!r} (use {" ou ".join(FONTES)})')
    return v
