"""Histórico do SND (debentures.com.br) para a coleta diária: o cadastro das debêntures (o SND só publica o estado atual) e os eventos pagos e não liquidados (PU de eventos), que o degrau D
da marcação lê (juros e amortização "NÃO LIQUIDADO"). Grava em saida/historico/: snd_cadastro.parquet (último retrato, com a data) e snd_eventos.parquet (um registro por papel, data e evento;
o status mais recente de cada um substitui o anterior)."""
import os
import pandas as pd
from aplicacoes import debentures as db

ARQ_CADASTRO, ARQ_EVENTOS = 'snd_cadastro.parquet', 'snd_eventos.parquet'
JANELA_EVENTOS = 400      # dias corridos de eventos pedidos ao SND na primeira coleta (cobre o ano do degrau D)
REVISAO = 30              # nas seguintes, refaz os últimos dias: um evento "não liquidado" pode liquidar depois

def atualiza(base, data, log=print, esperas=()):
    """Baixa o SND e os eventos pagos até `data` e acrescenta ao histórico. Devolve (papéis do cadastro, eventos novos ou alterados)."""
    hist = os.path.join(base, 'saida', 'historico'); os.makedirs(hist, exist_ok=True); d = pd.Timestamp(data)
    cache = os.path.join(base, 'raw', 'debentures')
    snd = db._snd(cache, 'snd', db.URL_SND, d, lambda b: b'Codigo do Ativo' in b, db.le_snd, esperas, log)
    f_ev = os.path.join(hist, ARQ_EVENTOS); velho = pd.read_parquet(f_ev) if os.path.exists(f_ev) else None
    ini = d - pd.Timedelta(days=JANELA_EVENTOS if velho is None else REVISAO)
    pagos = db.baixa_pagos(base, ini, d, log, esperas)
    snd.assign(data_coleta=f'{d:%Y-%m-%d}').to_parquet(os.path.join(hist, ARQ_CADASTRO), index=False)
    chave = ['papel', 'data', 'evento']; novo = pagos.assign(data_coleta=f'{d:%Y-%m-%d}')
    todo = novo if velho is None else pd.concat([velho[~velho.set_index(chave).index.isin(novo.set_index(chave).index)], novo], ignore_index=True)
    todo.sort_values(chave).reset_index(drop=True).to_parquet(f_ev, index=False)
    nl = int((~todo.liquidado).sum())
    log(f'histórico do SND: {len(snd)} papéis no cadastro; {len(todo)} eventos acumulados ({nl} não liquidados)')
    return len(snd), len(novo)
