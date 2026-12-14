"""Estabilidade da calibragem: repete κ e ℓ em cada dia com taxas indicativas da ANBIMA (curva do dia), nos últimos 20 dias úteis, e mede o erro fora da amostra (calibra em d, mede
em d+h). A ANBIMA só mantém cerca de 5 dias úteis no acesso público: os demais vêm do cache em raw/ e das linhas já gravadas na série, que se acumula a cada rodada.
Os insumos do emissor (EDF, V, DP, μ, σ_V) ficam fixos na data-base: a série isola o que muda no mercado (spreads e curva)."""
import os
import numpy as np, pandas as pd
from aplicacoes import calibra_spread as cal, debentures as db, juros

N_DIAS = 20
HORIZONTES = (1, 2, 3, 4, 5)

def dias_disponiveis(base, fim, n=N_DIAS, log=print):
    """{data: (arquivo de taxas, curva)} dos últimos n dias úteis até `fim` que têm taxas e ETTJ (cache ou download)."""
    cache = os.path.join(base, 'raw', 'debentures'); out = {}
    for d in pd.bdate_range(end=fim, periods=n):
        try:
            arq = juros.baixa(db.URL_ANBIMA.format(d=d), os.path.join(cache, f'db{d:%y%m%d}.txt'), valida=lambda b: b.count(b'@') > 100, timeout=40)
            out[d] = (arq, juros.ettj_anbima(d, os.path.join(base, 'raw', 'curvas')))
        except Exception:
            pass      # feriado ou fora da janela pública
    log(f'estabilidade: {len(out)} de {n} dias úteis com taxas e curva')
    return out

def roda(base, E, snd, r, lgd, z_func, fim, log=print):
    """(série por dia, erros fora da amostra). série: data, n_papeis, kappa, erro_log, l_<indexador>_<faixa>."""
    dias = dias_disponiveis(base, fim, log=log); linhas, fora, tabs, mont = [], [], {}, {}
    for d, (arq, curva) in dias.items():
        x = db.monta(db.le_anbima(open(arq, encoding='latin-1').read()), snd, curva, E)
        C = cal.estima(x, E, r, lgd, z_func, por_grau=False); mont[d] = x; tabs[d] = C
        linhas.append(dict(data=f'{d:%Y-%m-%d}', n_papeis=C['n_papeis'], kappa=C['kappa'], erro_log=C['erro_log'],
                           **{f'l_{t["indexador"]}_{t["faixa"]}': t['l'] * 1e4 for t in C['l']}))
    ds = list(dias); pos = {d: len(pd.bdate_range(ds[0], d)) - 1 for d in ds}; por_pos = {p: d for d, p in pos.items()}
    for d in ds:
        for h in HORIZONTES:
            alvo = por_pos.get(pos[d] + h)
            if alvo is None: continue
            x = cal.aplica(mont[alvo], E, r, lgd, z_func, tabs[d]); m = cal.metricas(x[cal.na_estimacao(x)])
            proprio = cal.metricas((lambda y: y[cal.na_estimacao(y)])(cal.aplica(mont[alvo], E, r, lgd, z_func, tabs[alvo])))
            fora.append(dict(calibrado=f'{d:%Y-%m-%d}', medido=f'{alvo:%Y-%m-%d}', h=h, n=m['n'], rmse_log=m['rmse_log'], rmse_bps=m['rmse_bps'],
                             rmse_log_dentro=proprio['rmse_log'], rmse_bps_dentro=proprio['rmse_bps']))
    return pd.DataFrame(linhas), pd.DataFrame(fora)

def acumula(novo, path, chave):
    """Junta com as linhas já gravadas (as novas prevalecem)."""
    if os.path.exists(path) and len(novo):
        novo = pd.concat([pd.read_csv(path), novo]).drop_duplicates(chave, keep='last')
    return novo.sort_values(chave).reset_index(drop=True)
