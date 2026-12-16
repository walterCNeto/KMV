"""Estabilidade da calibragem: repete α, β e ℓ em cada dia do histórico da ANBIMA (historico.py; curva do dia), nos últimos 20 dias úteis disponíveis, e mede o erro fora da
amostra (calibra em d, mede em d+h). Com fixo = (α, β), só ℓ varia. Os insumos do emissor (EDF, V, DP, μ, σ_V) ficam fixos na data-base: a série isola o que muda no mercado (spreads e curva)."""
import pandas as pd
from aplicacoes import calibra_spread as cal, debentures as db, historico

N_DIAS = 20
HORIZONTES = (1, 2, 3, 4, 5)

def roda(base, E, snd, r, lgd, z_func, n=N_DIAS, log=print, aplicados=None, porte=None, fixo=None):
    """(série por dia, erros fora da amostra). série: data, n_papeis, alpha, beta, erro_log, l_<indexador>_<faixa>."""
    H = historico.carrega(base); ds = sorted(H)[-n:]
    log(f'estabilidade: {len(ds)} dias no histórico' + ('' if len(ds) >= n else f' (menos de {n}: a série cresce com a rodada diária)'))
    linhas, fora, tabs, mont = [], [], {}, {}
    for d in ds:
        taxas, curva = H[d]; x = db.monta(taxas, snd, curva, E)
        C = cal.estima(x, E, r, lgd, z_func, porte=porte, fixo=fixo); mont[d] = x; tabs[d] = C
        linhas.append(dict(data=f'{d:%Y-%m-%d}', n_papeis=C['n_papeis'], alpha=C['alpha'], beta=C['beta'], erro_log=C['erro_log'], **{f'l_{t["indexador"]}_{t["faixa"]}': t['l'] * 1e4 for t in C['l']}))
    pos = {d: len(pd.bdate_range(ds[0], d)) - 1 for d in ds}; por_pos = {p: d for d, p in pos.items()}
    def mede(dia, C):
        x = cal.aplica(mont[dia], E, r, lgd, z_func, C, porte)
        if aplicados is not None and C is tabs[dia]: x['na_estimacao'] = cal.na_estimacao(x); aplicados[dia] = x
        return cal.metricas(x[cal.na_estimacao(x)])
    proprio = {d: mede(d, tabs[d]) for d in ds}
    for d in ds:
        for h in HORIZONTES:
            alvo = por_pos.get(pos[d] + h)
            if alvo is None: continue
            m = mede(alvo, tabs[d])
            fora.append(dict(calibrado=f'{d:%Y-%m-%d}', medido=f'{alvo:%Y-%m-%d}', h=h, n=m['n'], rmse_log=m['rmse_log'], rmse_bps=m['rmse_bps'],
                             rmse_log_dentro=proprio[alvo]['rmse_log'], rmse_bps_dentro=proprio[alvo]['rmse_bps']))
    return pd.DataFrame(linhas), pd.DataFrame(fora)
