"""Estudo da EDF v2 (nível e inclinação do mapa DD→EDF): variantes de ponto de default e de volatilidade, no painel trimestral. Não faz parte da rodada diária e não grava em saida/historico nem em src/.
    python tools/estudo_edf_v2.py contas     passivos operacionais por balanço, dos zips de DFP/ITR em raw/zips/  -> work/edf_v2/operacionais.parquet
    python tools/estudo_edf_v2.py dia        as seis variantes na data da última rodada  -> work/edf_v2/dia.parquet
    python tools/estudo_edf_v2.py painel     KMV trimestral nas seis variantes, uma companhia por vez (retomável)  -> work/edf_v2/painel/
Variantes: ponto de default 'atual' (PC + 0,5·PNC) ou 'oper' (o mesmo sem passivos operacionais) × σ 'bruta', 'robusta' (MAD) ou 'ewma' (λ = 0,97), com o estimador aplicado a σ_E e a σ_V.
Passivos operacionais e DP operacional: src/passivo_operacional.py."""
import glob, os, sys, time, zipfile
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(BASE, 'src'))
import kmv_nucleo as nuc, kmv_painel as kp, merton, passivo_operacional as po
from passivo_operacional import classifica, soma_operacional, junta, dp_atual, dp_oper, DP_MIN

DIR = os.path.join(BASE, 'work', 'edf_v2'); OPER = os.path.join(DIR, 'operacionais.parquet'); PASTA = os.path.join(DIR, 'painel')
VARIANTES = {f'{d}_{s}': (d, s) for d in ('atual', 'oper') for s in ('bruta', 'robusta', 'ewma')}

def contas():
    R = []; cache = os.path.join(DIR, 'contas'); os.makedirs(cache, exist_ok=True)      # um parquet por zip: retomável
    for f in sorted(glob.glob(os.path.join(BASE, 'raw', 'zips', '???_cia_aberta_????.zip'))):
        n = os.path.basename(f); doc, ano = n[:3], n[-8:-4]
        if doc not in ('dfp', 'itr'): continue
        c = os.path.join(cache, n[:-4] + '.parquet')
        if os.path.exists(c) and os.path.getmtime(c) > os.path.getmtime(f): R.append(pd.read_parquet(c)); continue
        S = po.le_zip(zipfile.ZipFile(f), doc, ano); S.to_parquet(c, index=False); R.append(S); print(n, flush=True)
    W = pd.concat(R, ignore_index=True); W.to_parquet(OPER, index=False); return W

DPS = {'atual': dp_atual, 'oper': dp_oper}

def inv_V_newton(E, D, s, r, T=1.0, n=60):
    """Mesma raiz de merton.inv_V_vec (bisseção), por Newton a partir de V = E + D: call(V) é convexa e crescente, então a sequência desce até a raiz. Só acelera o estudo."""
    from scipy.special import ndtr
    V = E + D; q = s * np.sqrt(T); K = D * np.exp(-r * T)
    for _ in range(n):
        d1 = (np.log(V / D) + (r + 0.5 * s * s) * T) / q; N1 = ndtr(d1); p = (V * N1 - K * ndtr(d1 - q) - E) / N1; V = V - p
        if np.max(np.abs(p) / V) < 1e-13: break
    return V

VP = {k: (DPS[d], s) for k, (d, s) in VARIANTES.items() if k != 'atual_bruta'}      # a atual é a própria linha

def _prepara():
    """Só para este processo: raiz por Newton, CDI do cache (sem rede), balanços com os passivos operacionais e uma limpeza de preços por janela (as variantes repetem a mesma)."""
    merton.inv_V_vec = inv_V_newton
    kp.cdi_sgs4389 = lambda raw, ate: pd.read_csv(os.path.join(raw, 'cdi_4389.csv'), parse_dates=['data']).set_index('data').valor
    limpa = nuc.limpa_precos; memo = {}
    def limpa1(P):
        if memo.get('P') is not P: memo.update(P=P, r=limpa(P))
        a, b = memo['r']; return a.copy(), b
    nuc.limpa_precos = limpa1; uni = kp._universo; W = pd.read_parquet(OPER)
    kp._universo = lambda base: (lambda t: (junta(t[0], W),) + t[1:])(uni(base))

def painel(limite=None):
    os.makedirs(PASTA, exist_ok=True); _prepara()
    ctx = kp.carrega(BASE, kp.datas_trimestrais()); nome = lambda c: ''.join(ch for ch in c if ch.isdigit()) + '.parquet'
    pend = [c for c in ctx.cnpjs if not os.path.exists(os.path.join(PASTA, nome(c)))]; t0 = time.time(); print(len(ctx.cnpjs), 'companhias,', len(pend), 'a calcular', flush=True)
    for i, c in enumerate(pend[:limite], 1):
        df = kp.processa_empresa(ctx, c, variantes=VP); tmp = os.path.join(PASTA, nome(c)); df.to_parquet(tmp + '.tmp', index=False); os.replace(tmp + '.tmp', tmp)
        if i % 20 == 0: print(f'  {i}/{len(pend)} ({time.time() - t0:.0f} s)', flush=True)
    print('fim', f'{time.time() - t0:.0f} s')

def dia():
    """As seis variantes na data da última rodada, com os preços dela (provisao/painel_mensal.contexto) -> work/edf_v2/dia.parquet."""
    from provisao import painel_mensal as pm, pd as pdm
    _prepara(); db = pd.Timestamp(pdm.ultima(os.path.join(BASE, 'saida', 'historico'), 'resultado_{}.csv')); ctx = pm.contexto([db]); L = []
    for c in ctx.cnpjs: L.append(kp.processa_empresa(ctx, c, variantes=VP))
    D = pd.concat([x for x in L if len(x)], ignore_index=True); D.to_parquet(os.path.join(DIR, 'dia.parquet'), index=False); print(db.date(), D.status.value_counts().to_dict())

def painel_v2():
    """Painel trimestral da v2 (DP operacional, σ bruta) no formato de kmv_painel.parquet, uma companhia por vez (retomável em work/kmv_painel_v2/) -> saida/historico/kmv_painel_v2.parquet."""
    import matrizes
    os.environ['KMV_VERSAO_EDF'] = 'v2'; merton.inv_V_vec = inv_V_newton
    kp.cdi_sgs4389 = lambda raw, ate: pd.read_csv(os.path.join(raw, 'cdi_4389.csv'), parse_dates=['data']).set_index('data').valor
    if not os.path.exists(os.path.join(BASE, 'work', 'operacionais.parquet')): pd.read_parquet(OPER).to_parquet(os.path.join(BASE, 'work', 'operacionais.parquet'), index=False)
    hist = os.path.join(BASE, 'saida', 'historico'); ev = os.path.join(hist, 'eventos_credito.csv'); P0 = kp.roda_painel(BASE, kp.datas_trimestrais(), os.path.join(BASE, 'work', 'kmv_painel_v2'))
    from provisao import pd as pdm; V = pdm.ultima(hist, 'resultado_{}.csv')
    P, _ = kp.monta_amostra(P0, matrizes.defaults_eventos(ev), kp.episodios_abertos(ev), V); P.to_parquet(os.path.join(hist, 'kmv_painel_v2.parquet'), index=False); print(len(P), 'linhas', P.status.value_counts().to_dict())

if __name__ == '__main__': {'contas': contas, 'painel': lambda: painel(int(sys.argv[2]) if len(sys.argv) > 2 else None), 'dia': dia, 'painel_v2': painel_v2}[sys.argv[1]]()
