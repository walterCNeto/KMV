"""Filtro de consistência de negócios na marcação: referência, limite max(k × referência, d) e flag."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from aplicacoes import marcacao as mc

def neg(*spreads, data='2026-12-18', volume=1e6):
    return pd.DataFrame(dict(data=data, spread_bps=list(spreads), volume=volume, n_negocios=1, pu_medio=100.0, classe='EXTRAGRUPO'))

def roda(j, ref=np.nan, antes=None): return mc.consistencia_negocios(j, antes, ref, filtro_bp=100.0, k=1.0)

def test_limite_cresce_com_a_referencia():
    ok, fora = roda(neg(60.0, 190.0, 260.0), ref=80.0)      # limite max(80, 100) = 100
    assert ok.spread_bps.tolist() == [60.0] and fora.spread_bps.tolist() == [190.0, 260.0]
    ok, fora = roda(neg(3020.0, 9800.0, 20468.0), ref=4900.0)      # limite 4900
    assert ok.spread_bps.tolist() == [3020.0, 9800.0] and fora.origem_ref.tolist() == ['ANBIMA indicativa']

def test_sem_anbima_mediana_dos_demais():
    ok, fora = roda(neg(100.0, 110.0, 900.0))
    assert ok.spread_bps.tolist() == [100.0, 110.0] and fora.spread_bps.tolist() == [900.0]
    assert 'mediana dos demais' in mc.motivo_inconsistencia(fora)

def test_negocio_sozinho_contra_o_ultimo_aceito():
    antes = neg(120.0, data='2026-12-10')
    assert len(roda(neg(150.0), antes=antes)[0]) == 1
    ok, fora = roda(neg(900.0), antes=antes)
    assert not len(ok) and fora.origem_ref.iloc[0] == 'último spread aceito (2026-12-10)'
    assert len(roda(neg(900.0))[0]) == 1      # sem referência alguma, aceito

def test_hierarquia_descarta_e_registra():
    alvo = dict(papel='X', classe='tributado', grupo='DI', indexador='DI+', faixa_papeis='1', faixa_valor='sem ações', em_default=False, spread_ind=np.nan, spread_ref_anbima=500.0, duration=1.0)
    N = pd.concat([neg(520.0, 540.0, 560.0), neg(20000.0)], ignore_index=True)
    r = mc.hierarquia(alvo, N, mc.carrega_tolerancias(''), '2026-12-18')
    assert r['degrau'] == '1' and r['spread_bps'] < 600 and r['n_inconsistentes'] == 1 and '20000.000' in r['motivo_inconsistencia']
