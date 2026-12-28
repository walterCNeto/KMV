"""PD contínua implícita no spread (aplicacoes/pd_implicita.py): contas à mão, piso, flags, e a regressão do caso Mateus com os arquivos de 22/12/2026."""
import json, os, sys
import numpy as np, pandas as pd, pytest

BASE = os.path.join(os.path.dirname(__file__), '..'); HIST = os.path.join(BASE, 'saida', 'historico')
sys.path.insert(0, os.path.join(BASE, 'src'))
from aplicacoes import marcacao as mc, pd_implicita as pdi
from alertas import layout, sinais

DATA, PAPEL = '2026-12-22', '22C1362141'
CAL = dict(alpha=-0.643, beta=0.936, l=[dict(indexador='DI', faixa='todas', l=0.005)], l_incentivada=[dict(indexador='IPCA', faixa='todas', l=0.001)])

def papel(**kw):
    d = dict(papel='X', tipo='debênture', cnpj='11111111000111', cnpj_kmv=None, indexador='DI+', incentivada=False, lgd=0.7, duration=3.0, degrau='1', spread_bps=300.0,
             n_negocios=10, dias_com_negocio=5, volume_janela=5e6); d.update(kw); return d

def test_conta_faixa_e_nao_conversao():
    r = pdi.por_papel(pd.DataFrame([papel()]), CAL, intervalos={(False, 'DI', 'todas'): (-0.002, 0.012)}).iloc[0]
    h = lambda l: 1 - np.exp(-(np.log(1.03) - l) / 0.7)
    assert r.pd_12m == pytest.approx(h(0.005)) and r.pd_p_inf == pytest.approx(h(0.012)) and r.pd_p_sup == pytest.approx(h(0.0))
    assert r.pd_p_alfabeta > r.pd_12m and r.pd_flags == ''

def test_piso_flags_e_degrau_de_modelo():
    P = pd.DataFrame([papel(spread_bps=20.0), papel(tipo='CRI/CRA', incentivada=True, indexador='PRE', n_negocios=1), papel(degrau='5')])
    R = pdi.por_papel(P, CAL, subs={'11111111'})
    assert R.pd_12m.iloc[0] == pdi.piso() and 'piso' in R.pd_flags.iloc[0]
    assert R.pd_flags.iloc[1] == 'isento; ilíquido; subsidiária; CRI/CRA; spread_sem_ell'      # PRE sem ℓ de incentivada nem de tributado
    assert np.isnan(R.pd_12m.iloc[2])

def test_isento_sem_l_de_incentivada_usa_tributado_e_premio():
    premios = pd.DataFrame([dict(grupo='DI', faixa_duration='2 a 4', nivel='x', premio_bps=-50.0, valido=True)])
    r = pdi.por_papel(pd.DataFrame([papel(incentivada=True)]), CAL, premios=premios).iloc[0]
    assert r.pd_12m == pytest.approx(1 - np.exp(-(np.log(1.035) - 0.005) / 0.7))

def test_emissor_mediana_ponderada_e_grau_aberto():
    x = pd.DataFrame(dict(pd_12m=[0.01, 0.025], pd_p_inf=[0.0, 0.0], pd_p_sup=[0.1, 0.1], pd_p_alfabeta=[0.1, 0.1], spread_bps=[100.0, 500.0], volume_janela=[1.0, 9.0], pd_flags=['', 'isento']))
    a = pdi.agrega(x); assert a['n'] == 2 and a['pd'] == 0.025 and a['flags'] == 'isento'
    assert pdi.rotulo_grau(0.05) == 'G7 (EDF ≥ 3,5%)' and pdi.rotulo_grau(0.022) == 'G6'

@pytest.fixture
def base22(monkeypatch, tmp_path):
    """Base do S4 em 22/12 com a calibragem de spread daquele dia (ℓ das incentivadas IPCA 3-5 e porte), fixada aqui: o json do repositório é regravado a cada rodada."""
    if not os.path.exists(os.path.join(HIST, f'marcacao_{DATA}.csv')): pytest.skip('sem a marcação de 22/12')
    cal = dict(data=DATA, alpha=-0.6432235731138032, beta=0.9355732716296266, l=[], porte=dict(gamma=-0.26491357110828156, media_lnE=23.042830369614475),
               l_incentivada=[dict(indexador='IPCA', faixa='3-5', l=0.0013299880767679152)])
    f = tmp_path / 'cal.json'; f.write_text(json.dumps(cal), encoding='utf-8'); monkeypatch.setattr(sinais, 'ARQ_CALIBRAGEM', str(f))
    return sinais.carrega_base(HIST, DATA)

def test_mateus_22_12(base22):
    B = base22; x = B.papeis[B.papeis.papel == PAPEL]
    a = sinais.pd_spread(x, B, ('1', '2', '2b', '3'))
    assert 0.01 < a['pd'] < 0.06 and a['inf'] <= a['pd'] <= a['sup'] and a['n'] == 1
    assert a['flags'] == 'isento, subsidiária, CRI/CRA, papel_unico'      # 14 negócios em 5 dias: não é ilíquido
    T = layout.valida(pd.DataFrame([dict(cnpj=x.cnpj.iloc[0], rating_interno='B1', pd_interna_12m=0.0158, ead_total=1e6)]), DATA)[0]
    r = sinais.avalia(T, B, layout.carrega_params())[0].iloc[0]
    assert 'S4' in r.sinais.split(';')
    s4 = next(m for m in r.motivos.split('; S') if m.startswith(('S4', '4 spread')))
    assert 'S4 spread de 294,220 bps (1 papel, isento, subsidiária, CRI/CRA, papel_unico)' in r.motivos and 'G7 (EDF ≥ 3,5%)' in r.motivos and '9,350%' not in s4

def test_marcacao_22_12_sem_mudar_pu_nem_spread():
    """pd_12m muda de conteúdo; nenhuma outra coluna gravada muda, e a iminência de default lida de pd_grau é a mesma."""
    fm, fi = os.path.join(HIST, f'marcacao_{DATA}.csv'), os.path.join(HIST, f'marcacao_insumos_{DATA}.parquet')
    if not (os.path.exists(fm) and os.path.exists(fi)): pytest.skip('sem a marcação de 22/12')
    M = pd.read_csv(fm, dtype={'cnpj': str, 'degrau': str}); P = pd.read_parquet(fi)
    if 'pd_grau' in M: pytest.skip('a marcação de 22/12 já foi regravada com a PD implícita')
    N = pdi.anexa(M.rename(columns={'pd_12m': 'pd_grau'}), P, CAL)
    antigas = [c for c in M.columns if c != 'pd_12m']
    pd.testing.assert_frame_equal(N[antigas], M[antigas])
    pd.testing.assert_series_equal(N.pd_grau, M.pd_12m, check_names=False)
    im = [mc.iminencia(x) for x in N.merge(P[['papel', 'em_default', 'rj_estudo']].drop_duplicates('papel'), on='papel', how='left').to_dict('records')]
    assert [a for a, _, _ in im] == M.iminencia_default.astype(bool).tolist()
    assert N.pd_12m.notna().any() and N.pd_12m[~N.degrau.isin(pdi.DEGRAUS_MERCADO)].isna().all()

def _emissor(pds, pct=None, papeis='ABCD'):
    n = len(pds)
    return pd.DataFrame(dict(papel=list(papeis[:n]), pd_12m=pds, pd_p_inf=pds, pd_p_sup=pds, pd_p_alfabeta=pds, spread_bps=[100.0] * n, volume_janela=[1.0] * (n - 1) + [100.0], pd_flags=[''] * n,
                             pct_par=pct or [100.0] * n, default_origem=[np.nan] * n))

def test_papel_discrepante_e_unico():
    a = pdi.agrega(_emissor([0.010, 0.012, 0.50]))      # o de maior volume é o discrepante
    assert a['n'] == 2 and a['pd'] < 0.02 and [p for p, _ in a['excluidos']] == ['C'] and 'papel_discrepante' in a['flags']
    assert pdi.agrega(_emissor([0.010, 0.029, 0.010]))['excluidos'] == []                      # menos de 3 vezes
    assert [p for p, _ in pdi.agrega(_emissor([0.010, 0.012], pct=[100.0, 65.0]))['excluidos']] == ['B']
    assert pdi.agrega(_emissor([0.010, 0.012], pct=[60.0, 65.0]))['excluidos'] == []           # tirar todos: ninguém sai
    u = pdi.agrega(_emissor([0.80], pct=[36.0])); assert u['n'] == 1 and u['excluidos'] == [] and u['flags'] == 'papel_unico'
    assert 'sem C (PD 50,000%' in sinais.motivo_s4(a, 'G1')

def test_correcao_manual_do_snd(tmp_path):
    from aplicacoes import debentures as db
    snd = pd.DataFrame(dict(papel=['CESE11', 'X'], juros_cada=[np.nan, np.nan], juros_unidade=['', '']))
    y = db.aplica_manual_snd(snd, DATA)
    assert y.juros_cada[0] == 6 and y.juros_unidade[0] == 'MES' and np.isnan(y.juros_cada[1])
    f = tmp_path / 'm.csv'; f.write_text('papel,campo,valor,responsavel,data,justificativa\nCESE11,juros_cada,6,,2018-04-18,x\n', encoding='utf-8')
    with pytest.raises(ValueError): db.aplica_manual_snd(snd, DATA, str(f))
