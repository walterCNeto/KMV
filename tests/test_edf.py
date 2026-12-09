"""Calibragem DD→EDF (src/edf.py): logística, piso, divisão fora do tempo, monotonicidade, aplicação na rodada, divergências e a seção do app."""
import glob, os, sys
import numpy as np, pandas as pd, pytest

BASE = os.path.join(os.path.dirname(__file__), '..'); HIST = os.path.join(BASE, 'saida', 'historico')
sys.path.insert(0, os.path.join(BASE, 'src'))
import edf, kmv_nucleo as nuc

def _sintetico(n=40000, a=-3.0, b=-0.8, g=-0.3, seed=1, anos=(2011, 2024)):
    """Amostra companhia × trimestre sintética com default gerado por logit(p) = a + b·DD + g·Z (Z correlacionado ao DD)."""
    rng = np.random.default_rng(seed)
    dd = rng.normal(3.0, 2.5, n); zem = 0.3 * dd + rng.normal(4.0, 1.5, n); p = 1 / (1 + np.exp(-(a + b * np.clip(dd, -2, 10) + g * zem)))
    import kmv_painel as kp; datas = kp.datas_trimestrais(f'{anos[0]}-03-31', f'{anos[1]}-12-31')
    return pd.DataFrame(dict(cnpj=[f'c{i % 800}' for i in range(n)], data=rng.choice(datas, n), DD=dd, zem=zem, y=(rng.random(n) < p).astype(float)))

def test_logistica_recupera_coeficientes_sinteticos():
    d = _sintetico(); mA = edf.logit(np.clip(d.DD.values, edf.DD_MIN, edf.DD_MAX)[:, None], d.y.values, d.cnpj.values)
    X = np.column_stack([np.clip(d.DD.values, edf.DD_MIN, edf.DD_MAX), d.zem.values]); mB = edf.logit(X, d.y.values, d.cnpj.values)
    assert mB['convergiu'] and mA['convergiu']
    verdadeiro = np.array([-3.0, -0.8, -0.3])
    assert np.all(np.abs(mB['coef'] - verdadeiro) < 4 * mB['se']), (mB['coef'], mB['se'])     # dentro de 4 erros-padrão
    assert np.all(np.abs(mB['coef'] - verdadeiro) < [0.25, 0.08, 0.1])
    assert np.all(mB['se'] > 0) and mB['grupos'] == 800
    # o modelo A omite o Z correlacionado: o coeficiente do DD absorve parte do efeito (mais negativo que −0,8)
    assert mA['coef'][1] < -0.8

def test_erro_padrao_agrupado_maior_com_efeito_de_companhia():
    """Com efeito fixo de companhia (observações da mesma companhia repetem o resultado), o EP agrupado excede o EP ingênuo."""
    rng = np.random.default_rng(3); G, T = 300, 20
    cia = np.repeat(np.arange(G), T); u = np.repeat(rng.normal(0, 1.2, G), T); dd = rng.normal(3, 2, G * T) + 0 * u
    y = (rng.random(G * T) < 1 / (1 + np.exp(-(-3 - 0.5 * dd + u)))).astype(float)
    ag = edf.logit(dd[:, None], y, cia); ing = edf.logit(dd[:, None], y, np.arange(G * T))
    assert ag['se'][1] > ing['se'][1]

def test_piso_da_edf_aplicado():
    mod = dict(modelo='A', coef=[-3.0, -0.9], zem_limites=None)
    d = pd.DataFrame(dict(DD=[-5.0, 0.0, 5.0, 10.0, 50.0], zem=np.nan)); p = edf.prob(mod, d)
    assert p.min() >= edf.EDF_PISO and p[-1] == edf.EDF_PISO and p[-2] == edf.EDF_PISO         # DD alto: piso de 0,05%
    assert edf.EDF_PISO == 0.0005
    assert p[0] == p[0] and p[0] < 1                                                           # DD = −5 é winsorizado em −2
    assert edf.prob(mod, pd.DataFrame(dict(DD=[-5.0], zem=np.nan)))[0] == edf.prob(mod, pd.DataFrame(dict(DD=[-2.0], zem=np.nan)))[0]
    assert np.isnan(edf.prob(mod, pd.DataFrame(dict(DD=[np.nan], zem=np.nan)))[0])

def test_edf_monotona_decrescente_no_dd():
    d = _sintetico(n=20000)
    m = edf.ajusta(d, 'A'); assert m['coef'][1] < 0
    g = pd.DataFrame(dict(DD=np.linspace(-6, 15, 400), zem=np.nan)); p = edf.prob(m, g)
    assert np.all(np.diff(p) <= 1e-15)
    ix, iy = edf.isotonica(edf.wins_dd(d.DD), d.y.values); assert np.all(np.diff(iy) <= 1e-12) and len(ix) == len(iy)
    mB = edf.ajusta(d, 'B'); gz = pd.DataFrame(dict(DD=np.linspace(-6, 15, 400), zem=3.0)); assert np.all(np.diff(edf.prob(mB, gz)) <= 1e-15)   # B, com Z fixo

def test_fora_do_tempo_sem_vazamento():
    d = _sintetico(n=60000)
    oot, res, dA, dB, _ = edf.fora_do_tempo(d, '2019-12-31')
    corte = pd.Timestamp('2019-12-31'); tr = d[d.data + pd.DateOffset(months=12) <= corte]; te = d[d.data > corte]
    assert oot['n_treino'] == len(tr) and oot['n_teste'] == len(te) and len(tr) and len(te)
    assert pd.Timestamp(oot['ultima_data_treino']) + pd.DateOffset(months=12) <= corte < pd.Timestamp(oot['primeira_data_teste'])
    # nenhum rótulo do treino depende de informação posterior ao corte; e o treino não enxerga o teste: trocar os rótulos do teste não muda os coeficientes
    d2 = d.copy(); d2.loc[d2.data > corte, 'y'] = 1 - d2.loc[d2.data > corte, 'y']
    _, res2, *_ = edf.fora_do_tempo(d2, '2019-12-31')
    assert res['A']['coef'] == res2['A']['coef'] and res['B']['coef'] == res2['B']['coef']
    # e a estimação recupera o processo gerador
    assert abs(res['B']['coef'][1] + 0.8) < 0.15
    assert 0.5 < oot['A']['auc'] <= 1 and oot['A']['brier'] < oot['A']['brier_base'] + 1e-4
    assert len(dA) == 10 and dA.n.sum() == len(te) and abs(dA.defaults.sum() - te.y.sum()) < 1e-9

def test_aplica_na_rodada_flag_e_modelo_b():
    cal = dict(modelos=dict(A=dict(modelo='A', coef=[-3.0, -0.9], zem_limites=None), B=dict(modelo='B', coef=[-3.0, -0.8, -0.3], zem_limites=[0.0, 8.0])), dd_observado=[-3.0, 12.0])
    R = pd.DataFrame(dict(cnpj=['a', 'b', 'c', 'd'], DD=[1.0, 20.0, np.nan, -6.0], status=['analisada', 'analisada', 'excluída', 'analisada']))
    O = edf.aplica(R, cal, pd.Series({'a': 4.0, 'b': np.nan, 'd': 1.0}))
    assert O.EDF.notna().tolist() == [True, True, False, True] and O.EDF_DD_Z.notna().tolist() == [True, False, False, True]   # B só onde há Z″-EM
    assert O.edf_flag.tolist() == ['', edf.SINAL, '', edf.SINAL]
    assert O.EDF.iloc[0] > O.EDF.iloc[1]
    assert O.edf_dd_baixo.tolist() == ['', '', '', 'DD < 1: o modelo A subestima a taxa observada'] and R.DD.iloc[0] >= edf.DD_BAIXO   # DD < 1 só no último (e DD = 1 não marca)
    assert edf.aplica(R, cal).EDF_DD_Z.isna().all()                                            # sem Z″-EM: só o modelo A

def test_divergencias():
    C = pd.DataFrame(dict(cnpj=list('abcdef'), zona_altman_zem=['segura', 'cinzenta', 'distress', 'distress', 'segura', 'cinzenta'], PD_RN=[0.5, 0.3, 0.005, 0.5, 0.001, 0.2], setor='x', altman_zem=5.0))
    D = edf.divergencias(C).set_index('cnpj').divergencia
    assert set(D.index) == {'a', 'b', 'c'} and D['a'].startswith('mercado vê') and D['c'].startswith('balanço em distress')

def test_quantidade_encadeada_nao_escolhe_escala_errada():
    """Americanas: a quantidade varia 35× (diluição de 2024) e a referência fixa (a última) escolhia ×10³ nos trimestres antigos; encadeando, fica em 10^0."""
    ds = pd.to_datetime(['2020-12-31', '2021-06-30', '2022-12-31', '2024-06-30', '2024-09-30']); qs = [5.6e6, 9.0e6, 9.0e6, 9.0e6, 2.0e8]
    fixa = nuc.normaliza_qtd(qs, list(ds), 2.0e8, 5e9, 5.0)[0]; enc = nuc.normaliza_qtd(qs, list(ds), 2.0e8, 5e9, 5.0, encadeia=True)[0]
    assert fixa[0] == pytest.approx(5.6e9)               # comportamento da rodada diária (inalterado)
    assert enc == pytest.approx(qs)                      # painel: sem correção de escala

@pytest.mark.skipif(not os.path.exists(os.path.join(HIST, 'edf_calibragem.json')), reason='sem calibragem: rode run_painel.py')
def test_calibragem_gravada_e_secao_do_app():
    import json
    from streamlit.testing.v1 import AppTest
    J = json.load(open(os.path.join(HIST, 'edf_calibragem.json'), encoding='utf-8'))
    for k in ('periodo', 'n', 'defaults', 'companhias_default', 'data_estimacao', 'edf_piso', 'dd_observado'): assert k in J, k
    for m in 'AB': assert {'coef', 'erro_padrao', 'auc', 'termos'} <= set(J['modelos'][m])
    assert J['modelos']['A']['coef'][1] < 0 and J['edf_piso'] == edf.EDF_PISO
    assert J == json.load(open(os.path.join(BASE, 'src', 'edf_calibragem.json'), encoding='utf-8'))
    at = AppTest.from_file(os.path.join(BASE, 'app.py'), default_timeout=180); at.run(); assert not at.exception, at.exception
    assert any(s.value == 'Calibragem DD→EDF' for s in at.tabs[4].subheader)
    assert len(at.tabs[4].dataframe) >= 4                                                       # resumo, coeficientes, Q/P, fora do tempo, decis
    assert 'EDF_DD_Z' not in at.tabs[1].dataframe[0].value.columns and 'EDF com Z″-EM (%)' not in at.tabs[1].dataframe[0].value.columns   # modelo B fora da Tabela
    at.tabs[7].selectbox(key='esc_diverg').select('Todas').run(); assert not at.exception, at.exception
    at.tabs[7].selectbox(key='esc_diverg').select('Mercado vê risco que o balanço não mostra').run(); assert not at.exception, at.exception


def test_divergencias_vies_e_arquivo(tmp_path):
    C = pd.DataFrame(dict(cnpj=list('abcdefg'), ticker=list('ABCDEFG'), setor=['Energia Elétrica', 'Têxtil', 'Telecomunicações', 'Têxtil', 'Energia Elétrica', 'x', 'x'],
                          zona_altman_zem=['distress', 'distress', 'distress', 'segura', 'segura', 'distress', 'cinzenta'], altman_zem=[3.0, 3.0, -72.8, 6.0, 6.0, 1.0, 5.0],
                          PD_RN=[0.001, 0.002, 0.0, 0.5, 0.4, 0.5, 0.1], EDF=0.01, flags=['', 'ilíquido', '', '', '', '', '']))
    D = edf.grava_divergencias(C, str(tmp_path / 'd.csv')); L = pd.read_csv(tmp_path / 'd.csv').set_index('cnpj')
    assert list(L.columns) == ['tipo', 'ticker', 'setor', 'altman_zem', 'zona_altman_zem', 'PD_RN', 'EDF', 'liquidez', 'vies_escore']
    assert set(L.index) == set('abcde') and L.loc['a', 'vies_escore'] == 'setor de utilidade/energia' and L.loc['c', 'vies_escore'].startswith('balanço atípico')
    assert L.loc['b', 'liquidez'] == 'ilíquido' and pd.isna(L.loc['b', 'vies_escore'])
    assert pd.isna(L.loc['d', 'vies_escore']) and pd.isna(L.loc['e', 'vies_escore'])       # o viés só vale no tipo "balanço em distress"
    assert L.loc['d', 'tipo'] == 'mercado_vê_risco' and L.loc['a', 'tipo'] == 'balanço_distress'

def test_brier_skill_e_ttc_fora_do_tempo():
    d = _sintetico(n=60000); oot, *_ = edf.fora_do_tempo(d, '2019-12-31'); a = oot['A']
    assert a['bss'] == pytest.approx(1 - a['brier'] / a['brier_base']) and a['calibragem_na_media'] == pytest.approx(a['edf_media'] / a['taxa_media'])
    t = oot['ttc']; assert t['edf_media_treino'] == pytest.approx(t['alvo'], abs=1e-6)       # o ajuste iguala a EDF média do treino à taxa do treino
    m = edf.ajusta(d, 'A'); dd, em = edf.ajusta_ttc(m, d, 0.05); assert em == pytest.approx(0.05, abs=1e-6)
