"""Testes do painel trimestral do KMV (src/kmv_painel.py): reprodução do kmv.py numa companhia sintética, point-in-time do balanço e episódio de default em curso."""
import os, subprocess, sys
import numpy as np, pandas as pd, pytest
RAIZ = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(RAIZ, 'src'))
import kmv_painel as kp

CNPJ = '11.111.111/0001-11'

def sintetico(n=300, fim='2021-06-30', seed=7):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range(end=fim, periods=n)
    close = 20 * np.exp(np.cumsum(0.0004 + 0.022 * rng.standard_normal(n)))
    ibov = 100000 * np.exp(np.cumsum(0.0003 + 0.012 * rng.standard_normal(n)))
    return d, close, ibov

def test_reproduz_o_kmv_diario(tmp_path):
    """Uma companhia sintética (preço, balanço e quantidade conhecidos): o painel na última data dá o mesmo E, V, σ_V, DD, PD_RN e PD_RW que python src/kmv.py."""
    d, close, ibov = sintetico()
    w = tmp_path / 'w'; w.mkdir()
    pd.DataFrame(dict(ticker='TEST3', date=d, close=close, adjclose=close, volume=1e6)).to_csv(w / 'precos.csv', index=False)
    pd.DataFrame(dict(date=d, close=ibov)).to_csv(w / 'ibov.csv', index=False)
    PC, PNC, PL, QT = 5e9, 4e9, 8e9, 5e8
    pd.DataFrame([dict(cnpj=CNPJ, nome_fca='TESTE', tickers='TEST3', DENOM_SOCIAL='TESTE SA', DENOM_COMERC='TESTE', SETOR_ATIV='Industria', SIT='ATIVO', SIT_EMISSOR='FASE OPERACIONAL',
                       dt_bal='2021-03-31', fonte='ITR', PC=PC, PNC=PNC, PL=PL, qt_on=QT, qt_pn=0.0)]).to_csv(w / 'empresas.csv', index=False)
    pd.DataFrame([dict(cnpj=CNPJ, Nome_Empresarial='TESTE', ticker='TEST3', classe='ON', Segmento='x', qtd_on_unit=np.nan, qtd_pn_unit=np.nan)]).to_csv(w / 'tickers.csv', index=False)
    pd.DataFrame([dict(cnpj=CNPJ, dt_refer='2020-12-31', qt_total=QT), dict(cnpj=CNPJ, dt_refer='2021-03-31', qt_total=QT)]).to_csv(w / 'qtd_historico.csv', index=False)
    cdi = 10.0
    subprocess.run([sys.executable, os.path.join(RAIZ, 'src', 'kmv.py'), str(w), str(w / 'precos.csv'), str(cdi), str(w / 'ibov.csv'), '0.05'], check=True, capture_output=True)
    R = pd.read_csv(w / 'resultado.csv').iloc[0]; assert R.status == 'analisada'
    # painel: mesma companhia, mesma data (última), mesmas entradas
    t = d[-1]; cal = d[-260:].values
    Bc = pd.DataFrame([dict(dt_refer=pd.Timestamp('2020-12-31'), dt_receb=pd.Timestamp('2021-03-01'), qt_on=QT, qt_pn=0.0),
                       dict(dt_refer=pd.Timestamp('2021-03-31'), dt_receb=pd.Timestamp('2021-05-10'), qt_on=QT, qt_pn=0.0)])
    Q, esc = kp.serie_quantidades(Bc, pd.DataFrame(columns=['avail', 'ds', 'qt_on', 'qt_pn']), [], np.nan, PL, float(close[-1]))
    px = pd.DataFrame(dict(ticker='TEST3', date=d[-260:], close=close[-260:], volume=1e6))
    tk = pd.DataFrame([dict(ticker='TEST3', classe='ON', qtd_on_unit=np.nan, qtd_pn_unit=np.nan)])
    o = kp.estima(cal, px, tk, Q[Q.avail <= t], esc, PL, PC + 0.5 * PNC, np.log(1 + cdi / 100), cdi, pd.Series(ibov, index=d))
    assert o['motivo'] is None
    for kmv_col, col in (('E', 'E'), ('sigma_E', 'sigma_E'), ('V', 'V'), ('sigma_V', 'sigma_V'), ('DD', 'DD'), ('PD_RN', 'PD_RN'), ('DD_RW', 'DD_RW'), ('PD_RW', 'PD_RW'), ('beta_V', 'beta_V')):
        assert o[col] == pytest.approx(R[kmv_col], rel=1e-9), col
    assert o['metodo'] == R['metodo']

def contexto_sintetico():
    d, close, ibov = sintetico(n=700, fim='2020-12-31')
    Bc = pd.DataFrame([dict(cnpj=CNPJ, dt_refer=pd.Timestamp('2020-03-31'), dt_receb=pd.Timestamp('2020-05-15'), PC=1e9, PNC=1e9, PL=8e9, qt_on=5e8, qt_pn=0.0),
                       dict(cnpj=CNPJ, dt_refer=pd.Timestamp('2020-06-30'), dt_receb=pd.Timestamp('2020-08-14'), PC=9e9, PNC=1e9, PL=8e9, qt_on=5e8, qt_pn=0.0)])
    I = pd.DataFrame([dict(cnpj=CNPJ, ticker='TEST3', inicio=pd.Timestamp('2000-01-01'), fim=pd.Timestamp('2030-01-01'))])
    TK = pd.DataFrame([dict(cnpj=CNPJ, ticker='TEST3', classe='ON', qtd_on_unit=np.nan, qtd_pn_unit=np.nan)])
    PX = {'TEST3': pd.DataFrame(dict(close=close, volume=1e6, split=0.0), index=pd.DatetimeIndex(d, name='date'))}
    cdi = pd.Series(10.0, index=pd.date_range('2018-01-01', '2021-01-01'))
    return kp.Contexto(Bc, I, TK, PX, pd.Series(ibov, index=d), cdi, pd.DataFrame(columns=['cnpj', 'avail', 'ds', 'qt_on', 'qt_pn']), pd.Series(dtype=float), ['2020-06-30', '2020-09-30'])

def test_point_in_time_do_balanco():
    """Balanço recebido depois de t não entra: em 30/06/2020 vale o de 31/03 (recebido em maio), mesmo com o de 30/06 (recebido em agosto) já existindo; em 30/09 vale o de 30/06."""
    L = kp.processa_empresa(contexto_sintetico(), CNPJ).set_index('data')
    assert L.loc['2020-06-30', 'dt_refer'] == pd.Timestamp('2020-03-31') and L.loc['2020-06-30', 'DP'] == pytest.approx(1.5e9)
    assert L.loc['2020-09-30', 'dt_refer'] == pd.Timestamp('2020-06-30') and L.loc['2020-09-30', 'DP'] == pytest.approx(9.5e9)
    assert (L.status == 'analisada').all()

def test_sem_balanco_recebido_ate_t():
    ctx = contexto_sintetico(); ctx.datas = [pd.Timestamp('2020-04-30')]
    L = kp.processa_empresa(ctx, CNPJ)
    assert L.iloc[0].motivo == 'sem balanço' and L.iloc[0].status == 'excluída'

def test_episodio_aberto_sai_da_amostra():
    """Companhia em episódio de default em curso em t sai da amostra daquela data; o default em 12 meses vem da base limpa e é NaN quando a janela passa da data-base."""
    P = pd.DataFrame(dict(cnpj=['A', 'A', 'A', 'A', 'B'], data=pd.to_datetime(['2020-03-31', '2020-06-30', '2021-06-30', '2021-12-31', '2020-06-30']), DD=1.0))
    EP = pd.DataFrame(dict(cnpj=['A', 'A'], data=pd.to_datetime(['2020-04-15', '2020-09-01'])))     # default em abril/2020 e documento de continuação em setembro/2020
    D = pd.DataFrame(dict(cnpj=['A', 'B'], data=pd.to_datetime(['2020-04-15', '2021-03-10'])))
    A, n_ep = kp.monta_amostra(P, D, EP, '2022-12-31')
    # 30/06/2020 e 30/06/2021 de A estão em episódio (a continuação de 01/09/2020 vale por 365 dias); 31/12/2021 já não
    assert sorted(zip(A.cnpj, A.data.dt.strftime('%Y-%m-%d'))) == [('A', '2020-03-31'), ('A', '2021-12-31'), ('B', '2020-06-30')]
    assert n_ep.loc['2020-06-30'] == 1 and n_ep.loc['2021-06-30'] == 1 and n_ep.loc['2020-03-31'] == 0
    a = A.set_index(['cnpj', A.data.dt.strftime('%Y-%m-%d')]).default_12m
    assert a[('A', '2020-03-31')] == 1.0 and a[('B', '2020-06-30')] == 1.0 and a[('A', '2021-12-31')] == 0.0
    A2, _ = kp.monta_amostra(P, D, EP, '2021-12-30')        # data-base antes de t + 12 meses: sem rótulo
    assert np.isnan(A2.set_index(['cnpj', A2.data.dt.strftime('%Y-%m-%d')]).default_12m[('A', '2021-12-31')])

def test_datas_trimestrais():
    d = kp.datas_trimestrais()
    assert d[0] == pd.Timestamp('2010-03-31') and d[-1] == pd.Timestamp('2026-09-30') and len(d) == 67

def _lote_falso(tickers, start, end, **kw):
    """download do yfinance simulado: PETR4 tem preço (com um split), VAZIO4 não."""
    d = pd.bdate_range('2009-01-02', periods=5, name='Date')
    base = pd.DataFrame({'Open': 1.0, 'High': 1.0, 'Low': 1.0, 'Close': [10.0, 10, 11, 11, 12], 'Adj Close': 9.0, 'Volume': 100.0, 'Dividends': 0.0, 'Stock Splits': [0, 0, 0, 2.0, 0]}, index=d)
    vazio = pd.DataFrame({c: np.nan for c in base.columns}, index=d)
    return pd.concat({t: (base if t == 'PETR4.SA' else vazio) for t in tickers}, axis=1)

def test_download_de_precos_e_retomavel(tmp_path):
    """Primeiro download grava um parquet por ticker (com a coluna de splits) e marca o sem preço; a segunda chamada não baixa nada (retomada)."""
    chamadas = []
    def dl(*a, **k): chamadas.append(a[0]); return _lote_falso(*a, **k)
    kp.baixa_precos_hist(['PETR4', 'VAZIO4'], str(tmp_path), '2026-10-05', download=dl, pausa=0, log=lambda *a: None)
    P = pd.read_parquet(tmp_path / 'PETR4.parquet'); assert len(P) == 5 and P.split.sum() == 2.0 and (tmp_path / 'VAZIO4.vazio').exists()
    kp.baixa_precos_hist(['PETR4', 'VAZIO4'], str(tmp_path), '2026-10-05', download=dl, pausa=0, log=lambda *a: None)
    assert len(chamadas) == 1                                  # nada a baixar na segunda vez
    assert list(kp.le_precos_hist(str(tmp_path), ['PETR4', 'VAZIO4'])) == ['PETR4']

def test_cdi_sgs_em_cache_e_conversao(tmp_path):
    js = lambda u: b'[{"data":"02/01/2020","valor":"4.40"},{"data":"03/01/2020","valor":"4.41"}]'
    S = kp.cdi_sgs4389(str(tmp_path), '2020-01-10', get=js)
    assert kp.cdi_em(S, '2020-01-02') == 4.40 and kp.cdi_em(S, '2020-06-01') == 4.41 and (tmp_path / 'cdi_4389.csv').exists()
    assert np.log(1 + kp.cdi_em(S, '2020-01-03') / 100) == pytest.approx(0.043161, abs=1e-5)   # taxa contínua = ln(1 + CDI)

def test_quantidade_na_base_pos_split_e_fre():
    """Quantidade informada antes de um grupamento (1:10) é levada à base pós-split; antes de 2020 vale a FRE (avail = quando passa a valer)."""
    fre = pd.DataFrame(dict(avail=pd.to_datetime(['2014-05-01']), ds=pd.to_datetime(['2014-05-01']), qt_on=[1e9], qt_pn=[0.0]))
    Bc = pd.DataFrame(dict(dt_refer=pd.to_datetime(['2021-03-31']), dt_receb=pd.to_datetime(['2021-05-10']), qt_on=[1e8], qt_pn=[0.0]))
    Q, esc = kp.serie_quantidades(Bc, fre, [(pd.Timestamp('2018-01-10'), 0.1)], np.nan, 1e9, 10.0)
    assert list(Q.fonte) == ['FRE', 'ITR/DFP'] and Q.q.iloc[0] == pytest.approx(1e8) and Q.q.iloc[1] == pytest.approx(1e8)
