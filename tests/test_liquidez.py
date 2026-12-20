"""Filtro de liquidez: preço parado sai da rodada diária como "sem cotação"; cobertura baixa só marca."""
import json, os, sys
import numpy as np, pandas as pd, pytest
BASE = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(BASE, 'src')); sys.path.insert(0, os.path.join(BASE, 'tools'))
import kmv_nucleo as nuc

PAR = dict(pregoes_sem_negocio=10, janela_liquidez=252, cobertura_min=0.60)
CAL = pd.bdate_range('2025-01-02', periods=260).values

def test_parametros_vem_do_csv():
    assert nuc.le_liquidez() == PAR

def test_sem_negocio_nos_ultimos_pregoes():
    assert nuc.sem_negocio(CAL[:-10], CAL, PAR) and not nuc.sem_negocio(CAL[:-9], CAL, PAR) and nuc.sem_negocio([], CAL, PAR)

def test_cobertura_abaixo_do_minimo():
    n = int(np.ceil(0.6 * 252))
    assert nuc.sigma_pouco_confiavel(CAL[-(n - 1):], CAL, PAR) and not nuc.sigma_pouco_confiavel(CAL[-n:], CAL, PAR)

# ------------------------------------------------------------------ dados reais (só onde há work/ e o COTAHIST baixado)
D = '2026-12-17'
tem_dados = all(os.path.exists(os.path.join(BASE, *p)) for p in (('work', 'tickers.csv'), ('data', 'cotahist', 'raw', 'COTAHIST_A2026.ZIP'),
                                                               ('saida', 'historico', f'precos_{D}.parquet')))

@pytest.mark.skipif(not tem_dados, reason='precisa de work/ e data/cotahist/raw/')
def test_data_base_17_12(tmp_path):
    import compara_fontes_precos as c
    py = c.precos_yahoo(D); H = c.le_resultado(D); tk = c.tickers_empresa()
    extra = set(tk.ticker[tk.cnpj.isin(H.cnpj[H.motivo_exclusao == 'sem cotação'])])
    B = c.roda_motor(D, c.precos_cotahist(D, set(py.ticker) | extra)[0], str(tmp_path / 'b'))
    for t in ('NEOE3', 'PTNT4', 'EMAE4', 'ZAMP3'):
        cnpj = tk.cnpj[tk.ticker == t].iloc[0]; x = B[B.cnpj == cnpj].iloc[0]
        assert (x.status, x.motivo_exclusao) == ('excluída', 'sem cotação'), t
    # fonte=yahoo: só saem as analisadas sem nenhum negócio nos últimos 10 pregões
    A = c.roda_motor(D, py, str(tmp_path / 'a'))
    antes, depois = set(H.cnpj[H.status == 'analisada']), set(A.cnpj[A.status == 'analisada'])
    N = py[py.volume > 0].assign(date=lambda x: pd.to_datetime(x.date)); pregoes = np.sort(N.date.unique())
    paradas = {x for x in antes if nuc.sem_negocio(N.date[N.ticker.isin(tk.ticker[tk.cnpj == x])].values, pregoes, PAR)}
    assert depois == antes - paradas

def test_base_da_protecao_de_rodada_ignora_quem_ja_estava_parado(tmp_path):
    import qualidade as q
    d = pd.bdate_range('2026-01-02', periods=30)
    P = pd.concat([pd.DataFrame(dict(ticker='VIVA3', date=d.date, volume=1)), pd.DataFrame(dict(ticker='PARA3', date=d[:5].date, volume=1))])
    P.to_parquet(tmp_path / f'precos_{d[-1]:%Y-%m-%d}.parquet')
    R = pd.DataFrame(dict(cnpj=['1', '2', '3'], status=['analisada', 'analisada', 'excluída'], ticker=['VIVA3', 'PARA3', None], tickers_preco=['VIVA3', 'PARA3', None]))
    assert q.comparaveis(R, str(tmp_path), f'{d[-1]:%Y-%m-%d}') == {'1'} and q.comparaveis(R, str(tmp_path), '2000-01-01') == {'1', '2'}
