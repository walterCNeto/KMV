"""Testes da v2b em paralelo: reverse factoring como dívida, chave de configuração, arquivo da rodada fora dos globs do resultado oficial e monitoramento semanal."""
import glob, json, os, sys
import numpy as np, pandas as pd
RAIZ = os.path.join(os.path.dirname(__file__), '..')
for p in ('src', 'tools'): sys.path.insert(0, os.path.join(RAIZ, p))
import edf, migracao, monitora_v2b as mo, paralelo_v2b as pv, passivo_operacional as po, qualidade, versao_edf as ve

def test_reverse_factoring_fica_no_ponto_de_default():
    nomes = ['fornecedores - reverse factoring', 'fornecedores risco sacado', 'fornecedores forfait', 'fornecedores - convenio', 'fornecedores - acordos de financiamento', 'fornecedores - fidc', 'cessao com credito fornecedores']
    for base in ('2.01.02.01.', '2.01.05.02.', '2.02.02.02.'):
        L = pd.DataFrame(dict(cd=[f'{base}{i:02d}' for i in range(1, len(nomes) + 1)], ds=nomes, valor=1.0))
        assert not (po.classifica(L.cd, L.ds) == 'operacional').any(), base
    L = pd.DataFrame([('2.01.02', 'fornecedores', 100), ('2.01.02.03', 'risco sacado', 30), ('2.01.02.03.01', 'risco sacado nacional', 30), ('2.01.05.02.06', 'fornecedores - reverse factoring', 9)], columns=['cd', 'ds', 'valor'])
    W = po.soma_operacional(L.assign(cnpj='x', dt_refer='2026-09-30', versao=1, tipo='con')).iloc[0]
    assert (W.OP_PC, W.COM_PC, W.SACADO) == (70, 70, 30)      # o filho do item já financeiro não desconta de novo

def test_chave_do_paralelo(tmp_path, monkeypatch):
    monkeypatch.delenv('KMV_VERSAO_EDF', raising=False); monkeypatch.delenv('KMV_PARALELO_V2B', raising=False); f = tmp_path / 'c.json'
    f.write_text(json.dumps(dict(versao_edf='atual'))); assert not ve.paralelo(str(f))
    f.write_text(json.dumps(dict(versao_edf='atual', paralelo_v2b=True))); assert ve.paralelo(str(f))
    monkeypatch.setenv('KMV_PARALELO_V2B', '0'); assert not ve.paralelo(str(f))
    monkeypatch.setenv('KMV_PARALELO_V2B', '1'); f.write_text(json.dumps(dict(versao_edf='v2b'))); assert not ve.paralelo(str(f))
    assert ve.versao_edf() == 'atual'

def test_calculo_sem_estresse_e_sem_comercial_fica_com_a_dd_oficial():
    R = pd.DataFrame(dict(cnpj=['1', '2'], ticker=['AAAA3', 'BBBB3'], status='analisada', DD=[5.0, 0.5], EDF=[0.004, 0.05]))
    C = pd.DataFrame(dict(cnpj=['1', '2'], PC=10.0, PNC=0.0, PL=[1.0, -1.0], COM_PC=[0.0, 5.0], COM_PNC=0.0))
    E = pd.DataFrame(dict(cnpj=pd.Series([], dtype=str), data=pd.Series([], dtype='datetime64[ns]')))
    X = pv.calcula(R, C, dict(data=pd.Timestamp('2026-12-23'), r=0.1, series={}), E, edf.carrega_calibragem(), migracao.carrega_escala())
    assert X.DD.tolist() == [5.0, 0.5] and 'pl_negativo' in X.sinal_estresse[1] and set(pv.COLUNAS) <= set(X)
    assert len(pv.resumo(X, migracao.carrega_escala(), '2026-12-23', 1.0)) == 3

def _grava(d, data, edf_atual, edf_v2b):
    esc = migracao.carrega_escala(); cn = [f'{i}' for i in range(len(edf_atual))]
    pd.DataFrame(dict(cnpj=cn, status='analisada', EDF=edf_atual)).to_csv(d / f'resultado_{data}.csv', index=False)
    pd.DataFrame(dict(cnpj=cn, ticker=cn, DD=1.0, EDF=edf_v2b, grau=migracao.edf_para_grau(edf_v2b, esc), sinal_estresse='', grau_atual=migracao.edf_para_grau(edf_atual, esc))).to_csv(d / f'resultado_v2b_{data}.csv', index=False)

def test_monitoramento_semanal(tmp_path):
    _grava(tmp_path, '2026-12-30', [0.05, 0.003, 0.0005], [0.05, 0.0015, 0.0005]); _grava(tmp_path, '2027-01-08', [0.05, 0.003, 0.003], [0.05, 0.003, 0.0005])
    D = pd.DataFrame(dict(cnpj=['0', '1'], data_evento=['2027-01-05', '2026-12-29']))
    T = mo.monitora(mo.retratos(str(tmp_path)), D, migracao.carrega_escala(), '2027-01-12')
    assert T.defaults_semana.tolist() == [1, 0] and T.defaults_acum.tolist() == [1, 1] and T.auc_atual[0] == 1.0
    assert T.melhoram.tolist() == [1, 1] and T.trocam_atual[1] == 1 and T.trocam_v2b[1] == 1
    assert qualidade.ultima_rodada(str(tmp_path))[0] == '2027-01-08' and len(glob.glob(str(tmp_path / 'resultado_????-??-??.csv'))) == 2
