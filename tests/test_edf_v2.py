"""Testes do estudo da EDF v2: estimadores de volatilidade, passivos operacionais fora do ponto de default e avaliação das variantes."""
import os, sys
import numpy as np, pandas as pd, pytest
RAIZ = os.path.join(os.path.dirname(__file__), '..')
for p in ('src', 'tools'): sys.path.insert(0, os.path.join(RAIZ, p))
import avalia_edf_v2 as av, estudo_edf_v2 as es, kmv_nucleo as nuc, merton

def test_estimadores_de_volatilidade():
    x = np.random.default_rng(1).normal(0, 0.02, 20000)
    assert nuc.vol_robusta(x) == pytest.approx(0.02, rel=0.03) and nuc.vol_ewma(x, 0.9999) == pytest.approx(0.02, rel=0.03)
    y = np.r_[x[:259], 0.9]; assert nuc.vol_robusta(y) < 1.05 * nuc.vol_robusta(x[:259]) and np.std(y) > 2 * np.std(x[:259])     # um salto não move o MAD
    z = np.r_[np.zeros(8), 0.1, -0.1]; assert nuc.vol_robusta(z) == pytest.approx(np.std(z, ddof=1))      # MAD nulo: desvio-padrão

def test_estimador_vale_na_iteracao_e_o_padrao_nao_muda():
    r = np.random.default_rng(2).normal(0, 0.02, 260); r[100] = 0.45; E = 1e9 * np.exp(np.cumsum(r)); sE = np.std(r, ddof=1) * np.sqrt(252)
    V0, s0, _ = merton.kmv_iter(E, 1e9, sE, 0.1); V1, s1, _ = merton.kmv_iter(E, 1e9, sE, 0.1, vol=None); assert s0 == s1 and (V0 == V1).all()
    V2, s2, _ = merton.kmv_iter(E, 1e9, sE, 0.1, vol=nuc.vol_robusta); assert s2 < 0.8 * s0
    assert s2 == pytest.approx(nuc.vol_robusta(np.diff(np.log(V2))) * np.sqrt(252), abs=1e-5)

def test_newton_igual_a_bissecao():
    E = np.array([1e6, 5e8, 3e10])
    for s in (0.06, 0.3, 1.2): assert es.inv_V_newton(E, 1e9, s, 0.13) == pytest.approx(merton.inv_V_vec(E, 1e9, s, 0.13), rel=1e-9)

def test_passivos_operacionais():
    L = pd.DataFrame([('2.01.01', 'obrigacoes sociais e trabalhistas', 10), ('2.01.02', 'fornecedores', 100), ('2.01.02.01.01', 'fornecedores nacionais', 70), ('2.01.02.01.03', 'fornecedores risco sacado', 30),
                      ('2.01.03', 'obrigacoes fiscais', 5), ('2.01.04', 'emprestimos e financiamentos', 500), ('2.01.05.02.04', 'adiantamento de clientes', 7), ('2.01.05.02.05', 'fornecedores - convenio', 9),
                      ('2.01.05.02.06', 'passivo de arrendamento', 11), ('2.02.02.02.03', 'impostos e contribuicoes a recolher', 3), ('2.02.03', 'tributos diferidos', 50)], columns=['cd', 'ds', 'valor'])
    W = es.soma_operacional(L.assign(cnpj='x', dt_refer='2025-12-31', versao=1, tipo='con')).iloc[0]
    assert (W.OP_PC, W.OP_PNC, W.SACADO) == (10 + 100 - 30 + 5 + 7, 3, 30 + 0)      # o convênio em Outros já está fora do operacional

def test_dp_operacional_tem_piso_e_nao_passa_do_atual():
    b = pd.Series(dict(PC=100.0, PNC=40.0, OP_PC=60.0, OP_PNC=10.0)); assert es.dp_atual(b) == 120 and es.dp_oper(b) == 55
    assert es.dp_oper(pd.Series(dict(PC=100.0, PNC=0.0, OP_PC=100.0, OP_PNC=0.0))) == pytest.approx(1.0)

def test_mapa_isotonico_e_tendencia():
    rng = np.random.default_rng(3); dd = rng.uniform(-1, 8, 4000); y = (rng.random(4000) < 1 / (1 + np.exp(2.5 + 0.6 * dd))).astype(float); f = av.mapa('iso', dd, y, np.arange(4000)); p = f(np.linspace(-3, 12, 200))
    assert (np.diff(p) <= 0).all() and p.min() >= 0.0005
    T = pd.DataFrame(dict(razao=[4, 2, 1, .5], papeis=[20, 20, 20, 20]), index=['G1', 'G2', 'G3', 'G4']); assert av.tendencia(T) == pytest.approx(64)

def test_ic_em_blocos_e_mais_largo_e_escolha():
    c = np.repeat(np.arange(100), 20); y = np.isin(c, np.arange(5)).astype(float); lo, hi = av.ic_blocos(y, np.full(2000, 'G7'), c)['G7']; wl, wh = av.mz.wilson(100, 2000)
    assert lo < wl < 0.05 < wh < hi
    R = pd.DataFrame(dict(aceita=[True, True, True, False], auc=[.800, .797, .790, .9], mud_abs_pp=[.3, .1, .0, .0])); assert av.escolhe(R) == 1 and av.escolhe(R.assign(aceita=False)) is None

def test_config_da_versao(tmp_path, monkeypatch):
    import json, versao_edf as ve
    monkeypatch.delenv('KMV_VERSAO_EDF', raising=False); f = tmp_path / 'c.json'
    assert ve.versao_edf() == 'atual' and ve.versao_edf(str(f)) == 'atual'                      # padrão do repositório e sem arquivo
    f.write_text(json.dumps(dict(versao_edf='v2'))); assert ve.versao_edf(str(f)) == 'v2'
    monkeypatch.setenv('KMV_VERSAO_EDF', 'atual'); assert ve.versao_edf(str(f)) == 'atual'
    monkeypatch.setenv('KMV_VERSAO_EDF', 'x')
    with pytest.raises(ValueError): ve.versao_edf()
    assert ve.arquivo('kmv_painel.parquet', 'atual') == 'kmv_painel.parquet' and ve.arquivo('kmv_painel.parquet', 'v2') == 'kmv_painel_v2.parquet'
    assert ve.de(pd.DataFrame(dict(a=[1]))) == 'atual' and ve.de(pd.DataFrame(dict(versao_edf=['v2']))) == 'v2'

def test_ponto_default_operacional():
    import passivo_operacional as po
    b = pd.Series(dict(PC=100.0, PNC=80.0, OP_PC=30.0, OP_PNC=20.0))
    assert po.ponto_default(b, 'atual') == 140 and po.ponto_default(b, 'v2') == 100
    assert po.dp_oper(b.drop(['OP_PC', 'OP_PNC'])) == 140 and po.dp_oper(b.where(b.index != 'OP_PC')) == 130          # sem o detalhe: o atual
    assert po.dp_oper(pd.Series(dict(PC=100.0, PNC=0.0, OP_PC=100.0, OP_PNC=0.0))) == pytest.approx(1.0)              # piso de 1%
    X = po.limita(pd.DataFrame(dict(PC=[10.0, 10.0], PNC=[5.0, 5.0], OP_PC=[12.0, np.nan], OP_PNC=[-1.0, np.nan]))); assert X.OP_PC[0] == 10 and X.OP_PNC[0] == 0 and X.OP_PC.isna()[1]

def test_historico_so_da_mesma_versao(tmp_path):
    """Provisão e sinais: a base lê o painel, as observações mensais e as rodadas anteriores só da versão da data-base."""
    from provisao import pd as pdm
    def res(d, dd, v2):
        R = pd.DataFrame(dict(cnpj=['11222333000181'], empresa='A', setor='S', situacao_emissor='', status='analisada', DD=[dd], EDF=[0.01 * dd]))
        (R.assign(versao_edf='v2') if v2 else R).to_csv(tmp_path / f'resultado_{d}.csv', index=False)
    res('2026-10-01', 1.0, False); res('2026-12-01', 2.0, False); res('2026-12-20', 3.0, True)
    for nome, dd in (('kmv_painel.parquet', 1.0), ('kmv_painel_v2.parquet', 4.0)): pd.DataFrame(dict(cnpj=['11222333000181'], data=pd.Timestamp('2026-09-30'), status='analisada', DD=[dd])).to_parquet(tmp_path / nome)
    B = pdm.carrega_base(str(tmp_path)); p = av.edf.prob(av.edf.carrega_calibragem()['modelos']['A'], pd.DataFrame(dict(DD=[4.0], zem=np.nan)))[0]
    assert B.data == '2026-12-20' and B.edf_ant.empty and B.mensal.empty and B.painel.EDF.tolist() == pytest.approx([p])
    A = pdm.carrega_base(str(tmp_path), '2026-12-01'); assert len(A.edf_ant) == 1 and len(A.mensal) == 1 and A.painel.EDF.iloc[0] != pytest.approx(p)
