"""Testes da EDF v2b: parte comercial do passivo operacional, sinal de estresse e diferença de AUC por bootstrap em blocos."""
import os, sys
import numpy as np, pandas as pd, pytest
RAIZ = os.path.join(os.path.dirname(__file__), '..')
for p in ('src', 'tools'): sys.path.insert(0, os.path.join(RAIZ, p))
import estresse, estudo_edf_v2b as es, matrizes as mz, passivo_operacional as po

def test_parte_comercial_deixa_os_privilegiados():
    L = pd.DataFrame([('2.01.01', 'obrigacoes sociais e trabalhistas', 10), ('2.01.02', 'fornecedores', 100), ('2.01.02.01.03', 'fornecedores risco sacado', 30), ('2.01.03', 'obrigacoes fiscais', 5),
                      ('2.01.05.02.04', 'adiantamento de clientes', 7), ('2.01.05.02.05', 'impostos sobre adiantamento de clientes', 2), ('2.01.05.02.06', 'salarios e encargos sociais', 4),
                      ('2.02.02.02.01', 'fornecedores de longo prazo', 8), ('2.02.02.02.03', 'parcelamento de tributos', 3)], columns=['cd', 'ds', 'valor'])
    W = po.soma_operacional(L.assign(cnpj='x', dt_refer='2025-12-31', versao=1, tipo='con')).iloc[0]
    assert (W.OP_PC, W.OP_PNC, W.COM_PC, W.COM_PNC) == (10 + 100 - 30 + 5 + 7 + 2 + 4, 8 + 3, 100 - 30 + 7, 8)

def test_dp_sem_comercial_e_limites():
    b = pd.Series(dict(PC=100.0, PNC=40.0, OP_PC=60.0, OP_PNC=10.0, COM_PC=45.0, COM_PNC=6.0))
    assert po.dp_atual(b) == 120 and po.dp_sem_comercial(b) == 72 and po.dp_oper(b) == 55
    assert po.dp_sem_comercial(b.drop(['COM_PC', 'COM_PNC'])) == 120
    X = po.limita(pd.DataFrame(dict(PC=[10.0], PNC=[5.0], OP_PC=[12.0], OP_PNC=[1.0], COM_PC=[11.0], COM_PNC=[-1.0]))); assert X.COM_PC[0] == 10 and X.COM_PNC[0] == 0

def test_sinal_de_estresse(tmp_path):
    f = tmp_path / 'e.csv'
    pd.DataFrame([('1', '2024-01-02', 'pedido_rj', 'False', None), ('2', '2024-01-01', 'pedido_rj', 'False', None), ('3', '2025-06-01', 'waiver_covenant', 'False', None),
                  ('4', '2025-06-01', 'reestruturacao_divida', 'True', None), ('5', '2025-06-01', 'inadimplemento', 'False', 'excluir'), ('6', '2026-01-02', 'pedido_rj', 'False', None)],
                 columns=['cnpj', 'data_entrega', 'categorias', 'terceiro', 'revisao']).to_csv(f, index=False)
    E = estresse.eventos(f); assert sorted(E.cnpj) == ['1', '2', '6']
    X = estresse.sinais(list('12345678'), ['2026-01-01'] * 8, [1, 1, 1, 1, 1, 1, -1, np.nan], [0.001] * 7 + [0.5], E)
    assert X.evento.tolist() == [True] + [False] * 7            # janela (t − 24 meses, t]: o de 01/01/2024 saiu e o de depois de t não conta
    assert X.pl_negativo.tolist() == [False] * 6 + [True, False] and X.g7.tolist() == [False] * 7 + [True] and X.estresse.sum() == 3

def test_bootstrap_da_diferenca_de_auc():
    rng = np.random.default_rng(4); c = np.repeat(np.arange(300), 4); y = (rng.random(1200) < 0.1).astype(float); bom = y + rng.normal(0, 0.7, 1200); ruim = rng.normal(0, 1, 1200)
    assert es.auc_pesos(np.round(bom, 1), y, np.ones((1, 1200)))[0] == pytest.approx(mz.auc(y == 1, np.round(bom, 1)))      # com empates
    S = es.bootstrap_auc(y, dict(ruim=ruim, bom=bom, igual=bom), c, n_boot=300).set_index(['de', 'para'])
    r = S.loc[('ruim', 'bom')]; assert r.dif > 0.2 and r.inf > 0 and r.p < 0.02
    i = S.loc[('bom', 'igual')]; assert i.dif == 0 and i.p == 1
