"""Escores contábeis: um exemplo calculado à mão para cada escore (inclusive PL negativo e financeira), TTM com ITR do 3º trimestre e point-in-time."""
import math, os, sys
import numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import balancos as bal, escores as es

# empresa saudável: AT 1000, AC 500, estoques 100, RLP 100, PC 300, PNC 200 (passivo total 500), PL 500, lucros retidos 200,
# receita 1200, EBIT 150, EBT 120, LL 80, valor de mercado do PL 800
D = dict(AT=1000, AC=500, EST=100, RLP=100, PC=300, PNC=200, PL=500, LUCROS_RET=200, receita=1200, ebit=150, ebt=120, ll=80, E=800)
# PL negativo: passivo total 1100
DN = dict(AT=1000, AC=500, EST=100, RLP=100, PC=300, PNC=800, PL=-100, LUCROS_RET=-200, receita=1200, ebit=50, ebt=-20, ll=-30, E=None)

def test_altman_z_1968():
    # X1 = 200/1000 = 0,2; X2 = 0,2; X3 = 0,15; X4 = 800/500 = 1,6; X5 = 1,2 -> 0,24 + 0,28 + 0,495 + 0,96 + 1,2
    z, m = es.altman_z(D)
    assert z == pytest.approx(3.175) and m is None and es.zona_altman_z(z) == 'segura'
    assert es.zona_altman_z(1.80) == 'distress' and es.zona_altman_z(1.81) == 'cinzenta' and es.zona_altman_z(2.99) == 'cinzenta' and es.zona_altman_z(3.0) == 'segura'

def test_altman_z_sem_valor_de_mercado_fica_vazio():
    z, m = es.altman_z({**D, 'E': None}); assert z is None and 'valor de mercado' in m

def test_altman_z_linha():
    # X4' = 500/500 = 1: 0,1434 + 0,1694 + 0,46605 + 0,42 + 1,1976
    z, _ = es.altman_zl(D); assert z == pytest.approx(2.39645) and es.zona_altman_zl(z) == 'cinzenta'
    assert es.zona_altman_zl(1.22) == 'distress' and es.zona_altman_zl(2.91) == 'segura'

def test_altman_z_duas_linhas_e_em():
    # 6,56·0,2 + 3,26·0,2 + 6,72·0,15 + 1,05·1 = 1,312 + 0,652 + 1,008 + 1,05
    z, _ = es.altman_zll(D); assert z == pytest.approx(4.022) and es.zona_altman_zll(z) == 'segura'
    zem, _ = es.altman_zem(D); assert zem == pytest.approx(7.272) and es.zona_altman_zem(zem) == 'segura' and es.rating_zem(zem) == 'AA-'
    assert es.zona_altman_zll(1.09) == 'distress' and es.zona_altman_zem(4.14) == 'distress' and es.zona_altman_zem(5.0) == 'cinzenta'
    assert es.rating_zem(8.2) == 'AAA' and es.rating_zem(5.85) == 'BBB' and es.rating_zem(1.74) == 'D'

def test_springate():
    # A = 0,2; B = 0,15; C = 120/300 = 0,4; D = 1,2 -> 0,206 + 0,4605 + 0,264 + 0,48
    s, _ = es.springate(D); assert s == pytest.approx(1.4105) and es.zona_springate(s) == 'solvente'
    assert es.zona_springate(0.861) == 'insolvente' and es.zona_springate(0.862) == 'solvente'

def test_zmijewski():
    # x = -4,336 - 4,513·0,08 + 5,679·0,5 + 0,004·(500/300) = -1,8508733; P = 1/(1 + e^1,8508733)
    p, _ = es.zmijewski(D); assert p == pytest.approx(0.13577, abs=1e-4) and es.zona_zmijewski(p) == 'solvente'
    assert es.zona_zmijewski(0.51) == 'insolvente' and es.zona_zmijewski(0.5) == 'solvente'
    assert es.zmijewski({**D, 'll': -1e6})[0] == pytest.approx(1.0)  # sem overflow nos extremos

def test_kanitz():
    # 0,05·0,16 + 1,65·1,2 + 3,55·(400/300) - 1,06·(500/300) - 0,33·1 = 0,008 + 1,98 + 4,73333 - 1,76667 - 0,33
    f, _ = es.kanitz(D); assert f == pytest.approx(4.624667, abs=1e-5) and es.zona_kanitz(f) == 'solvente'
    assert es.zona_kanitz(-3.01) == 'insolvente' and es.zona_kanitz(-3.0) == 'penumbra' and es.zona_kanitz(0.0) == 'penumbra' and es.zona_kanitz(0.01) == 'solvente'

def test_pl_negativo():
    # passivo total 1100; X1 = 0,2; X2 = -0,2; X3 = 0,05; X4' = -100/1100; X5 = 1,2 (numerador negativo é válido)
    z, _ = es.altman_zl(DN); assert z == pytest.approx(0.1434 - 0.1694 + 0.15535 - 0.42 / 11 + 1.1976) and es.zona_altman_zl(z) == 'cinzenta'
    f, m = es.kanitz(DN); assert f is None and m == 'PL < 0'  # LL/PL e passivo/PL: denominador negativo -> vazio, sem inventar valor
    assert es.zmijewski(DN)[0] is not None  # não usa PL

def test_denominador_zero():
    s, m = es.springate({**D, 'PC': 0}); assert s is None and m == 'PC = 0'
    z, m = es.altman_zl({**D, 'AT': 0}); assert z is None and m == 'AT = 0'
    k, m = es.kanitz({**D, 'PC': 0, 'PNC': 0}); assert k is None and 'passivo total' in m
    z, m = es.altman_zl({**D, 'ebit': np.nan}); assert z is None and m == 'EBIT ausente'

def test_financeira_escores_de_altman_vazios_com_motivo():
    r = es.escora(D, financeira=True)
    for k in ('altman_z', 'altman_zl', 'altman_zll', 'altman_zem', 'springate', 'zmijewski', 'kanitz'):
        assert r[k] is None and r[f'zona_{k}'] is None and r[f'motivo_{k}'] == es.MOTIVO_FIN
    r = es.escora(D, financeira=False); assert r['altman_zl'] == pytest.approx(2.39645) and r['motivo_altman_zl'] is None and r['rating_altman_zem'] == 'AA-'

def test_z_estabilidade():
    # ROA anualizado do trimestre: 4 · 5 / 1000 = 0,02
    assert es.roa_anualizado(5, 1000)[0] == pytest.approx(0.02)
    # 8 trimestres de 0,010 a 0,024 (passo 0,002): σ amostral = 0,002·√6, ROA médio = 0,017, PL/AT = 0,10
    roas = [0.010 + 0.002 * i for i in range(8)]
    z, m, zt = es.z_estabilidade(roas, 100, 1000)
    assert z == pytest.approx((0.017 + 0.10) / (0.002 * math.sqrt(6))) and m is None and es.zona_z_estab(z) == '10–30'  # principal: ROA médio da janela
    assert zt == pytest.approx((0.024 + 0.10) / (0.002 * math.sqrt(6)))  # variante: ROA do trimestre do balanço (z_estab_roa_trim)
    assert es.z_estabilidade(roas[:7], 100, 1000)[0] is None and 'menos de 8' in es.z_estabilidade(roas[:7], 100, 1000)[1]
    assert es.z_estabilidade([0.01] * 12, 100, 1000)[1] == 'σ(ROA) = 0'
    zn, _, _ = es.z_estabilidade(roas, -50, 1000)  # PL negativo: capital/ativo negativo, escore existe e fica < 0
    assert zn == pytest.approx((0.017 - 0.05) / (0.002 * math.sqrt(6))) and es.zona_z_estab(zn) == '< 0'
    assert [es.zona_z_estab(x) for x in (-1, 0, 9.9, 10, 30, 30.1)] == ['< 0', '0–10', '0–10', '10–30', '10–30', '> 30']

def test_quintis_da_amostra_financeira():
    q = es.quintis([5, 1, 9, 3, 7, 2, 8, 4, 6, 10, np.nan])
    assert q.iloc[1] == 'Q1' and q.iloc[5] == 'Q1' and q.iloc[9] == 'Q5' and q.iloc[2] == 'Q5' and pd.isna(q.iloc[10]) and q.iloc[0] == 'Q3'

def test_winsorize_so_para_relatorios():
    s = pd.Series(list(range(1, 100)) + [10_000.0]); w = es.winsoriza(s)
    assert w.max() < 10_000 and s.max() == 10_000  # a série original não muda

# ------------------------------------------------------------------------------------------ balanços: TTM e point-in-time
def L(doc, cnpj, dtr, versao, dem, cd, ds, valor, ordem='ULT', ini=None, fim=None, tipo='con'):
    return dict(doc=doc, cnpj=cnpj, dt_refer=dtr, versao=versao, tipo=tipo, dem=dem, ordem=ordem, dt_ini=ini or dtr, dt_fim=fim or dtr, cd=cd, ds=ds, valor=float(valor))

def balanco(doc, dtr, versao=1, at=1000, pl=400):
    c = 'X'
    return [L(doc, c, dtr, versao, 'BPA', '1', 'Ativo Total', at), L(doc, c, dtr, versao, 'BPA', '1.01', 'Ativo Circulante', 500),
            L(doc, c, dtr, versao, 'BPP', '2.01', 'Passivo Circulante', 300), L(doc, c, dtr, versao, 'BPP', '2.02', 'Passivo Não Circulante', 300),
            L(doc, c, dtr, versao, 'BPP', '2.03', 'Patrimônio Líquido Consolidado', pl), L(doc, c, dtr, versao, 'BPP', '2.03.04', 'Reservas de Lucros', 70),
            L(doc, c, dtr, versao, 'BPP', '2.03.05', 'Lucros/Prejuízos Acumulados', -20)]

def dre(doc, dtr, ult, pen=None, ini=None, tri=None, tri_pen=None, versao=1):
    """DRE de lucro líquido (3.11): `ult` acumulado atual desde `ini`; `pen` acumulado do ano anterior; `tri` trimestre isolado."""
    ano = dtr[:4]; ini = ini or f'{ano}-01-01'; r = []
    ds = 'Lucro/Prejuízo Consolidado do Período'
    r.append(L(doc, 'X', dtr, versao, 'DRE', '3.11', ds, ult, 'ULT', ini, dtr))
    if pen is not None: r.append(L(doc, 'X', dtr, versao, 'DRE', '3.11', ds, pen, 'PEN', f'{int(ano) - 1}-01-01', f'{int(ano) - 1}{dtr[4:]}'))
    if tri is not None: r.append(L(doc, 'X', dtr, versao, 'DRE', '3.11', ds, tri, 'ULT', f'{ano}-07-01', dtr))
    return r

def base_sintetica():
    rows = balanco('DFP', '2025-12-31') + dre('DFP', '2025-12-31', 100)
    rows += balanco('ITR', '2025-09-30') + dre('ITR', '2025-09-30', 60, tri=25)
    rows += balanco('ITR', '2026-09-30') + dre('ITR', '2026-09-30', 90, pen=60, tri=40)
    H = pd.DataFrame([('DFP', 'X', '2025-12-31', 1, '2026-03-10'), ('ITR', 'X', '2025-09-30', 1, '2025-11-06'), ('ITR', 'X', '2026-09-30', 1, '2026-11-05')],
                     columns=['doc', 'cnpj', 'dt_refer', 'versao', 'dt_receb'])
    return pd.DataFrame(rows), H

def test_ttm_com_itr_do_3o_trimestre():
    Lg, H = base_sintetica(); W = bal.monta_larga(Lg, H).set_index(['doc', 'dt_refer'])
    itr = W.loc[('ITR', pd.Timestamp('2026-09-30'))]
    assert itr.ll_ttm == 100 + 90 - 60  # DFP do último exercício + acumulado do ITR atual − acumulado do mesmo ITR do ano anterior
    assert itr.ll_trim == 40 and itr.dt_receb == pd.Timestamp('2026-11-05')
    assert itr.PL == 400 and itr.PC == 300 and itr.LUCROS_RET == 50  # reservas de lucros 70 + lucros/prejuízos acumulados (−20)
    dfp = W.loc[('DFP', pd.Timestamp('2025-12-31'))]
    assert dfp.ll_ttm == 100 and dfp.ll_trim == 100 - 60  # DFP: 12 meses = anual; trimestre = anual − acumulado de 9 meses
    assert W.loc[('ITR', pd.Timestamp('2025-09-30'))].motivo_ttm == 'sem DFP do exercício anterior'  # não há DFP 2024: não se inventa TTM
    assert np.isnan(W.loc[('ITR', pd.Timestamp('2025-09-30'))].ll_ttm)

def test_ttm_reserva_pelo_itr_do_ano_anterior():
    Lg, H = base_sintetica()
    Lg = Lg[~((Lg.doc == 'ITR') & (Lg.dt_refer == '2026-09-30') & (Lg.ordem == 'PEN'))]  # sem a coluna comparativa do ITR atual
    W = bal.monta_larga(Lg, H).set_index(['doc', 'dt_refer'])
    assert W.loc[('ITR', pd.Timestamp('2026-09-30'))].ll_ttm == 130  # usa o acumulado do ITR de 2025-09-30

def test_point_in_time():
    Lg, H = base_sintetica(); W = bal.monta_larga(Lg, H)
    a = bal.ate_data(W, '2026-10-31')  # o ITR de 30/09/2026 só foi recebido em 05/11/2026
    assert a.dt_refer.iloc[0] == pd.Timestamp('2025-12-31') and a.doc.iloc[0] == 'DFP'
    assert bal.ate_data(W, '2026-11-05').dt_refer.iloc[0] == pd.Timestamp('2026-09-30')
    assert bal.ate_data(W, '2026-01-01').dt_refer.iloc[0] == pd.Timestamp('2025-09-30') and bal.ate_data(W, '2025-01-01').empty

def test_ultima_versao_vale_com_seu_dt_receb():
    Lg, H = base_sintetica()
    Lg = pd.concat([Lg, pd.DataFrame(balanco('DFP', '2025-12-31', versao=2, pl=450) + dre('DFP', '2025-12-31', 110, versao=2))])
    H = pd.concat([H, pd.DataFrame([('DFP', 'X', '2025-12-31', 2, '2026-06-01')], columns=H.columns)])
    W = bal.monta_larga(Lg, H); d = W[W.doc == 'DFP'].iloc[0]
    assert d.PL == 450 and d.ll_ttm == 110 and d.versao == 2 and d.dt_receb == pd.Timestamp('2026-06-01') and len(W[W.doc == 'DFP']) == 1

def test_plano_financeiro_e_individual():
    c = 'B'; r = [L('DFP', c, '2025-12-31', 1, 'BPA', '1', 'Ativo Total', 2000, tipo='ind'), L('DFP', c, '2025-12-31', 1, 'BPA', '1.01', 'Caixa e Equivalentes de Caixa', 50, tipo='ind'),
                 L('DFP', c, '2025-12-31', 1, 'BPP', '2.07', 'Patrimônio Líquido Consolidado', 180, tipo='ind'),
                 L('DFP', c, '2025-12-31', 1, 'DRE', '3.11', 'Lucro ou Prejuízo Líquido Consolidado do Período', 30, ini='2025-01-01', tipo='ind')]
    H = pd.DataFrame([('DFP', c, '2025-12-31', 1, '2026-03-01')], columns=['doc', 'cnpj', 'dt_refer', 'versao', 'dt_receb'])
    W = bal.monta_larga(pd.DataFrame(r), H).iloc[0]
    assert W.plano == 'financeiro' and W.tipo == 'ind' and W.AT == 2000 and W.PL == 180 and W.ll_ttm == 30 and np.isnan(W.AC) and np.isnan(W.PC)

def test_painel_altman_z_so_com_preco_na_data():
    Lg, H = base_sintetica(); W = bal.monta_larga(Lg, H); W['qt_on'] = 100.0; W['qt_pn'] = 0.0
    W['receita_ttm'] = 1200.0; W['ebit_ttm'] = 150.0; W['ebt_ttm'] = 120.0; W['ll_ttm'] = 80.0
    cad = pd.DataFrame(dict(cnpj=['X'], setor=['Alimentos'], financeira=[False]))
    tk = pd.DataFrame(dict(cnpj=['X'], ticker=['XXXX3'], classe=['ON']))
    pr = pd.DataFrame(dict(ticker=['XXXX3'] * 2, date=pd.to_datetime(['2026-11-05', '2026-03-10']), close=[4.0, 3.0]))
    P = es.painel(W, cad, tk, pr).set_index(['doc', 'dt_refer'])
    itr = P.loc[('ITR', pd.Timestamp('2026-09-30'))]
    assert itr.E_mercado == pytest.approx(400.0) and itr.altman_z is not None and not np.isnan(itr.altman_z)  # preço em 05/11/2026 (DT_RECEB)
    sem = P.loc[('ITR', pd.Timestamp('2025-09-30'))]  # sem preço em 2025: Z original vazio, Z′ e Z″ existem
    assert np.isnan(sem.altman_z) and 'preço' in sem.motivo_altman_z and not np.isnan(sem.altman_zl) and not np.isnan(sem.altman_zll)
    assert len(P) == 3  # um registro por balanço (DFP e ITR)

def test_run_all_calcula_escores_depois_das_verificacoes_de_qualidade():
    t = open(os.path.join(os.path.dirname(__file__), '..', 'run_all.py'), encoding='utf-8').read()
    i_escores = t.index("'escores.py'")
    assert t.index('if mot: falha(mot)') < i_escores  # nada é gravado antes das verificações
    assert t.rindex('if mot: falha(mot)') < i_escores and t.index("print('histórico:', ult)") < i_escores

def test_de_para_de_contas_cobre_os_dois_planos():
    t = bal.de_para()
    assert set(t.plano) == {'padrao', 'financeiro'}
    pad = dict(zip(t[t.plano == 'padrao'].componente, t[t.plano == 'padrao'].cd_conta))
    assert pad == dict(AT='1', AC='1.01', EST='1.01.04', RLP='1.02.01', PC='2.01', PNC='2.02', PL='2.03', RES_LUCROS='2.03.04', LUC_ACUM='2.03.05',
                       RECEITA='3.01', EBIT='3.05', EBT='3.07', LL='3.11')

def test_run_all_ordem_escores_matrizes_planilha():
    t = open(os.path.join(os.path.dirname(__file__), '..', 'run_all.py'), encoding='utf-8').read()
    assert t.index("'escores.py'") < t.index("'matrizes.py'") < t.index("'relatorio.py'")  # a planilha lê escores e matrizes, por isso vem depois
    assert t.index("print('histórico:', ult)") < t.index("'relatorio.py'")
