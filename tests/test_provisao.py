"""Provisão corporate (src/provisao/): layout, estágios, ECL conferido à mão, piso do estágio 3, fallback de PD e base simulada. Sintéticos: não dependem do histórico, salvo o teste da simulada."""
import glob, os, sys
import numpy as np, pandas as pd, pytest

BASE = os.path.join(os.path.dirname(__file__), '..'); HIST = os.path.join(BASE, 'saida', 'historico')
sys.path.insert(0, os.path.join(BASE, 'src'))
from provisao import layout, pd as pdm, ecl, simulada

DB = '2026-12-11'
P = ecl.carrega_params()

def _ops(**kw):
    """Uma operação-base válida; kw sobrescreve campos (listas para várias linhas)."""
    d = dict(id_operacao='T1', cnpj='11.111.111/0001-11', razao_social='Teste', modalidade='capital_de_giro', data_contratacao='2026-12-11', data_vencimento='2029-12-11', tipo_amortizacao='bullet',
             saldo_devedor=1000.0, taxa_efetiva_aa=0.10, lgd=0.45)
    d.update(kw); n = max([len(v) for v in d.values() if isinstance(v, list)] + [1])
    if n > 1 and 'id_operacao' not in kw: d['id_operacao'] = [f'T{i}' for i in range(n)]
    return layout.valida(pd.DataFrame({k: (v if isinstance(v, list) else [v] * n) for k, v in d.items()}), DB)[0]

def _base(edf=None, eventos=None, curvas=None, grau=None, setor=None, painel=None):
    ed = pd.Series(edf or {}, dtype=float)
    return pdm.Base(data=DB, edf=ed, setor=pd.Series(setor or {}, dtype=object), grau=pd.Series(grau or {}, dtype=object), curvas=curvas or {}, eventos=eventos or {},
                    painel=painel if painel is not None else pd.DataFrame(columns=['cnpj', 'data', 'EDF']))

# ---------------------------------------------------------------- layout
def test_template_valida_e_tem_tres_abas():
    import io
    raw = layout.template_xlsx(ecl.parametros_df()); X = pd.ExcelFile(io.BytesIO(raw))
    assert X.sheet_names == ['Operacoes', 'Dicionario', 'Parametros'] and len(X.parse('Operacoes')) == 10
    ops, av = layout.valida(X.parse('Operacoes', dtype=object), DB); assert len(ops) == 10 and not av

def test_layout_acumula_todos_os_erros_com_linhas():
    ops = layout.exemplo_linhas(); ops.loc[0, 'cnpj'] = '123'; ops.loc[1, 'tipo_amortizacao'] = 'foo'; ops.loc[2, 'taxa_efetiva_aa'] = 14; ops.loc[3, 'id_operacao'] = 'EX001'; ops.loc[4, 'data_vencimento'] = '2020-01-01'
    with pytest.raises(ValueError) as e: layout.valida(ops, DB)
    m = str(e.value)
    for trecho in ('id_operacao repetido: linha(s) 2, 5', 'cnpj não tem 14 dígitos: linha(s) 2', 'tipo_amortizacao fora de', 'linha(s) 3', 'taxa_efetiva_aa fora de', 'data_vencimento não é posterior'): assert trecho in m, m

def test_layout_coluna_obrigatoria_ausente_e_vazio():
    with pytest.raises(ValueError, match='faltam colunas obrigatórias'): layout.valida(layout.exemplo_linhas().drop(columns=['saldo_devedor']))
    with pytest.raises(ValueError, match='vazia'): layout.valida(layout.exemplo_linhas().iloc[0:0])
    ops = layout.exemplo_linhas(); ops.loc[0, 'saldo_devedor'] = None
    with pytest.raises(ValueError, match='saldo_devedor em branco: linha\\(s\\) 2'): layout.valida(ops)

def test_layout_defaults_e_tipos():
    o = _ops(); assert o.dias_atraso.iloc[0] == 0 and o.tipo_garantia.iloc[0] == 'sem_garantia' and o.limite_nao_utilizado.iloc[0] == 0 and o.renegociado.iloc[0] == False

# ---------------------------------------------------------------- estágios
def _est(ops, base=None, ref_pd=0.02, **kw):
    base = base or _base(edf={'11111111000111': ref_pd}, curvas={'11111111000111': pdm.curva_de_pd12(ref_pd)}); return ecl.calcula(ops, base, P, **kw)

def test_estagio_por_atraso_31_e_91_e_fronteiras():
    R = _est(_ops(dias_atraso=[0, 30, 31, 90, 91], pd_originacao=0.02)); assert R.estagio.tolist() == [1, 1, 2, 2, 3]
    assert 'atraso de 31' in R.motivo_estagio.iloc[2] and 'atraso de 91' in R.motivo_estagio.iloc[4]

def test_estagio_evento_formal_sobrepoe_tudo():
    b = _base(edf={'11111111000111': 0.02}, eventos={'11111111000111': 'evento formal IPE (episódio de default em curso)'}); R = _est(_ops(), base=b)
    assert R.estagio.iloc[0] == 3 and 'IPE' in R.motivo_estagio.iloc[0]

def test_estagio_sicr_exige_aumento_relativo_e_absoluto():
    R = _est(_ops(pd_originacao=[0.01, 0.015, 0.0005, 0.02]), ref_pd=0.02)         # 2x e +1pp -> SICR; 1,33x -> não; 40x mas +1,95pp -> SICR; sem aumento -> não
    assert R.estagio.tolist() == [2, 1, 2, 1] and 'SICR' in R.motivo_estagio.iloc[0]
    R2 = _est(_ops(pd_originacao=0.001), ref_pd=0.0015); assert R2.estagio.iloc[0] == 1            # 1,5x: abaixo do relativo
    R3 = _est(_ops(pd_originacao=0.0001), ref_pd=0.0009); assert R3.estagio.iloc[0] == 1           # 9x, mas +0,08 p.p.: abaixo do absoluto

def test_sicr_antecipado_pelo_mercado():
    R = _est(_ops(pd_originacao=0.005, pd_interna_12m=0.006), ref_pd=0.03)
    assert R.estagio.iloc[0] == 2 and R.estagio_interno.iloc[0] == 1 and bool(R.sicr_antecipado_mercado.iloc[0])

def test_renegociada_vai_ao_estagio_2():
    assert _est(_ops(renegociado='sim', pd_originacao=0.02)).estagio.iloc[0] == 2

# ---------------------------------------------------------------- ECL à mão (bullet 3 anos, PD 2% a.a. constante, LGD 45%, EAD 1000, taxa 10%)
def test_ecl_estagio1_bullet_3_anos():
    R = _est(_ops(pd_originacao=0.02)); assert R.estagio.iloc[0] == 1
    assert round(R.provisao.iloc[0], 3) == round(0.02 * 0.45 * 1000, 3) == 9.0                       # PD12m × LGD × EAD, sem desconto

def test_ecl_estagio2_bullet_3_anos_conferido_a_mao():
    p = 0.02; cum = lambda t: 1 - (1 - p) ** np.asarray(t, float)
    v = ecl.ecl_estagio2(1000.0, 36, 'bullet', 0.10, 0.0, 0.45, cum, passo=12)
    mao = 450 * (0.02 / 1.10 + 0.0196 / 1.10 ** 2 + 0.019208 / 1.10 ** 3)                           # = 450 × 0,0488113
    assert round(v, 3) == round(mao, 3) == 21.965
    R = _est(_ops(pd_originacao=0.005), ref_pd=0.02, passo=12); assert R.estagio.iloc[0] == 2 and round(R.provisao.iloc[0], 3) == 21.965   # mesmo cálculo via calcula()

def test_ecl_estagio2_price_e_sac_amortizam():
    cum = lambda t: 1 - (1 - 0.02) ** np.asarray(t, float)
    b = ecl.ecl_estagio2(1000.0, 36, 'bullet', 0.10, 0.0, 0.45, cum); s = ecl.ecl_estagio2(1000.0, 36, 'sac', 0.10, 0.0, 0.45, cum); p = ecl.ecl_estagio2(1000.0, 36, 'price', 0.10, 0.0, 0.45, cum)
    assert s < p < b                                                                                  # SAC amortiza mais cedo que price; bullet nunca amortiza
    assert ecl.saldo_inicio(1000.0, 36, 36, 'price', 0.10) == pytest.approx(0, abs=1e-9) and ecl.saldo_inicio(1000.0, 36, 18, 'sac', 0.10) == pytest.approx(500)

def test_ead_inclui_ccf_sobre_limite():
    R = _est(_ops(limite_nao_utilizado=400.0, ccf=0.5, pd_originacao=0.02)); assert R.ead.iloc[0] == 1200.0
    R = _est(_ops(limite_nao_utilizado=400.0, pd_originacao=0.02)); assert R.ead.iloc[0] == 1000 + P['ccf'] * 400

# ---------------------------------------------------------------- estágio 3 e piso
def test_estagio3_lgd_ead_e_piso_da_carteira():
    R = _est(_ops(dias_atraso=[120, 800, 120], carteira_bcb=['C5', 'C1', 'C1'], lgd=[0.10, 0.10, 0.90]))
    assert R.estagio.tolist() == [3, 3, 3]
    assert R.provisao.iloc[0] == pytest.approx(500.0) and R.piso_aplicado.iloc[0] and R.piso_pct.iloc[0] == 0.50          # C5 faixa 91-180: 50% > LGD 10%
    assert R.provisao.iloc[1] == pytest.approx(1000.0) and R.piso_pct.iloc[1] == 1.0                                       # C1 acima de 720 dias: 100%
    assert R.provisao.iloc[2] == pytest.approx(900.0) and not R.piso_aplicado.iloc[2]                                      # LGD 90% > piso de 10%
    assert ecl.piso_pct('C3', 200, P) == 0.45 and ecl.piso_pct('C3', 10, P) == 0.0

def test_lgd_pela_garantia_e_cobertura():
    o = _ops(lgd=np.nan, tipo_garantia='imoveis', valor_garantia=500.0); R = _est(o)
    assert R.lgd.iloc[0] == pytest.approx(0.5 * P['lgd']['imoveis'] + 0.5 * P['lgd']['sem_garantia'])
    assert _est(_ops(lgd=np.nan)).lgd.iloc[0] == P['lgd']['sem_garantia']

# ---------------------------------------------------------------- PD: fallback
def test_pd_prioridade_kmv_interna_setor_grau_e_sem_pd():
    edf = {f'{i:014d}': v for i, v in zip(range(1, 8), [0.010, 0.012, 0.011, 0.020, 0.30, 0.31, 0.32])}
    b = _base(edf=edf, grau={f'{i:014d}': g for i, g in zip(range(1, 8), ['G5', 'G5', 'G5', 'G6', 'G9', 'G9', 'G9'])}, setor={f'{i:014d}': s for i, s in zip(range(1, 8), ['Energia'] * 3 + ['Comércio'] * 4)},
              curvas={'00000000000001': pdm.curva_de_pd12(0.010)})
    ops = _ops(cnpj=['00.000.000/0000-01', '99.999.999/0001-01', '99.999.999/0001-02', '99.999.999/0001-03', '99.999.999/0001-04'],
               pd_interna_12m=[0.5, 0.04, np.nan, np.nan, np.nan], rating_interno=['', '', 'G5', 'G9', ''], setor=['', '', 'Energia', 'Zzz', ''])
    r = pdm.pd_referencia(ops, b)
    assert r.fonte_pd.iloc[0] == pdm.FONTE_KMV and r.pd12m.iloc[0] == pytest.approx(0.010, rel=1e-6) and r.pd_interna.iloc[0] == 0.5     # EDF vence a PD interna; a interna fica para comparação
    assert r.fonte_pd.iloc[1] == pdm.FONTE_INTERNA and r.pd12m.iloc[1] == 0.04
    assert r.fonte_pd.iloc[2].startswith(pdm.FONTE_SETGRAU) and r.pd12m.iloc[2] == pytest.approx(0.011)                              # mediana de 0.010, 0.012, 0.011
    assert r.fonte_pd.iloc[3].startswith(pdm.FONTE_GRAU) and r.pd12m.iloc[3] == pytest.approx(0.31)                                 # setor sem pares: mediana do grau G9
    assert r.fonte_pd.iloc[4] == pdm.FONTE_NENHUMA and bool(r.sem_pd_mercado.iloc[4]) and r.pd12m.iloc[4] == pytest.approx(float(pd.Series(edf).median()))

def test_alerta_sem_pd_de_mercado_na_saida():
    R = ecl.calcula(_ops(), _base(edf={'99999999999999': 0.02}), P); assert 'sem PD de mercado' in R.alertas.iloc[0]

def test_pd_originacao_historico_kmv_tem_prioridade():
    pa = pd.DataFrame(dict(cnpj=['11111111000111', '11111111000111'], data=pd.to_datetime(['2024-06-30', '2024-09-30']), EDF=[0.01, 0.03]))
    o = _ops(data_contratacao='2024-10-15', data_vencimento='2027-10-15', pd_originacao=0.5)
    po, f = pdm.pd_originacao(o, _base(painel=pa)); assert po[0] == 0.03 and 'KMV' in f[0]
    po, f = pdm.pd_originacao(_ops(data_contratacao='2020-01-15', data_vencimento='2027-10-15', pd_originacao=0.5), _base(painel=pa)); assert po[0] == 0.5 and 'informada' in f[0]     # sem painel na data
    assert np.isnan(pdm.pd_originacao(_ops(data_contratacao='2020-01-15', data_vencimento='2027-10-15'), _base(painel=pa))[0][0])

def test_curva_acumulada_interpola_e_estende():
    c = pdm.curva_de_pd12(0.02); assert pdm.acumulada(1.0, c) == pytest.approx(0.02) and pdm.acumulada(2.0, c) == pytest.approx(1 - 0.98 ** 2)
    assert pdm.acumulada(15.0, c) == pytest.approx(1 - 0.98 ** 15, rel=1e-6) and pdm.acumulada(0.0, c) == 0

# ---------------------------------------------------------------- base simulada
@pytest.mark.skipif(not glob.glob(os.path.join(HIST, 'resultado_*.csv')), reason='sem histórico: rode run_all.py')
def test_simulada_reprodutivel_e_proporcoes():
    B = pdm.carrega_base(HIST); a, b = simulada.gera(B), simulada.gera(B)
    pd.testing.assert_frame_equal(a, b); assert len(a) == 150 and a.simulada.all()
    real = a.cnpj.isin(B.edf.index); assert 0.65 <= real.mean() <= 0.75 and a[~real].cnpj.str.startswith('99').all()
    assert not simulada.gera(B, semente=1).equals(a)
    ops, _ = layout.valida(a, B.data); R = ecl.calcula(ops, B); assert len(R) == 150 and R.simulada.all() and R.provisao.notna().all() and (R.provisao >= 0).all() and set(R.estagio) <= {1, 2, 3}
    assert R.provisao.sum() == pytest.approx(ecl.resumo_estagios(R).query('estagio == "Total"').provisao.iloc[0])
