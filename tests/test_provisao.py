"""Provisão corporate (src/provisao/): layout, estágios, ECL conferido à mão, piso do estágio 3, fallback de PD e base simulada. Sintéticos: não dependem do histórico, salvo o teste da simulada."""
import glob, os, sys
import numpy as np, pandas as pd, pytest

BASE = os.path.join(os.path.dirname(__file__), '..'); HIST = os.path.join(BASE, 'saida', 'historico')
sys.path.insert(0, os.path.join(BASE, 'src'))
from provisao import layout, pd as pdm, ecl, simulada

DB = '2026-12-11'
P = ecl.carrega_params()
PM = dict(P, prioridade_pd='mercado')      # regra alternativa: a EDF prevalece

CN = '11111111000111'
PARES = [f'{i:08d}000100' for i in range(2, 6)]     # companhias com EDF parada em 1%: seguram a mediana da amostra, e a razão relativa iguala a absoluta
ANTES, MES_ANT = '2025-09-30', '2026-11-11'            # originação (antes da contratação da operação-base) e a observação um mês antes da data-base

def _obs(data, valores):
    return pd.DataFrame(dict(cnpj=list(valores), data=pd.Timestamp(data), EDF=list(valores.values())))

def _mercado(origem, atual, anterior=None, pares=(0.01, 0.01, 0.01), setores=None, curva=None):
    """Base com a companhia CN e pares; pares = EDF dos pares (originação, um mês antes, atual). anterior=None repete a atual; anterior=False não tem observação mensal."""
    o, m, a = pares
    painel = _obs(ANTES, {CN: origem, **{c: o for c in PARES}})
    mensal = None if anterior is False else _obs(MES_ANT, {CN: atual if anterior is None else anterior, **{c: m for c in PARES}})
    return _base(edf={CN: atual, **{c: a for c in PARES}}, curvas={CN: pdm.curva_de_pd12(curva or atual)}, painel=painel, mensal=mensal, setor=setores)

def _ops(**kw):
    """Uma operação-base válida; kw sobrescreve campos (listas para várias linhas)."""
    d = dict(id_operacao='T1', cnpj='11.111.111/0001-11', razao_social='Teste', modalidade='capital_de_giro', data_contratacao='2025-12-11', data_vencimento='2029-12-11', tipo_amortizacao='bullet',
             saldo_devedor=1000.0, taxa_efetiva_aa=0.10, lgd=0.45)
    d.update(kw); n = max([len(v) for v in d.values() if isinstance(v, list)] + [1])
    if n > 1 and 'id_operacao' not in kw: d['id_operacao'] = [f'T{i}' for i in range(n)]
    return layout.valida(pd.DataFrame({k: (v if isinstance(v, list) else [v] * n) for k, v in d.items()}), DB)[0]

def _base(edf=None, eventos=None, curvas=None, grau=None, setor=None, painel=None, controladores=None, mensal=None):
    ed = pd.Series(edf or {}, dtype=float)
    return pdm.Base(data=DB, edf=ed, setor=pd.Series(setor or {}, dtype=object), grau=pd.Series(grau or {}, dtype=object), curvas=curvas or {}, eventos=eventos or {},
                    controladores=controladores or {}, mensal=mensal if mensal is not None else pd.DataFrame(columns=['cnpj', 'data', 'EDF']),
                    painel=painel if painel is not None else pd.DataFrame(columns=['cnpj', 'data', 'EDF']))

# ---------------------------------------------------------------- layout
def test_template_valida_e_tem_tres_abas():
    import io
    raw = layout.template_xlsx(ecl.parametros_df()); X = pd.ExcelFile(io.BytesIO(raw))
    assert X.sheet_names == ['Operacoes', 'Dicionario', 'Parametros'] and len(pd.read_excel(X, sheet_name='Operacoes')) == 10
    D = pd.read_excel(X, sheet_name='Dicionario'); assert {'reestruturado_dificuldade_financeira', 'renegociado_comercial'} <= set(D.coluna) and 'renegociado' not in set(D.coluna)
    ops, av = layout.valida(pd.read_excel(X, sheet_name='Operacoes', dtype=object), DB); assert len(ops) == 10 and not av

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
    o = _ops(); assert o.dias_atraso.iloc[0] == 0 and o.tipo_garantia.iloc[0] == 'sem_garantia' and o.limite_nao_utilizado.iloc[0] == 0 and o.reestruturado_dificuldade_financeira.iloc[0] == False and o.renegociado_comercial.iloc[0] == False

# ---------------------------------------------------------------- estágios
def _est(ops, base=None, ref_pd=0.02, origem=None, params=None, **kw):
    """ref_pd: EDF atual; origem: EDF do painel na contratação (None: sem painel); params: PM para o modo mercado."""
    if base is None: base = _base(edf={CN: ref_pd}, curvas={CN: pdm.curva_de_pd12(ref_pd)}) if origem is None else _mercado(origem, ref_pd)
    return ecl.calcula(ops, base, params or P, **kw)

def test_estagio_por_atraso_31_e_91_e_fronteiras():
    R = _est(_ops(dias_atraso=[0, 30, 31, 90, 91], pd_originacao=0.02)); assert R.estagio.tolist() == [1, 1, 2, 2, 3]
    assert 'atraso de 31' in R.motivo_estagio.iloc[2] and 'atraso de 91' in R.motivo_estagio.iloc[4]

def test_estagio_evento_formal_sobrepoe_tudo():
    b = _base(edf={'11111111000111': 0.02}, eventos={'11111111000111': 'evento formal IPE (episódio de default em curso)'}); R = _est(_ops(), base=b)
    assert R.estagio.iloc[0] == 3 and 'IPE' in R.motivo_estagio.iloc[0]

def test_estagio_sicr_exige_aumento_relativo_e_absoluto():
    est = lambda origem, atual: _est(_ops(), ref_pd=atual, origem=origem, params=PM).estagio.iloc[0]
    assert [est(0.01, 0.02), est(0.015, 0.02), est(0.0005, 0.02), est(0.02, 0.02)] == [2, 1, 2, 1]      # 2x e +1pp; 1,33x; 40x; sem aumento
    assert est(0.001, 0.0015) == 1 and est(0.0001, 0.0009) == 1                                           # abaixo do relativo; abaixo do absoluto
    assert 'SICR de mercado' in _est(_ops(), origem=0.005, params=PM).motivo_estagio.iloc[0]

# ---------------------------------------------------------------- 1) SICR relativo ao setor
def test_sicr_relativo_desconta_o_movimento_do_setor():
    tudo_sobe = _mercado(0.01, 0.03, pares=(0.01, 0.03, 0.03))                       # a companhia triplica junto com o mercado
    R = ecl.calcula(_ops(), tudo_sobe, PM)
    assert R.razao_absoluta.iloc[0] == pytest.approx(3.0) and R.razao_relativa.iloc[0] == pytest.approx(1.0) and R.estagio.iloc[0] == 1 and not R.sicr_mercado.iloc[0]
    so_ela = _mercado(0.01, 0.03)                                                     # triplica com o mercado parado
    R = ecl.calcula(_ops(), so_ela, PM); assert R.razao_relativa.iloc[0] == pytest.approx(3.0) and R.estagio.iloc[0] == 2
    cai = _mercado(0.02, 0.02, pares=(0.02, 0.01, 0.01))                             # parada enquanto o mercado cai à metade: piora relativa
    R = ecl.calcula(_ops(), cai, PM); assert R.razao_absoluta.iloc[0] == pytest.approx(1.0) and R.razao_relativa.iloc[0] == pytest.approx(2.0) and R.estagio.iloc[0] == 2
    pouco = _mercado(0.01, 0.024, pares=(0.01, 0.012, 0.012))                        # 2,0x relativo, mas o excesso sobre o setor (0,024 − 0,012) passa de 0,5 p.p.
    assert ecl.calcula(_ops(), pouco, PM).estagio.iloc[0] == 2
    minimo = _mercado(0.001, 0.006, pares=(0.01, 0.025, 0.025))                      # 2,4x relativo, excesso de só 0,35 p.p.: abaixo do limiar absoluto
    R = ecl.calcula(_ops(), minimo, PM); assert R.razao_relativa.iloc[0] == pytest.approx(2.4) and R.estagio.iloc[0] == 1

def test_referencia_e_o_setor_quando_ha_pares_e_a_amostra_quando_nao():
    setores = {CN: 'Energia', PARES[0]: 'Energia', PARES[1]: 'Energia'}
    b = _mercado(0.01, 0.03, setores=setores)
    for df, data_v in ((b.mensal, 0.03), (b.painel, 0.01)):                          # o setor Energia triplica; o resto da amostra fica parado
        df.loc[df.cnpj.isin(PARES[:2]), 'EDF'] = data_v
    b.edf[PARES[:2]] = 0.03
    R = ecl.calcula(_ops(), b, PM); assert R.referencia_setorial.iloc[0] == 'setor' and R.razao_relativa.iloc[0] == pytest.approx(1.0) and R.estagio.iloc[0] == 1
    R = ecl.calcula(_ops(), _mercado(0.01, 0.03, setores={CN: 'Energia'}), PM)      # sem pares no setor: mediana da amostra, que não se moveu; assert R.referencia_setorial.iloc[0] == 'amostra' and R.razao_relativa.iloc[0] == pytest.approx(3.0)

# ---------------------------------------------------------------- 2) persistência no modo mercado
def test_persistencia_de_duas_observacoes_mensais():
    ok = ecl.calcula(_ops(), _mercado(0.01, 0.03, anterior=0.025), PM); assert ok.estagio.iloc[0] == 2 and ok.sicr_mercado_persistente.iloc[0]
    um = ecl.calcula(_ops(), _mercado(0.01, 0.03, anterior=0.012), PM)
    assert um.estagio.iloc[0] == 1 and um.sicr_mercado.iloc[0] and not um.sicr_mercado_persistente.iloc[0] and 'sem persistência' in um.alertas.iloc[0]
    falta = ecl.calcula(_ops(), _mercado(0.01, 0.03, anterior=False), PM)
    assert falta.estagio.iloc[0] == 1 and not falta.persistencia_verificavel.iloc[0] and 'não verificável' in falta.alertas.iloc[0]
    assert ecl.calcula(_ops(), _mercado(0.01, 0.03, anterior=False), dict(PM, persistencia=1)).estagio.iloc[0] == 2
    assert P['persistencia'] == 2

# ---------------------------------------------------------------- 3) modo interna: o mercado só sinaliza
def test_modo_interna_sinaliza_sem_mudar_o_estagio():
    R = _est(_ops(pd_originacao=0.005, pd_interna_12m=0.006), ref_pd=0.03, origem=0.005)
    assert R.estagio.iloc[0] == 1 and R.sicr_mercado_sinalizado.iloc[0] and not R.sicr.iloc[0] and 'SICR sinalizado pelo mercado' in R.alertas.iloc[0] and not R.sicr_antecipado_mercado.iloc[0]
    assert dict(ecl.contagens(R))['SICR sinalizado pelo mercado'] == 1
    SM = ecl.acompanhamento_mercado(R); assert len(SM) == 1 and SM.razao_absoluta.iloc[0] == pytest.approx(6.0) and SM.razao_relativa.iloc[0] == pytest.approx(6.0)
    R = _est(_ops(pd_originacao=0.005, pd_interna_12m=0.02), ref_pd=0.005, origem=0.005)      # a PD interna muda o estágio mesmo com a EDF parada
    assert R.estagio.iloc[0] == 2 and 'PD interna' in R.motivo_estagio.iloc[0] and not R.sicr_mercado_sinalizado.iloc[0]
    R = _est(_ops(dias_atraso=120, pd_originacao=0.005), ref_pd=0.03, origem=0.005); assert R.estagio.iloc[0] == 3 and not R.sicr_mercado_sinalizado.iloc[0]

def test_sicr_antecipado_no_modo_mercado():
    R = _est(_ops(pd_originacao=0.005, pd_interna_12m=0.006), ref_pd=0.03, origem=0.005, params=PM)
    assert R.estagio.iloc[0] == 2 and R.estagio_interno.iloc[0] == 1 and bool(R.sicr_antecipado_mercado.iloc[0]) and not R.sicr_mercado_sinalizado.iloc[0]

def test_sicr_nunca_cruza_series():
    R = _est(_ops(pd_originacao=0.001), ref_pd=0.05, params=PM)               # sem painel e sem PD interna: EDF atual não se compara com a pd_originacao do banco
    assert R.estagio.iloc[0] == 1 and R.serie_sicr.iloc[0] == 'sem comparação' and np.isnan(R.pd_atual_sicr.iloc[0])
    R = _est(_ops(pd_originacao=0.005, pd_interna_12m=0.02), ref_pd=0.05, params=PM)    # sem painel: banco × banco
    assert R.estagio.iloc[0] == 2 and R.serie_sicr.iloc[0] == 'PD interna' and R.pd_atual_sicr.iloc[0] == 0.02
    R = _est(_ops(pd_originacao=0.001, pd_interna_12m=0.012), ref_pd=0.012, origem=0.01, params=PM)    # com painel: EDF × EDF
    assert R.estagio.iloc[0] == 1 and R.serie_sicr.iloc[0] == 'EDF KMV' and R.pd_originacao.iloc[0] == 0.01 and R.pd_atual_sicr.iloc[0] == 0.012
    c = _mercado(0.01, 0.01, curva=0.09)                                        # a curva (que pode ter suporte de grupo misturado) não entra no SICR
    assert ecl.calcula(_ops(), c, PM).estagio.iloc[0] == 1

def test_choque_sistemico_usa_as_mesmas_companhias():
    b = _base(edf={CN: 0.04, PARES[0]: 0.02}, painel=pd.concat([_obs('2025-12-31', {CN: 0.01, PARES[0]: 0.01}), _obs('2026-09-30', {CN: 0.02, PARES[0]: 0.02, PARES[1]: 0.9})]))
    X = pdm.choque_sistemico(b).set_index('comparacao')
    assert X.companhias.tolist() == [2, 2] and X.data_referencia.tolist() == ['2026-09-30', '2025-12-31']
    assert X.variacao_relativa.tolist() == pytest.approx([0.5, 2.0])

def test_reestruturacao_vai_ao_estagio_3_e_renegociacao_comercial_nao_muda():
    R = _est(_ops(reestruturado_dificuldade_financeira=['sim', 'não'], renegociado_comercial=['não', 'sim']))
    assert R.estagio.tolist() == [3, 1] and R.estagio_interno.tolist() == [3, 1] and 'problema de recuperação' in R.motivo_estagio.iloc[0]
    assert not R.piso_aplicado.iloc[0] and np.isnan(R.piso_pct.iloc[0]) and R.provisao.iloc[0] == pytest.approx(450.0)    # sem atraso > 90: não inadimplida, sem piso do Anexo I

def test_coluna_renegociado_antiga_gera_aviso():
    o = layout.exemplo_linhas(); o['renegociado'] = 'sim'; assert any('descontinuada' in a for a in layout.valida(o)[1])

# ---------------------------------------------------------------- ECL à mão (bullet 3 anos, PD 2% a.a. constante, LGD 45%, EAD 1000, taxa 10%)
def test_ecl_estagio1_bullet_3_anos():
    R = _est(_ops(pd_originacao=0.02)); assert R.estagio.iloc[0] == 1
    assert round(R.provisao.iloc[0], 3) == round(0.02 * 0.45 * 1000, 3) == 9.0                       # PD12m × LGD × EAD, sem desconto

def test_ecl_estagio2_bullet_3_anos_conferido_a_mao():
    p = 0.02; cum = lambda t: 1 - (1 - p) ** np.asarray(t, float)
    v = ecl.ecl_estagio2(1000.0, 36, 'bullet', 0.10, 0.0, 0.45, cum, passo=12)
    mao = 450 * (0.02 / 1.10 + 0.0196 / 1.10 ** 2 + 0.019208 / 1.10 ** 3)                           # = 450 × 0,0488113
    assert round(v, 3) == round(mao, 3) == 21.965
R = _est(_ops(), ref_pd=0.02, origem=0.005, params=PM, passo=12); assert R.estagio.iloc[0] == 2 and round(R.provisao.iloc[0], 3) == 21.965   # mesmo cálculo via calcula()

def test_ecl_estagio2_price_e_sac_amortizam():
    cum = lambda t: 1 - (1 - 0.02) ** np.asarray(t, float)
    b = ecl.ecl_estagio2(1000.0, 36, 'bullet', 0.10, 0.0, 0.45, cum); s = ecl.ecl_estagio2(1000.0, 36, 'sac', 0.10, 0.0, 0.45, cum); p = ecl.ecl_estagio2(1000.0, 36, 'price', 0.10, 0.0, 0.45, cum)
    assert s < p < b                                                                                  # SAC amortiza mais cedo que price; bullet nunca amortiza
    assert ecl.saldo_inicio(1000.0, 36, 36, 'price', 0.10) == pytest.approx(0, abs=1e-9) and ecl.saldo_inicio(1000.0, 36, 18, 'sac', 0.10) == pytest.approx(500)

def test_ead_inclui_ccf_sobre_limite():
    R = _est(_ops(limite_nao_utilizado=400.0, ccf=0.5, pd_originacao=0.02)); assert R.ead.iloc[0] == 1200.0
    R = _est(_ops(limite_nao_utilizado=400.0, pd_originacao=0.02)); assert R.ead.iloc[0] == 1000 + P['ccf'] * 400

# ---------------------------------------------------------------- estágio 3 e pisos (Anexo I da Res. BCB 352/2023)
# (carteira, meses desde o inadimplemento, percentual) conferidos contra o texto consolidado (versão 6)
ANEXO_I = [('C1', 0, 0.055), ('C1', 1, 0.100), ('C1', 20, 0.955), ('C1', 21, 1.0), ('C2', 0, 0.300), ('C2', 12, 0.708), ('C2', 20, 0.980), ('C3', 0, 0.450), ('C3', 14, 0.968), ('C3', 15, 1.0),
           ('C4', 0, 0.350), ('C4', 6, 0.620), ('C4', 14, 0.980), ('C5', 0, 0.500), ('C5', 3, 0.602), ('C5', 14, 0.976), ('C5', 40, 1.0)]

@pytest.mark.parametrize('carteira,meses,pct', ANEXO_I)
def test_piso_do_anexo_i(carteira, meses, pct):
    atraso = 91 + int(np.ceil(meses * ecl.MES))                       # primeiro dia do mês `meses` depois do inadimplemento
    assert ecl.meses_inadimplemento(atraso, P) == meses and ecl.piso_pct(carteira, atraso, P) == pytest.approx(pct)

def test_piso_so_para_inadimplido_e_formato_antigo_recusado():
    assert ecl.meses_inadimplemento(90, P) is None and ecl.piso_pct('C5', 90, P) == 0 and ecl.meses_inadimplemento(91, P) == 0 and ecl.meses_inadimplemento(120, P) == 0 and ecl.meses_inadimplemento(121, P) == 1
    T = ecl.parametros_df(); T.loc[T.grupo == 'piso', 'faixa_min'] = T.loc[T.grupo == 'piso', 'faixa_min'].astype(float) + 91
    with pytest.raises(ValueError, match='MESES'): ecl.carrega_params(T)
    assert 'Res. BCB 571/2026' in P['ref_piso'] and P['prioridade_pd'] == 'interna'

def test_estagio3_lgd_ead_e_piso_da_carteira():
    R = _est(_ops(dias_atraso=[120, 800, 120], carteira_bcb=['C5', 'C1', 'C1'], lgd=[0.10, 0.10, 0.90]))
    assert R.estagio.tolist() == [3, 3, 3]
    assert R.provisao.iloc[0] == pytest.approx(500.0) and R.piso_aplicado.iloc[0] and R.piso_pct.iloc[0] == 0.50          # C5, menos de 1 mês: 50% > LGD 10%
    assert R.provisao.iloc[1] == pytest.approx(1000.0) and R.piso_pct.iloc[1] == 1.0                                       # C1, 23 meses: 100%
    assert R.provisao.iloc[2] == pytest.approx(900.0) and not R.piso_aplicado.iloc[2]                                      # LGD 90% > piso de 5,5%

def test_lgd_pela_garantia_e_cobertura():
    o = _ops(lgd=np.nan, tipo_garantia='imoveis', valor_garantia=500.0); R = _est(o)
    assert R.lgd.iloc[0] == pytest.approx(0.5 * P['lgd']['imoveis'] + 0.5 * P['lgd']['sem_garantia'])
    assert _est(_ops(lgd=np.nan)).lgd.iloc[0] == P['lgd']['sem_garantia']

# ---------------------------------------------------------------- PD: prioridade, fallback, cruzamento de entidade
def _base_pd():
    ids = [f'{i:08d}000100' for i in range(1, 8)]
    edf = dict(zip(ids, [0.010, 0.012, 0.011, 0.020, 0.30, 0.31, 0.32]))
    return ids, edf, _base(edf=edf, grau=dict(zip(ids, ['G4', 'G4', 'G4', 'G5', 'G7', 'G7', 'G7'])), setor=dict(zip(ids, ['Energia'] * 3 + ['Comércio'] * 4)),
                           curvas={ids[0]: pdm.curva_de_pd12(0.010)}, controladores={'55555555000155': ids[1]})

def test_prioridade_pd_nos_dois_modos():
    ids, edf, b = _base_pd(); ops = _ops(cnpj=[ids[0], '99999999000101'], pd_interna_12m=[0.5, 0.04])
    i = pdm.pd_referencia(ops, b, 'interna'); m = pdm.pd_referencia(ops, b, 'mercado')
    assert i.fonte_pd.iloc[0] == pdm.FONTE_INTERNA and i.pd_usada.iloc[0] == 0.5 and i.fonte_pd_alternativa.iloc[0] == pdm.FONTE_KMV and i.pd_alternativa.iloc[0] == pytest.approx(0.010, rel=1e-6)
    assert m.fonte_pd.iloc[0] == pdm.FONTE_KMV and m.pd_usada.iloc[0] == pytest.approx(0.010, rel=1e-6) and m.pd_alternativa.iloc[0] == 0.5
    assert i.pd_usada.iloc[1] == m.pd_usada.iloc[1] == 0.04 and i.fonte_pd.iloc[1] == pdm.FONTE_INTERNA
    with pytest.raises(ValueError, match='prioridade_pd'): pdm.pd_referencia(ops, b, 'outra')

def test_edf_so_sinaliza_quando_a_pd_interna_prevalece():
    R = _est(_ops(pd_interna_12m=0.006), ref_pd=0.03, origem=0.005)
    assert R.pd_usada.iloc[0] == 0.006 and R.sicr_mercado_sinalizado.iloc[0] and R.estagio.iloc[0] == 1 and R.ecl_12m.iloc[0] == pytest.approx(0.006 * 0.45 * 1000)      # ECL e estágio pela interna; EDF sinaliza
    with pytest.raises(ValueError, match='prioridade_pd'):
        T = ecl.parametros_df(); T.loc[T.chave == 'prioridade_pd', 'valor'] = 'x'; ecl.carrega_params(T)

def test_fallback_setor_grau_e_pd_de_ultimo_recurso():
    ids, edf, b = _base_pd()
    ops = _ops(cnpj=['99999999000101', '99999999000102', '99999999000103', ''], rating_interno=['G4', 'G7', '', 'G4'], setor=['Energia', 'Zzz', '', 'Energia'])
    r = pdm.pd_referencia(ops, b)
    assert r.fonte_pd.iloc[0].startswith(pdm.FONTE_SETGRAU) and r.pd_usada.iloc[0] == pytest.approx(0.011)
    assert r.fonte_pd.iloc[1].startswith(pdm.FONTE_GRAU) and r.pd_usada.iloc[1] == pytest.approx(0.31)
    assert r.fonte_pd.iloc[2] == pdm.FONTE_NENHUMA and r.ultimo_recurso.iloc[2] and r.pd_usada.iloc[2] == pytest.approx(float(pd.Series(edf).median()))
    assert r.ultimo_recurso.iloc[3]                                                       # sem CNPJ: nem setor × grau nem grau
    R = ecl.calcula(ops.assign(pd_originacao=0.001), b, P)
    assert R.pd_ultimo_recurso.tolist() == [False, False, True, True] and R.estagio.iloc[2] == 1 and 'último recurso' in R.alertas.iloc[2]     # mediana da amostra não gera SICR

def test_casamento_exato_raiz_grupo_nenhum():
    ids, edf, b = _base_pd(); cn = [ids[0], ids[0][:8] + '000299', '55555555000155', '55555555000236', '99999999000101', '']
    K = pdm.casa(pd.Series(cn), b)
    assert K.casamento.tolist() == ['exato', 'raiz', 'grupo', 'grupo', 'nenhum', 'nenhum'] and K.cnpj_kmv.tolist() == [ids[0], ids[0], ids[1], ids[1], '', '']
    R = ecl.calcula(_ops(cnpj=cn, pd_interna_12m=[np.nan] * 3 + [0.07, np.nan, np.nan]), b, P)
    assert R.casamento.tolist() == K.casamento.tolist() and R.suporte_grupo.tolist() == [False, False, True, True, False, False]
    assert R.fonte_pd.iloc[2] == pdm.FONTE_SUPORTE and R.pd_usada.iloc[2] == pytest.approx(0.012) and 'não é PD do tomador' in R.alertas.iloc[2]
    assert R.fonte_pd.iloc[3] == pdm.FONTE_INTERNA and R.pd_usada.iloc[3] == 0.07 and 'PD alternativa' in R.alertas.iloc[3]      # a interna do tomador prevalece sobre a controladora
    assert ecl.divergencias(R).empty                                                      # controladora não entra na comparação interna × EDF

def test_cnpj_vazio_gera_aviso_e_nao_cruza():
    o = layout.exemplo_linhas(); o.loc[0, 'cnpj'] = None; o.loc[1, 'cnpj'] = ''
    ops, av = layout.valida(o, DB); assert ops.cnpj.iloc[:2].tolist() == ['', ''] and any('2 operação(ões) sem identificação' in a and 'linha(s) 2, 3' in a for a in av)
    R = ecl.calcula(ops, _base(edf={'11111111000111': 0.02}), P)
    assert R.sem_identificacao.sum() == 2 and (R.casamento.iloc[:2] == 'nenhum').all() and R.fonte_pd.iloc[0] == pdm.FONTE_INTERNA and 'sem identificação do tomador' in R.alertas.iloc[0]
    o.loc[0, 'cnpj'] = 'abc'
    with pytest.raises(ValueError, match='14 dígitos'): layout.valida(o, DB)

def test_evento_da_controladora_alerta_sem_levar_ao_estagio_3():
    ids, edf, b = _base_pd(); b.eventos = {ids[1]: 'evento formal IPE (episódio de default em curso)'}
    R = ecl.calcula(_ops(cnpj=['55555555000155', ids[1][:8] + '000299']), b, P)
    assert R.estagio.tolist() == [1, 3] and 'controladora com evento formal' in R.alertas.iloc[0]

def test_originacao_no_painel_da_companhia_casada():
    pa = pd.DataFrame(dict(cnpj=[CN, CN], data=pd.to_datetime(['2024-06-30', '2024-09-30']), EDF=[0.01, 0.03])); b = _base(edf={CN: 0.02}, painel=pa, controladores={'55555555000155': CN})
    o = _ops(data_contratacao='2024-10-15', data_vencimento='2027-10-15', pd_originacao=0.5)
    S = pdm.serie_sicr(o, b); assert S.pd_originacao.iloc[0] == 0.03 and S.pd_atual_sicr.iloc[0] == 0.02 and S.serie_sicr.iloc[0] == 'EDF KMV'
    S = pdm.serie_sicr(o.assign(cnpj='55555555000155'), b); assert S.pd_originacao.iloc[0] == 0.03 and 'controladora' in S.fonte_pd_originacao.iloc[0]
    S = pdm.serie_sicr(_ops(data_contratacao='2020-01-15', data_vencimento='2027-10-15', pd_originacao=0.5), b); assert S.pd_originacao.iloc[0] == 0.5 and S.serie_sicr.iloc[0] == ''     # sem painel na data

# ---------------------------------------------------------------- piso sobre o saldo bruto, falência, suporte de grupo
def test_piso_incide_sobre_o_saldo_e_nao_sobre_o_limite():
    R = _est(_ops(dias_atraso=120, carteira_bcb='C5', lgd=0.10, limite_nao_utilizado=400.0, ccf=0.5))
    assert R.ead.iloc[0] == 1200.0 and R.provisao.iloc[0] == pytest.approx(500.0) and R.piso_aplicado.iloc[0]      # 50% × saldo 1000 (não × EAD 1200)

def test_falencia_provisiona_100_por_cento():
    R = _est(_ops(falencia=['sim', 'não'], lgd=0.45))
    assert R.estagio.tolist() == [3, 1] and R.estagio_interno.tolist() == [3, 1] and R.provisao.iloc[0] == pytest.approx(1000.0) and R.piso_pct.iloc[0] == 1.0 and 'art. 77' in R.motivo_estagio.iloc[0]
    b = _base(edf={CN: 0.02}); b.falidas = {CN}
    R = ecl.calcula(_ops(cnpj=[CN, CN[:8] + '000299', '99999999000101']), b, P)                 # cadastro CVM: o próprio tomador (CNPJ ou raiz)
    assert R.falencia.tolist() == [True, True, False] and 'cadastro CVM' in R.motivo_estagio.iloc[0] and R.provisao.iloc[1] == pytest.approx(1000.0) and R.estagio_interno.iloc[0] == 1
    b = _base(edf={CN: 0.02}); b.cita_falencia = {CN}
    R = ecl.calcula(_ops(), b, P); assert R.estagio.iloc[0] == 1 and 'conferir se foi decretada' in R.alertas.iloc[0]        # menção no IPE não basta

@pytest.mark.skipif(not glob.glob(os.path.join(HIST, 'resultado_*.csv')), reason='sem histórico: rode run_all.py')
def test_falidas_vem_do_cadastro_cvm():
    assert '11395624000171' in pdm.carrega_base(HIST).falidas

def test_suporte_de_grupo_moderado_piora_um_grau():
    import migracao
    ids, edf, b = _base_pd(); sub = '55555555000155'; o = _ops(cnpj=sub)
    b.suporte = {sub: 'forte'}; f = pdm.pd_referencia(o, b).pd_usada.iloc[0]
    b.suporte = {sub: 'moderado'}; R = ecl.calcula(o, b, P); esc = migracao.carrega_escala()
    g = migracao.edf_para_grau(np.array([0.012]), esc)[0]; alvo = float(esc.pd_ref.iloc[list(esc.grau).index(g) + 1])
    assert f == pytest.approx(0.012) and R.pd_usada.iloc[0] == pytest.approx(alvo) and alvo > f and '1 rating pior' in R.fonte_pd.iloc[0] and 'PD usada' in R.alertas.iloc[0]
    b.curvas = {sub: pdm.curva_de_pd12(0.033)}                                        # curva de crédito do emissor (já penalizada) tem precedência
    assert pdm.pd_referencia(o, b).pd_usada.iloc[0] == pytest.approx(0.033)

def test_curva_acumulada_interpola_e_estende():
    c = pdm.curva_de_pd12(0.02); assert pdm.acumulada(1.0, c) == pytest.approx(0.02) and pdm.acumulada(2.0, c) == pytest.approx(1 - 0.98 ** 2)
    assert pdm.acumulada(15.0, c) == pytest.approx(1 - 0.98 ** 15, rel=1e-6) and pdm.acumulada(0.0, c) == 0

# ---------------------------------------------------------------- base simulada e XLSX
precisa_hist = pytest.mark.skipif(not glob.glob(os.path.join(HIST, 'resultado_*.csv')), reason='sem histórico: rode run_all.py')

@pytest.fixture(scope='module')
def carteira():
    B = pdm.carrega_base(HIST); a = simulada.gera(B); ops, av = layout.valida(a, B.data)
    return B, a, ops, av, ecl.calcula(ops, B, P)

@precisa_hist
@pytest.mark.parametrize('semente', [simulada.SEMENTE, 1, 7])
def test_simulada_proporcoes(carteira, semente):
    B = carteira[0]; ops, _ = layout.valida(simulada.gera(B, semente=semente), B.data); R = ecl.calcula(ops, B, P)
    assert len(R) == 150 and R.simulada.all() and R.provisao.notna().all() and (R.provisao >= 0).all()
    assert (ops.dias_atraso.between(31, 90)).sum() == 7 and 0.02 <= (R.estagio == 3).mean() <= 0.04 and (R.estagio == 2).sum() >= 5      # atrasos dosados; o SICR não é
    assert (R.serie_sicr[R.sicr] != 'sem comparação').all()
    M = ecl.calcula(ops, B, PM)
    assert R.sicr_mercado_sinalizado.sum() > 0 and not M.sicr_mercado_sinalizado.any() and (M.estagio == 2).sum() < 0.5 * len(M)
    assert (M.sicr_mercado_persistente <= M.sicr_mercado).all() and M.persistencia_verificavel[M.serie_sicr == 'EDF KMV'].mean() > 0.95
    assert not R.motivo_estagio.str.startswith('SICR de mercado').any()                     # modo interna: estágio nunca pelo mercado
    assert set(R.casamento) == set(pdm.CASAMENTOS) and R.sem_identificacao.sum() == 5 and R.pd_ultimo_recurso.sum() >= 2 and R.suporte_grupo.sum() == 8

@precisa_hist
def test_simulada_reprodutivel_e_originacao_sem_ruido(carteira):
    B, a, ops, av, R = carteira
    pd.testing.assert_frame_equal(a, simulada.gera(B)); assert not simulada.gera(B, semente=1).equals(a) and any('sem identificação' in x for x in av)
    h = R.serie_sicr == 'EDF KMV'; assert h.sum() > 80 and R.fonte_pd_originacao[h].str.startswith('EDF do painel KMV').all()      # originação de mercado: do painel, sem ruído
    assert R.provisao.sum() == pytest.approx(ecl.resumo_estagios(R).query('estagio == "Total"').provisao.iloc[0])
    d = ecl.diagnostico_estagio2(R); assert len(d) == (R.estagio == 2).sum() and (d.razao_vida_12m >= 1 - 1e-9).all()

@precisa_hist
def test_simulada_pd_interna_ttc(carteira):
    import migracao
    B, a, ops, av, R = carteira; esc = migracao.carrega_escala(); centro = dict(zip(esc.grau, esc.pd_ref)); hist = simulada.historico_edf(B)
    com = a[a.pd_interna_12m.notna()]; assert (com.rating_interno != '').all() and np.allclose(com.pd_interna_12m, com.rating_interno.map(centro))     # PD do centro do grau, rating coerente
    assert a.pd_originacao.dropna().isin(esc.pd_ref).all()                                                                  # originação interna na mesma escala
    db = pd.Timestamp(B.data); K = pdm.casa(a.cnpj, B); dif = []
    for c, g in zip(K.cnpj_kmv[com.index], com.rating_interno):
        if c: i = simulada.indice_ttc(hist, c, db, esc); assert i is not None; dif.append(list(esc.grau).index(g) - i)
    dif = np.abs(dif); assert len(dif) > 80 and dif.max() <= 1 and 0.65 <= (dif == 0).mean() <= 0.95
    assert com.groupby('cnpj').pd_interna_12m.nunique()[lambda x: x.index != ''].max() == 1                                 # o mesmo tomador, o mesmo rating

@precisa_hist
def test_simulada_pd_interna_nao_segue_o_mercado(carteira):
    B, R = carteira[0], carteira[4]; esc_ = simulada.historico_edf(B)
    m = R.pd_interna.notna() & (R.casamento == 'exato'); assert (R.pd_interna[m] / R.pd_mercado[m]).median() < 0.9      # TTC abaixo da EDF pontual no choque

def test_indice_ttc_media_de_12_trimestres_minimo_4():
    import migracao
    esc = migracao.carrega_escala(); datas = pd.date_range('2022-03-31', periods=16, freq='QE'); v = np.r_[np.full(4, 0.5), np.full(12, 0.01)]
    pa = pd.DataFrame(dict(cnpj=CN, data=datas, EDF=v)); h = simulada.historico_edf(_base(painel=pa))
    g = lambda x: list(esc.grau).index(migracao.edf_para_grau(np.array([x]), esc)[0])
    assert simulada.indice_ttc(h, CN, pd.Timestamp('2025-12-31'), esc) == g(0.01)                   # os 4 trimestres mais antigos (50%) ficam fora dos 12
    assert simulada.indice_ttc(h, CN, datas[3], esc) == g(0.5) and simulada.indice_ttc(h, CN, datas[2], esc) is None

@precisa_hist
def test_universo_fora_da_carteira(carteira):
    B, R = carteira[0], carteira[4]; F = ecl.fora_da_carteira(R, B)
    assert not set(F.cnpj) & set(R[R.casamento.isin(['exato', 'raiz'])].cnpj_kmv) and F.edf.is_monotonic_decreasing and B.data_ant < B.data and F.edf_semana_anterior.notna().mean() > 0.8

@precisa_hist
def test_xlsx_resultado_auditavel(carteira):
    import hashlib, io
    B, a, ops, av, R = carteira; raw = b'arquivo enviado'
    kw = dict(data_kmv=B.data, prioridade=P['prioridade_pd'], ref_piso=P['ref_piso'], avisos=av, fora=ecl.fora_da_carteira(R, B), semente=simulada.SEMENTE)
    X = pd.read_excel(io.BytesIO(ecl.xlsx_resultado(R, ecl.resumo_estagios(R), ecl.parametros_df(), False, arquivo=raw, **kw)), sheet_name=None)
    assert list(X) == ['Operacoes', 'Resumo', 'Divergencias', 'Avisos', 'Fora_da_carteira', 'Parametros', 'Leia-me'] and len(X['Operacoes']) == len(a)
    assert {'casamento', 'pd_usada', 'pd_alternativa', 'fonte_pd', 'suporte_grupo', 'sem_identificacao', 'pd_ultimo_recurso', 'motivo_estagio', 'piso_pct', 'piso_aplicado'} <= set(X['Operacoes'].columns)
    leia = ' | '.join(X['Leia-me'].valor.astype(str)); assert B.data in leia and 'interna' in leia and 'Res. BCB 352/2023' in leia and hashlib.sha256(raw).hexdigest() in leia
    av_x = X['Avisos']; assert (av_x.tipo == 'SICR sinalizado pelo mercado').sum() == R.sicr_mercado_sinalizado.sum() and av_x[av_x.tipo == 'SICR sinalizado pelo mercado'].razao_relativa.notna().all()
    av_x = X['Avisos']; assert (av_x.tipo == 'aviso').sum() == len(av) and av_x.set_index('descricao').valor['PD de último recurso'] == R.pd_ultimo_recurso.sum()
    Y = pd.read_excel(io.BytesIO(ecl.xlsx_resultado(R, ecl.resumo_estagios(R), ecl.parametros_df(), True, **kw)), sheet_name='Leia-me')
    assert f'semente {simulada.SEMENTE}' in ' '.join(Y.valor.astype(str))
