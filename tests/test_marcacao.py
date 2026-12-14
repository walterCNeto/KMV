"""Critério de marcação (aplicacoes/marcacao.py), negócios da B3 e PLA sem carry, em casos sintéticos."""
import os, sys
import numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from aplicacoes import consistencia as cons, debentures as db, juros, marcacao as mc, marcacao_rodada as mr, negocios, preco

REF = pd.Timestamp('2026-12-11')
def curva(pre=0.12, ipca=0.06): return juros.Curva(lambda t: pre + 0 * np.asarray(t, float), lambda t: ipca + 0 * np.asarray(t, float), 'plana')
INCLINADA = juros.Curva(lambda t: 0.11 + 0.004 * np.asarray(t, float), lambda t: 0.06 + 0.002 * np.asarray(t, float), 'inclinada')

def fluxo(idx, c=0.02, p=1.0, saldo=1000.0, venc='2030-12-11', cv=None, **kw):
    return mc.cronograma(saldo, REF, venc, idx, cv or curva(), c=c, p=p, **dict(dict(amortiza=False, meses=6), **kw))

@pytest.mark.parametrize('idx', ['DI+', '%DI', 'IPCA+', 'PRE'])
def test_pct_di_pu_ida_e_volta(idx):
    F = fluxo(idx, cv=INCLINADA)
    for pct in (95.0, 108.0, 130.0):
        assert mc.pct_di_de_pu(F, INCLINADA, idx, mc.pu_de_pct_di(F, INCLINADA, idx, pct)) == pytest.approx(pct, abs=1e-7)

@pytest.mark.parametrize('idx', ['DI+', '%DI', 'IPCA+', 'PRE'])
def test_taxa_e_spread_ida_e_volta(idx):
    F = fluxo(idx, cv=INCLINADA); dur = mc.duration(F, INCLINADA, idx)
    pu = mc.pu_de_spread(F, INCLINADA, idx, 150.0, dur)
    assert mc.spread_de_pu(F, INCLINADA, idx, pu, dur) == pytest.approx(150.0, abs=1e-6)
    y = mc.taxa_de_pu(F, INCLINADA, idx, pu)
    assert mc.pu_de_taxa(F, INCLINADA, idx, y) == pytest.approx(pu, abs=1e-7)
    assert db.spread_credito(idx, db.taxa_de_spread(idx, 0.015, dur, INCLINADA), dur, INCLINADA) == pytest.approx(0.015, abs=1e-12)

@pytest.mark.parametrize('idx, c, p, y', [('DI+', 0.025, 1.0, 2.5), ('%DI', 0.0, 1.07, 107.0), ('IPCA+', 0.065, 1.0, 6.5), ('PRE', 0.13, 1.0, 13.0)])
def test_pu_na_taxa_de_emissao_no_inicio_e_o_vna(idx, c, p, y):
    F = fluxo(idx, c=c, p=p)
    assert mc.pu_de_taxa(F, curva(), idx, y) == pytest.approx(1000.0, abs=1e-8)

def test_cpr_zero_e_o_fluxo_sem_pre_pagamento():
    a = fluxo('IPCA+', amortiza=True, meses=1, cpr=0.0); b = fluxo('IPCA+', amortiza=True, meses=1)
    pd.testing.assert_frame_equal(a, b)
    assert np.allclose(a.amortizacao, 1000 / len(a))      # SAC puro
    c = fluxo('IPCA+', amortiza=True, meses=1, cpr=0.2)
    assert c.amortizacao.sum() == pytest.approx(1000.0) and c.amortizacao.iloc[0] > a.amortizacao.iloc[0] and (c.t * c.total).sum() / c.total.sum() < (a.t * a.total).sum() / a.total.sum()
    assert c.amortizacao.iloc[0] == pytest.approx(1000 / len(a) + (1000 - 1000 / len(a)) * (1 - 0.8 ** (1 / 12)))

def test_termos_do_indice():
    assert mc.termos('105% do DI', '%DI') == (pytest.approx(1.05), 0.0)
    assert mc.termos('DI + 0,9%', 'DI+') == (1.0, pytest.approx(0.009))
    assert mc.termos('IPCA + 6,2%', 'IPCA+') == (1.0, pytest.approx(0.062))
    assert mc.termos('', 'PRE') == (1.0, 0.0)

def _neg(linhas): return pd.DataFrame(linhas, columns=['data', 'spread_bps', 'volume', 'n_negocios'])

def test_filtro_de_outliers():
    N = _neg([('2026-12-11', 200.0, 10.0, 2), ('2026-12-11', 260.0, 30.0, 1), ('2026-12-11', 900.0, 100.0, 5)])
    x = mc.filtra_negocios(N, 210.0, 100.0)
    assert x.spread_bps.tolist() == [200.0, 260.0]
    s, disp, n, vol = mc.agrega_negocios(x)
    assert s == pytest.approx(245.0) and n == 3 and vol == 40 and disp == pytest.approx(np.sqrt(0.25 * 45 ** 2 + 0.75 * 15 ** 2))
    assert mc.filtra_negocios(N, np.nan, 100.0).spread_bps.tolist() == [900.0]      # sem indicativa, a referência é a mediana ponderada por volume

def _tabela(mse_b=400.0, mse_c=100.0):
    linhas = [dict(classe='tributado', metodo=m, faixa_papeis='todas', faixa_valor='todas', n=50, mediana_abs_bp=1.0, p90_abs_bp=p, mse=e)
              for m, p, e in (('negocios', 10.0, 1.0), ('indicativa', 20.0, 1.0), ('emissor', 30.0, 1.0), ('combinacao', 40.0, 1.0), ('modelo', 50.0, 1.0),
                              ('comparaveis_comum', 1.0, mse_b), ('modelo_comum', 1.0, mse_c))]
    return pd.DataFrame(linhas)

def test_pesos_somam_um_e_seguem_o_inverso_do_erro():
    wb, wc = mc.pesos(400.0, 100.0)
    assert wb + wc == pytest.approx(1.0) and wc / wb == pytest.approx(4.0)
    assert mc.pesos(400.0, 100.0, tem_b=False) == (0.0, 1.0) and mc.pesos(400.0, np.nan, tem_c=False) == (1.0, 0.0)
    assert mc.pesos(np.nan, 100.0) == (0.5, 0.5) and mc.pesos(1.0, 1.0, False, False) == (0.0, 0.0)

def test_a_hierarquia_desce_de_nivel():
    alvo = dict(spread_ind=200.0, s_emissor=220.0, s_comp=300.0, s_modelo=100.0, n_comp=7, classe='tributado', faixa_papeis='1', faixa_valor='sem ações')
    neg = _neg([('2026-12-10', 210.0, 10.0, 2), ('2026-12-11', 230.0, 10.0, 1)])
    T = _tabela()
    r = mc.hierarquia(alvo, neg, T, REF)
    assert r['nivel'] == 1 and r['spread_bps'] == pytest.approx(220.0) and r['n_negocios'] == 3 and r['p90_bps'] == 10
    assert mc.hierarquia(alvo, neg, T, REF, min_negocios=4)['nivel'] == 2
    assert mc.hierarquia(alvo, neg, T, REF, n=1)['nivel'] == 2                          # só o negócio de 11/12 cabe na janela
    assert mc.hierarquia(dict(alvo, spread_ind=np.nan), None, T, REF)['nivel'] == 3
    r = mc.hierarquia(dict(alvo, spread_ind=np.nan, s_emissor=np.nan), None, T, REF)
    assert r['nivel'] == 4 and r['peso_comparaveis'] + r['peso_modelo'] == pytest.approx(1) and r['spread_bps'] == pytest.approx(0.2 * 300 + 0.8 * 100)
    r = mc.hierarquia(dict(alvo, spread_ind=np.nan, s_emissor=np.nan, s_comp=np.nan), None, T, REF)
    assert r['nivel'] == 5 and r['spread_bps'] == 100 and r['peso_modelo'] == 1
    assert mc.hierarquia(dict(alvo, spread_ind=np.nan, s_emissor=np.nan, s_comp=np.nan, s_modelo=np.nan), None, T, REF)['nivel'] == 0

def _universo(n, grau='G3', dur=3.0, setor='x'):
    return pd.DataFrame(dict(papel=[f'P{i}' for i in range(n)], raiz=[f'{i:08d}' for i in range(n)], grupo='DI', classe='tributado', setor=setor, grau=grau, duration=dur,
                             spread_ind=np.arange(n) * 10.0 + 100))

def test_filtro_de_qualidade_dos_comparaveis():
    alvo = dict(papel='alvo', raiz='99999999', grupo='DI', classe='tributado', setor='x', grau='G3', duration=3.0)
    assert np.isnan(mc.comparaveis(_universo(4), alvo)[0]) and mc.comparaveis(_universo(4), alvo)[1] == 4      # menos de 5
    s, n, _ = mc.comparaveis(_universo(5), alvo)
    assert n == 5 and s == 120
    for ruim in (dict(grau='G5'), dict(dur=5.5), dict(setor='y')): assert mc.comparaveis(_universo(8, **ruim), alvo)[1] == 0
    for bom in (dict(grau='G4'), dict(grau='G2'), dict(dur=5.0), dict(dur=1.0)): assert mc.comparaveis(_universo(5, **bom), alvo)[1] == 5
    assert mc.comparaveis(_universo(5).assign(raiz='99999999'), alvo)[1] == 0      # o próprio emissor não é comparável
    assert mc.comparaveis(_universo(1, grau='G3'), alvo, filtro=False)[1] == 1

def test_mesmo_emissor_interpola_e_esconde_o_proprio_papel():
    U = _universo(3).assign(raiz='11111111', duration=[1.0, 2.0, 3.0], spread_ind=[100.0, 999.0, 300.0])
    assert mc.mesmo_emissor(U, dict(papel='P1', raiz='11111111', grupo='DI', classe='tributado', duration=2.0))[0] == pytest.approx(200.0)

def test_faixa_de_liquidez_com_poucos_erros_usa_a_agregada():
    E = pd.DataFrame(dict(classe='tributado', metodo='modelo', faixa_papeis=['1'] * 20 + ['2-3'] * 3, faixa_valor='sem ações', erro_bp=[10.0] * 20 + [100.0] * 3))
    T = mc.tabela_erros(E)
    assert mc.linha_faixa(T, 'tributado', 'modelo', '1', 'sem ações').p90_abs_bp == 10
    assert mc.linha_faixa(T, 'tributado', 'modelo', '2-3', 'sem ações').n == 23      # célula com 3 erros: vale o valor de mercado
    assert mc.linha_faixa(T, 'isento', 'modelo', '1', 'sem ações').n == 20           # sem erros do tratamento, os dos tributados

def test_negocios_da_b3_leitura_e_parada():
    cols = ['RptDt', 'TradeDate', 'TckrSymb', 'InstrumentCode', 'ISIN', 'Issuer', 'SettlementDt', 'Quantity', 'Minimum', 'Average', 'Maximum', 'Closing', 'ReferencePrice', 'NumberOfTrades',
            'Volume', 'BusinessClass', 'Osc']
    def linha(tipo, papel): return ['2026-12-11T00:00:00', '2026-12-11T00:00:00', papel, tipo, None, 'x', '2026-12-14T00:00:00', 10, 1.0, 2.0, 3.0, 2.0, 2.0, 4, 20.0, 'EXTRAGRUPO', '0']
    paginas = {1: [linha('LCA', 'A'), linha('DEB', 'D1')], 2: [linha('DEB', 'D2'), linha('CRA', 'C1'), linha('CCB', 'Z')], 3: [linha('CCB', 'Z2')]}
    lidas = []
    def pagina(data, p): lidas.append(p); return dict(columns=[dict(name=c) for c in cols], values=paginas[p], pageCount=50)
    t = negocios.baixa_dia('2026-12-11', pagina)
    assert t.papel.tolist() == ['D1', 'D2', 'C1'] and lidas == [1, 2] and t.data.iloc[0] == '2026-12-11' and t.liquidacao.iloc[0] == '2026-12-14' and t.n_negocios.sum() == 12

def test_sem_vna_os_negocios_nao_viram_taxa():
    P = pd.DataFrame(dict(papel=['X'], tipo=['CRI/CRA'], indexador=['IPCA+'], duration=[3.0], sem_vna=[True]))
    N = pd.DataFrame(dict(data=['2026-12-11'], papel=['X'], pu_medio=[1200.0], volume=[1.0], n_negocios=[5]))
    vazio = pd.DataFrame(dict(papel=[], data=[], evento=[])); d = pd.DataFrame(dict(papel=['X']))
    T = dict(taxas=pd.DataFrame(dict(papel=[])), curva=curva())
    x, ind = mr.negocios_em_spread(N, P, {'X': fluxo('IPCA+')}, d, pd.DataFrame(dict(papel=[])), vazio, '2026-12-11', {REF: T}, None, None, None)
    assert not len(x) and not len(ind)

# ------------------------------------------------------------------ PLA sem carry
def _caso(idx, cupom_em=None):
    """Um papel cujo PU é o do motor nos dois dias (10 e 11/12) com a mesma curva e a mesma taxa."""
    d0, d1 = pd.Timestamp('2026-12-10'), REF
    y = {'DI+': 2.0, '%DI': 108.0, 'IPCA+': 7.0, 'PRE': 13.0}[idx]
    cdi = pd.Series(12.0, index=pd.bdate_range('2026-01-01', '2026-12-31'))
    s = dict(papel='TESTE1', vna=1000.0, vne=1000.0, data_vencimento=pd.Timestamp('2030-06-14'), percentual_indice=104.0 if idx == '%DI' else np.nan,
             juros_taxa=0.0 if idx == '%DI' else {'DI+': 2.0, 'IPCA+': 7.0, 'PRE': 13.0}[idx], data_vna=pd.NaT, inicio_rentabilidade=pd.Timestamp('2025-06-16'), juros_cada=6.0,
             juros_unidade='MESES', juros_carencia=pd.NaT, cnpj_emissor='11111111000111', incentivada=False)
    datas = [pd.Timestamp(cupom_em)] if cupom_em else [pd.Timestamp('2026-12-15')]
    datas += [pd.Timestamp(x) for x in ('2027-06-15', '2027-12-15', '2028-06-15', '2030-06-14')]
    agenda = pd.DataFrame(dict(papel='TESTE1', data=datas, evento=['Juros'] * (len(datas) - 1) + ['Vencimento'], tipo='', valor=0.0))
    snd = pd.DataFrame([s]); dias = {}
    for d in (d0, d1):
        x = pd.DataFrame([dict(papel='TESTE1', indexador=idx, taxa_indicativa=y, duration_anos=3.0, pu=np.nan, pct_par=np.nan, vencimento='14/06/2030')])
        dia = dict(taxas=x, curva=curva(), var_ipca=0.004)
        inst, F = cons.monta_instrumento(next(x.itertuples()), snd.set_index('papel').loc['TESTE1'], agenda, d, dia, cdi, None, juros.flat_forward(curva()))
        pu = preco.pv_mercado(F, juros.flat_forward(curva()), idx, y / 100)
        x['pu'] = pu; x['pct_par'] = 100 * pu / (inst['saldo'] * inst['acumulado']); dias[d] = dia
    return d0, d1, dias, snd, agenda, cdi

@pytest.mark.parametrize('idx', ['DI+', '%DI', 'IPCA+', 'PRE'])
@pytest.mark.parametrize('cupom', [None, '2026-12-11'])
def test_pla_sem_carry_nos_dois_lados(idx, cupom):
    """Curva e taxa iguais nos dois dias: o PU muda (juros do dia, e o cupom quando há), mas o P&L de risco é zero no observado e no explicado."""
    d0, d1, dias, snd, agenda, cdi = _caso(idx, cupom)
    T = cons.pla_dia(d0, d1, dias[d0], dias[d1], snd, agenda, cdi, None)
    assert len(T) == 1 and bool(T.evento.iloc[0]) == bool(cupom) and bool(T.empate.iloc[0])
    x = T.iloc[0]
    assert abs(x.delta_pu) > 0.1 and (not cupom or x.delta_pu < -10)
    assert abs(x.hpl_bp) < 0.01 and abs(x.rtpl_bp) < 1e-6 and abs(x.rtpl_sens_bp) < 1e-6

def test_agenda_com_os_eventos_ja_pagos():
    texto = ('PU de Eventos - Gerado em x\n\nData\tAtivo\tTipo de Evento\tPU   de Evento\t Situação\tLiquidação\t\n'
             '09/12/2026\tAAA11\tJuros\t30,5\tRegistrado\tLIQUIDADO\t\n09/12/2026\tAAA11\tAmortização\t250,0\tRegistrado\tLIQUIDADO\t\n'
             '10/12/2026\tBBB11\tPrêmio\t2,0\tRegistrado\tLIQUIDADO\t\n10/12/2026\tCCC11\tJuros\t7,0\tRegistrado\tNÃO LIQUIDADO\t\n10/12/2026\tDDD11\tJuros\t7,0\tExcluído\tLIQUIDADO\t\n')
    P = db.le_pagos(texto)
    assert P.papel.tolist() == ['AAA11', 'AAA11', 'BBB11', 'CCC11'] and P.liquidado.tolist() == [True, True, True, False]
    agenda = pd.DataFrame(dict(papel=['AAA11'], data=[pd.Timestamp('2027-06-09')], evento=['Juros'], tipo=[''], valor=[0.0]))
    A = db.agenda_com_pagos(agenda, P, pd.DataFrame(dict(papel=['AAA11', 'CCC11'], vna=[750.0, 1000.0])))
    x = A[(A.papel == 'AAA11') & (A.data == '2026-12-09')].set_index('evento')
    assert x.valor['Amortização'] == pytest.approx(25.0) and 'Juros' in x.index and len(A) == 4      # 250 sobre 1.000 antes do pagamento; o prêmio não entra
    assert cons.pares_fora(P) == {('BBB11', pd.Timestamp('2026-12-10')), ('CCC11', pd.Timestamp('2026-12-10'))}

def test_semaforo_do_pla_so_com_60_dias():
    rng = np.random.default_rng(0); h = rng.normal(size=100)
    assert cons.estatisticas(h, h, dias=59)['zona'] == 'em acompanhamento'
    assert cons.estatisticas(h, h, dias=60)['zona'] == 'verde'
    P = pd.DataFrame(dict(data=['d1'] * 50 + ['d2'] * 50, papel=[f'p{i % 50}' for i in range(100)], indexador='DI+', hpl_bp=h, rtpl_bp=h, rtpl_sens_bp=h, empate=[True, False] * 50,
                          delta_pu=h, carry=0.0, explicado_completo=h, explicado_sens=h, faixa_papeis='1', faixa_valor='sem ações'))
    S = cons.pla_resumo(P, 6)
    assert set(S.corte) == {'total', 'indexador', 'papéis do emissor', 'valor de mercado'} and set(S.zona) <= {'em acompanhamento', ''}
    t = S[(S.corte == 'total') & (S.metodo == 'reavaliação completa') & (S.nivel == 'papel-dia')].set_index('amostra')
    assert t.n['todos os pares'] == 100 and t.n['sem empates'] == 50 and t.empates_pct.iloc[0] == 50
