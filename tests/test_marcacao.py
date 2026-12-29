"""Critério de marcação (aplicacoes/marcacao.py), negócios da B3 e PLA sem carry, em casos sintéticos."""
import os, sys
import numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import fontes
from aplicacoes import cadastro_cri_cra as cad, consistencia as cons, debentures as db, juros, marcacao as mc, marcacao_rodada as mr, negocios, preco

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
    assert mc.filtra_negocios(N, np.nan, 100.0, k=0.0).spread_bps.tolist() == [900.0]      # sem indicativa, a referência é a mediana ponderada por volume
    assert len(mc.filtra_negocios(N, np.nan, 100.0, k=1.0)) == 3      # o limite cresce com a referência: max(900, 100)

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

def test_a_hierarquia_desce_de_degrau():
    alvo = dict(spread_ind=200.0, s_emissor=220.0, s_comp=300.0, s_modelo=100.0, n_comp=7, classe='tributado', faixa_papeis='1', faixa_valor='sem ações')
    neg = _neg([('2026-12-10', 210.0, 10.0, 2), ('2026-12-11', 230.0, 10.0, 1)])
    T = _tabela()
    r = mc.hierarquia(alvo, neg, T, REF)
    assert r['degrau'] == '1' and r['spread_bps'] == pytest.approx(220.0) and r['n_negocios'] == 3 and r['p90_bps'] == 10
    assert mc.hierarquia(alvo, neg, T, REF, min_negocios=4)['degrau'] == '2'
    assert mc.hierarquia(alvo, neg, T, REF, n=1)['degrau'] == '2'                       # só o negócio de 11/12 cabe na janela
    assert mc.hierarquia(dict(alvo, spread_ind=np.nan), None, T, REF)['degrau'] == '3'
    r = mc.hierarquia(dict(alvo, spread_ind=np.nan, s_emissor=np.nan), None, T, REF)
    assert r['degrau'] == '4' and r['peso_comparaveis'] + r['peso_modelo'] == pytest.approx(1) and r['spread_bps'] == pytest.approx(0.2 * 300 + 0.8 * 100)
    r = mc.hierarquia(dict(alvo, spread_ind=np.nan, s_emissor=np.nan, s_comp=np.nan), None, T, REF)
    assert r['degrau'] == '5' and r['spread_bps'] == 100 and r['peso_modelo'] == 1
    assert mc.hierarquia(dict(alvo, spread_ind=np.nan, s_emissor=np.nan, s_comp=np.nan, s_modelo=np.nan), None, T, REF)['degrau'] == ''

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
    paginas[3] = [linha('CCB', 'Z2')]
    t = negocios.baixa_dia('2026-12-11', pagina)
    assert t.papel.tolist() == ['D1', 'D2', 'C1'] and lidas == [1, 2, 3] and t.attrs['coleta']['status'] == 'ok' and t.data.iloc[0] == '2026-12-11' and t.liquidacao.iloc[0] == '2026-12-14' and t.n_negocios.sum() == 12

def test_sem_vna_os_negocios_nao_viram_taxa():
    P = pd.DataFrame(dict(papel=['X'], tipo=['CRI/CRA'], indexador=['IPCA+'], duration=[3.0], sem_vna=[True]))
    N = pd.DataFrame(dict(data=['2026-12-11'], papel=['X'], pu_medio=[1200.0], volume=[1.0], n_negocios=[5]))
    vazio = pd.DataFrame(dict(papel=[], data=[], evento=[])); d = pd.DataFrame(dict(papel=['X']))
    T = dict(taxas=pd.DataFrame(dict(papel=[])), curva=curva())
    x, ind = mr.negocios_em_spread(N, P, {'X': fluxo('IPCA+')}, d, pd.DataFrame(dict(papel=[])), vazio, '2026-12-11', {REF: T}, None, None, None)
    assert not len(x) and not len(ind)

# ------------------------------------------------------------------ nível CPC 46
def _alvo(**kw):
    return dict(dict(papel='X', indexador='DI+', spread_ind=200.0, s_emissor=np.nan, s_comp=np.nan, s_modelo=np.nan, n_comp=0, classe='tributado', grupo='DI', faixa_papeis='1',
                     faixa_valor='sem ações', duration=3.0, pu_par=1000.0, em_default=False, grau='G3', setor='x', raiz='99999999'), **kw)

def _neg_pu(dias, volume=2e6, pu=900.0, classe='EXTRAGRUPO'):
    return pd.DataFrame([dict(data=d, spread_bps=210.0, volume=volume / len(dias), n_negocios=2, pu_medio=pu, quantidade=10.0, classe=classe) for d in dias])

def test_nivel_1_so_com_mercado_ativo():
    T = _tabela(); tres = ['2026-12-09', '2026-12-10', '2026-12-11']
    r = mc.hierarquia(_alvo(), _neg_pu(tres), T, REF)
    assert (r['degrau'], r['nivel_cpc46'], r['dias_com_negocio']) == ('1', 1, 3) and r['volume_janela'] == pytest.approx(2e6)
    assert mc.hierarquia(_alvo(), _neg_pu(tres[1:]), T, REF)['nivel_cpc46'] == 2                  # 2 de 5 dias < 60%
    assert mc.hierarquia(_alvo(), _neg_pu(tres, volume=5e5), T, REF)['nivel_cpc46'] == 2          # volume abaixo do mínimo

def test_nivel_cpc46_dos_demais_degraus():
    T = _tabela(); sem = dict(spread_ind=np.nan)
    casos = [(_alvo(), '2', 2), (_alvo(**sem, s_emissor=220.0), '3', 2), (_alvo(**sem, s_comp=300.0), '4', 2), (_alvo(**sem, s_comp=300.0, s_modelo=100.0), '4', 3),
             (_alvo(**sem, s_modelo=100.0), '5', 3)]
    for alvo, degrau, nivel in casos:
        r = mc.hierarquia(alvo, None, T, REF)
        assert (r['degrau'], r['nivel_cpc46']) == (degrau, nivel)

# ------------------------------------------------------------------ degrau D
def test_default_com_negocios_usa_o_pu_medio_e_nao_usa_spread():
    N = _neg_pu(['2026-12-10', '2026-12-11'], pu=250.0, classe='INTRAGRUPO').assign(quantidade=[10.0, 30.0], pu_medio=[200.0, 300.0], spread_bps=np.nan)
    r = mc.marca(_alvo(em_default=True, s_modelo=100.0), fluxo('DI+'), curva(), N, _tabela(), REF)
    assert (r['degrau'], r['nivel_cpc46']) == ('D', 3) and r['pu'] == pytest.approx(275.0) and r['pct_par'] == pytest.approx(27.5) and r['pct_intragrupo'] == pytest.approx(100.0)
    assert all(np.isnan(r[k]) for k in ('spread_bps', 'taxa_pct', 'taxa_pct_di', 'taxa_di_mais', 'p90_bps', 'pu_modelo'))

def test_default_sem_negocios_vale_a_recuperacao_padrao_com_aviso():
    r = mc.marca(_alvo(em_default=True), None, curva(), None, _tabela(), REF)
    assert r['degrau'] == 'D' and r['pu'] == pytest.approx(mc.RECUPERACAO_PADRAO * 1000) and 'recuperação padrão' in r['aviso']
    assert mc.marca(_alvo(em_default=True, pu_par=np.nan), None, curva(), None, _tabela(), REF)['degrau'] == ''

def test_negocios_de_papel_em_default_ficam_sem_spread():
    P = pd.DataFrame(dict(papel=['X'], tipo=['debênture'], indexador=['DI+'], duration=[3.0], em_default=[True]))
    N = pd.DataFrame(dict(data=['2026-12-11'], papel=['X'], pu_medio=[250.0], volume=[1.0], n_negocios=[1], quantidade=[1.0]))
    vazio = pd.DataFrame(dict(papel=[], data=[], evento=[])); d = pd.DataFrame(dict(papel=['X']))
    x, ind = mr.negocios_em_spread(N, P, {}, d, pd.DataFrame(dict(papel=[])), vazio, '2026-12-11', {REF: dict(taxas=pd.DataFrame(dict(papel=[])), curva=curva())}, None, None, None)
    assert len(x) == 1 and np.isnan(x.spread_bps.iloc[0]) and not len(ind)

def test_degrau_1_usa_so_extragrupo():
    T = _tabela(); tres = ['2026-12-09', '2026-12-10', '2026-12-11']
    N = pd.concat([_neg_pu(tres, volume=9e6, classe='INTRAGRUPO').assign(spread_bps=150.0), _neg_pu(tres, volume=2e6)], ignore_index=True)
    r = mc.hierarquia(_alvo(), N, T, REF)
    assert (r['degrau'], r['nivel_cpc46'], r['metodo']) == ('1', 1, mc.DEGRAUS['1']) and r['spread_bps'] == pytest.approx(210)      # o intragrupo a 150 não entra
    assert r['volume_janela'] == pytest.approx(11e6) and r['volume_extra'] == pytest.approx(2e6) and r['pct_intragrupo'] == pytest.approx(100 * 9 / 11)
    um_dia = pd.concat([_neg_pu(tres, volume=9e6, classe='INTRAGRUPO'), _neg_pu(tres[2:], volume=2e6).assign(n_negocios=5)], ignore_index=True)      # extragrupo em 1 dia só
    r = mc.hierarquia(_alvo(), um_dia, T, REF)
    assert (r['degrau'], r['nivel_cpc46'], r['nivel_cpc46_com_intragrupo']) == ('1', 2, 1)

def test_sem_extragrupo_vai_para_a_indicativa_e_so_sem_ela_para_o_2b():
    T = _tabela(); tres = ['2026-12-09', '2026-12-10', '2026-12-11']
    N = _neg_pu(tres, volume=9e6, classe='INTRAGRUPO')
    r = mc.hierarquia(_alvo(), N, T, REF)
    assert (r['degrau'], r['nivel_cpc46'], r['nivel_cpc46_com_intragrupo']) == ('2', 2, 1) and r['spread_bps'] == pytest.approx(_alvo()['spread_ind'])
    r = mc.hierarquia(_alvo(spread_ind=np.nan), N, T, REF)
    assert (r['degrau'], r['nivel_cpc46'], r['metodo'], r['n_negocios']) == ('2b', 2, '(2b) negócios intragrupo', int(N.n_negocios.sum())) and r['spread_bps'] == pytest.approx(210)
    r = mc.hierarquia(_alvo(spread_ind=np.nan), _neg_pu(tres, volume=9e6), T, REF)
    assert r['degrau'] == '1'                                                                  # sem indicativa, o extragrupo continua no degrau 1
    pouco = N.head(1).assign(n_negocios=1)
    assert mc.hierarquia(_alvo(spread_ind=np.nan), pouco, T, REF)['degrau'] not in ('1', '2', '2b')      # o mínimo de negócios vale no 2b

def test_backtest_intragrupo_esconde_o_dia():
    dias = ['2026-12-08', '2026-12-09', '2026-12-10']
    N = pd.DataFrame([dict(papel='X', data=d, spread_bps=s, volume=1.0, n_negocios=5, classe=c)
                      for d, e, i in (('2026-12-08', 100.0, 130.0), ('2026-12-09', 110.0, 130.0), ('2026-12-10', 120.0, 500.0))
                      for s, c in ((e, 'EXTRAGRUPO'), (i, 'INTRAGRUPO'))])
    P = pd.DataFrame(dict(papel=['X'], classe=['tributado'], em_default=[False], evento=[''], sem_vna=[False]))
    ind = pd.DataFrame(dict(papel='X', data=dias, spread_ind=[105.0, 105.0, 105.0]))
    B = mr.backtest_intragrupo(N, ind, P, dias, filtro_bp=1000)
    x = B[(B.alvo == 'negócio extragrupo do dia') & (B.data == '2026-12-10')].iloc[0]
    assert x.real == 120 and x.extra == pytest.approx(105) and x.intra == pytest.approx(130) and x.ind == 105      # o dia escondido não entra na previsão
    R = mr.resumo_intra(B)
    assert {'(i) só negócios extragrupo', '(ii) só negócios intragrupo', '(iii) indicativa ANBIMA da véspera'} <= set(R.preco) and set(R.alvo) == {'negócio extragrupo do dia', 'indicativa do dia'}

# ------------------------------------------------------------------ default pelo emissor
def test_default_sem_negocios_usa_o_emissor_antes_do_padrao():
    N = pd.concat([_neg_pu(['2026-12-10'], volume=3e6, pu=100.0).assign(papel='B'), _neg_pu(['2026-12-11'], volume=1e6, pu=500.0).assign(papel='C'),
                   _neg_pu(['2026-12-11'], volume=9e9, pu=900.0).assign(papel='Z')], ignore_index=True)
    P = pd.DataFrame(dict(papel=['A', 'B', 'C', 'Z'], raiz=['1', '1', '1', '2'], em_default=[True, True, True, True], pu_par=[800.0, 1000.0, 1000.0, 1000.0],
                          especie_snd=['quirografaria'] * 4))
    outra = mr.recuperacoes(P.assign(especie_snd=['garantia_real', 'quirografaria', 'garantia_real', 'quirografaria']), N, REF).set_index('papel')
    assert outra.papeis_default['A'] == 'C' and outra.pct_par_emissor['A'] == pytest.approx(0.5) and np.isnan(outra.pct_par_emissor['B'])      # só a mesma espécie
    assert np.isnan(mr.recuperacoes(P.assign(especie_snd=''), N, REF).pct_par_emissor).all()      # espécie desconhecida não herda
    P = mr.recuperacoes(P, N, REF).set_index('papel')
    assert P.pct_par_emissor['A'] == pytest.approx((0.1 * 3 + 0.5 * 1) / 4) and P.papeis_default['A'] == 'B, C' and P.pct_par_emissor['B'] == pytest.approx(0.5)
    assert np.isnan(P.pct_par_emissor['Z'])
    r = mc.marca(dict(_alvo(em_default=True, pu_par=800.0), pct_par_emissor=P.pct_par_emissor['A'], papeis_default='B, C'), None, curva(), None, _tabela(), REF)
    assert r['degrau'] == 'D' and r['pu'] == pytest.approx(160.0) and 'B, C' in r['aviso']
    proprio = mc.marca(dict(_alvo(em_default=True), pct_par_emissor=0.2), None, curva(), _neg_pu(['2026-12-11'], pu=900.0), _tabela(), REF)
    assert proprio['pu'] == pytest.approx(900.0)                                              # o negócio próprio vem primeiro
    padrao = mc.marca(dict(_alvo(em_default=True), pct_par_emissor=np.nan), None, curva(), None, _tabela(), REF)
    assert padrao['pu'] == pytest.approx(mc.RECUPERACAO_PADRAO * 1000)

# ------------------------------------------------------------------ cadastro de CRI/CRA
@pytest.mark.parametrize('texto, b3, esperado', [
    ('Pré fixada 12,30%', ('DI1', np.nan, np.nan), ('PRE', 12.30)), ('PRÉ + 14,4800% a.a', ('PRE', 0.1, np.nan), ('PRE', 14.48)),
    ('12,4437% a.a.', ('PRE', 1.0, np.nan), ('PRE', 12.4437)), ('12,4437% a.a.', ('DI1', np.nan, np.nan), (None, None)),
    ('CDI', ('DI1', 0.4, 100.0), ('DI+', 0.4)), ('CDI + 12,157 %', ('PRE', 11.75, np.nan), (None, None)), ('CDI + 13,6000 %', ('DI1', 0.6, 100.0), (None, None)),
    ('IPCA + 7,5% a.a.', ('IPCA', np.nan, np.nan), ('IPCA+', 7.5)), ('', ('PRE', 11.0, np.nan), (None, None))])
def test_regras_do_cadastro_sem_deduzir_pela_taxa(texto, b3, esperado):
    idx, taxa, _ = cad.classifica(texto, *b3)
    assert idx == esperado[0] and (idx is None or taxa == pytest.approx(esperado[1]))

def test_cadastro_manual_vale_sobre_o_publico_e_chega_a_marcacao(tmp_path):
    f = tmp_path / 'm.csv'; f.write_text('codigo,indexador,taxa_emissao,vencimento\nCRA1,DI+,"0,5",2029-01-15\nCRA2,,,\n', encoding='utf-8')
    pub = pd.DataFrame(dict(papel=['CRA1', 'CRA3'], indexador=['PRE', ''], taxa_emissao=[12.0, np.nan], vencimento=['', '']))
    K = cad.junta(pub, cad.manual(str(f)))
    assert K.index.tolist() == ['CRA1'] and K.indexador['CRA1'] == 'DI+' and K.taxa_emissao['CRA1'] == 0.5
    t = pd.DataFrame([dict(papel='CRA1', indexador='outro', indice='', taxa_indicativa=18.0, pu=990.0, pct_par=99.0, devedor='X', cnpj_emissor='', duration_anos=2.0,
                           vencimento=pd.Timestamp('2029-01-15'))])
    linhas, fluxos = mr.papeis_cri_cra(t, '2026-12-11', curva(), dict(quirografaria=0.7), cadastro=K)
    assert linhas[0]['indexador'] == 'DI+' and np.isnan(linhas[0]['taxa_indicativa']) and linhas[0]['sem_indicativa'] and 'CRA1' in fluxos
    assert 'cadastro manual' in linhas[0]['flags'][0]

def test_leitura_da_base_isin():
    l = '"20261214","A","BRAPCSCRIIS5","APCS","DGFUFR","CRI","2023","20230715","2027","20270715","11.75","BRL","1000","","PRE","",""\n'
    x = cad.le_isin([l, l.replace('BRAPCSCRIIS5', 'BRXXXXXXXXX0')], ['BRAPCSCRIIS5'])
    assert x.to_dict('records') == [dict(isin='BRAPCSCRIIS5', isin_indexador='PRE', isin_taxa=11.75, isin_pct=pytest.approx(np.nan, nan_ok=True), isin_data='2026-12-14')]

# ------------------------------------------------------------------ CRI/CRA sem indexador
def test_cri_sem_indice_nao_vira_prefixado():
    t = pd.DataFrame([dict(papel='CRA1', indexador='outro', indice='', taxa_indicativa=15.0, pu=990.0, pct_par=99.0, devedor='X', cnpj_emissor='', duration_anos=2.0,
                           vencimento=pd.Timestamp('2029-01-15'))])
    linhas, fluxos = mr.papeis_cri_cra(t, '2026-12-11', curva(), dict(quirografaria=0.7))
    x = linhas[0]
    assert x['indexador'] == 'outro' and not fluxos and 'indexador não cadastrado' in x['flags']
    r = mc.marca(dict(_alvo(), **x), None, curva(), _neg_pu(['2026-12-09', '2026-12-10', '2026-12-11']), _tabela(), REF)
    assert r['degrau'] == '' and r['nivel_cpc46'] is None and r['metodo'] == 'sem marcação: falta cadastro' and np.isnan(r['pu'])

# ------------------------------------------------------------------ degrau 6: curva de spread
def _base(linhas):
    return pd.DataFrame([dict(papel=f'B{i}', raiz=f'{i:08d}', grupo='DI', classe='tributado', grau=g, setor=s, duration=d, faixa_duration=mc.faixa_duration(d), spread_bps=v)
                         for i, (g, s, d, v) in enumerate(linhas)], columns=mc.COLUNAS_CURVA)

def test_curva_de_spread_agrega_celulas_pequenas():
    B = _base([('G3', 'x', 3.0, 100.0)] * 5 + [('G5', 'x', 3.0, 400.0)] * 3 + [('G5', 'y', 3.0, 900.0)] * 6)
    assert mc.spread_curva(B, _alvo())[::3] == (100.0, 'rating, setor e duration')
    assert mc.spread_curva(B, _alvo(grau='G5'))[::3] == (100.0, 'setor e duration')            # 3 papéis na célula: vale o setor (8)
    assert mc.spread_curva(B, _alvo(setor='z'))[::3] == (400.0, 'duration')                    # setor sem papéis: geral na faixa de duration
    assert mc.spread_curva(B, _alvo(duration=10.0))[1::2] == (14, 'todos')
    assert np.isnan(mc.spread_curva(B, _alvo(grupo='PRE'))[0])
    so = _base([('G3', 'x', 3.0, v) for v in (1.0, 2.0, 3.0, 4.0, 5.0, 600.0)])
    assert mc.spread_curva(so, _alvo(papel='B5'))[:2] == (3.0, 5)                              # o próprio papel fica fora

def test_degrau_6_so_quando_nada_mais_serve():
    B = _base([('G3', 'x', 3.0, 150.0)] * 6); sem = _alvo(spread_ind=np.nan, grau=None, setor=None)
    r = mc.marca(sem, fluxo('DI+'), curva(), None, _tabela(), REF, curva_spread=B)
    assert (r['degrau'], r['nivel_cpc46'], r['spread_bps'], r['celula_curva'], r['n_celula']) == ('6g', 3, 150.0, 'duration', 6) and r['pu'] > 0 and r['aviso_6g']      # sem rating nem setor: curva genérica
    assert mc.hierarquia(_alvo(spread_ind=np.nan, s_modelo=100.0), None, _tabela(), REF, curva_spread=B)['degrau'] == '5'
    assert mc.hierarquia(sem, None, _tabela(), REF)['degrau'] == ''

def test_backtest_resumo_inclui_a_curva():
    B = pd.DataFrame(dict(classe='tributado', degrau=['3', '6'], faixa_papeis='1', faixa_valor='sem ações', **{f'erro_{m}': [10.0, 20.0] for m in mr.BT_METODOS}))
    R = mr.backtest_resumo(B)
    assert {'(6) curva de spread', '(6) curva, sem o próprio emissor'} <= set(R.metodo) and set(R[R.corte == 'degrau'].faixa) == {'3', '6'}

def test_distribuicao_por_degrau_e_nivel():
    M = pd.DataFrame(dict(metodo=['a', 'a', 'b'], nivel_cpc46=pd.array([1, 2, None], dtype='Int64')))
    t = mr.distribuicao(M).set_index('degrau')
    assert t.loc['a', 'nível 1'] == 1 and t.loc['b', 'sem nível'] == 1 and t.loc['total', 'total'] == 3

# ------------------------------------------------------------------ laudo
def test_laudo_tem_limitacoes():
    base = dict(papel='X', tipo='CRI/CRA', data='2026-12-11', classe='isento', flags='', degrau='1', pct_intragrupo=40.0, sem_vna=True, nivel_cpc46=pd.NA)
    t = mc.laudo(base)
    assert 'Limitações:' in t and 'INTRAGRUPO: 40.0% do volume' in t and 'PU é indicativo' in t and 'nível CPC 46: -' in t
    assert 'PU é indicativo' not in mc.laudo(dict(base, sem_vna=False, pct_intragrupo=np.nan))

# ------------------------------------------------------------------ completude da coleta B3
COLS = ['TradeDate', 'TckrSymb', 'InstrumentCode', 'SettlementDt', 'Quantity', 'Minimum', 'Average', 'Maximum', 'NumberOfTrades', 'Volume', 'BusinessClass']

def _servidor(paginas, total=None, lidas=None):
    def linha(tipo, papel): return ['2026-12-11', papel, tipo, '2026-12-14', 1, 1.0, 1.0, 1.0, 1, 1.0, 'EXTRAGRUPO']
    def pagina(data, p):
        if lidas is not None: lidas.append(p)
        return dict(columns=[dict(name=c) for c in COLS], values=[linha(*x) for x in paginas.get(p, [])], pageCount=total or len(paginas))
    return pagina

def test_paginacao_nao_para_com_papeis_restantes():
    """A página 1 parece encerrar a coleta (ordenada e já abaixo de CRA), mas há DEB e CRI adiante: tudo tem de ser lido."""
    paginas = {1: [('DEB', 'D1'), ('CCB', 'Z')], 2: [('DEB', 'D2')], 3: [('CCB', 'Z1')], 4: [('CRI', 'R1')]}
    t = negocios.baixa_dia('2026-12-11', _servidor(paginas))
    assert set(t.papel) == {'D1', 'D2', 'R1'}
    c = t.attrs['coleta']
    assert c['status'].startswith('parada reprovada') and c['paginas_lidas'] == 4 and c['papeis_apos_parada'] == 2 and (c['papeis_deb'], c['papeis_cri']) == (2, 1)

def test_pagina_vazia_antes_do_fim_e_coleta_incompleta():
    with pytest.raises(fontes.SemDado, match='incompleta'):
        negocios.baixa_dia('2026-12-11', _servidor({1: [('DEB', 'D1')]}, total=5))

def test_atualiza_grava_log_e_completa_dia_truncado(tmp_path):
    base = str(tmp_path); hist = tmp_path / 'saida' / 'historico'
    completo = negocios.baixa_dia('2026-12-11', _servidor({1: [('DEB', 'D1'), ('DEB', 'D2')], 2: [('CCB', 'Z')]}))
    def baixa(d):
        if d != REF: raise fontes.SemDado('sem')
        return completo.copy()
    hist.mkdir(parents=True); completo.iloc[:1].to_parquet(hist / negocios.ARQUIVO, index=False)      # gravado truncado
    negocios.atualiza(base, '2026-12-12', janela=1, log=lambda *a: None, baixa=baixa)
    assert set(pd.read_parquet(hist / negocios.ARQUIVO).papel) == {'D1', 'D2'}
    L = pd.read_csv(hist / negocios.LOG_COLETA).set_index('data').loc['2026-12-11']
    assert L.status == 'dia completado' and (L.papeis_gravados_antes, L.papeis_coletados) == (1, 2)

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


# ================================================================== lote: default formal, 2b, universo B3, prêmio de isenção, controles, calculadora
def _ev(linhas):
    return pd.DataFrame([dict(cnpj=c, data_entrega=d, categorias=k, assunto=a, situacao=sit, terceiro='False', revisao='') for c, d, k, a, sit in linhas])

# ------------------------------------------------------------------ 1) default formal
def test_evento_formal_so_com_ajuizamento_ou_declaracao():
    assert mc.evento_formal('pedido_rj', 'Pedido de Recuperação Judicial') == 'pedido_rj'
    assert mc.evento_formal('rec_extrajudicial', 'Pedido de recuperação extrajudicial') == 'rec_extrajudicial'
    assert mc.evento_formal('rec_extrajudicial', 'Estudos sobre eventual recuperação extrajudicial') == ''          # só estudada
    assert mc.evento_formal('vencimento_antecipado', 'Declaração de vencimento antecipado das debêntures') == 'vencimento_antecipado'
    assert mc.evento_formal('vencimento_antecipado', 'Assembleia delibera sobre vencimento antecipado') == ''      # só em discussão
    for c in ('inadimplemento', 'waiver_covenant', 'reestruturacao_divida', 'pedido_falencia_credor', 'pre_rj'): assert mc.evento_formal(c, 'qualquer') == ''

def test_default_ipe_episodio_atual_e_encerramento():
    EV = _ev([('11.111.111/0001-11', '2026-08-16', 'pedido_rj', 'Pedido de Recuperação Judicial', 'default'), ('11.111.111/0001-11', '2026-10-19', 'pedido_rj', 'Ratificação', 'continuacao'),
              ('22.222.222/0001-22', '2026-09-01', 'reestruturacao_divida', 'Reestruturação de dívida', 'default'),                 # episódio sem evento formal
              ('33.333.333/0001-33', '2026-03-01', 'pedido_rj', 'Pedido de Recuperação Judicial', 'default'), ('33.333.333/0001-33', '2026-06-01', 'encerramento_rj', 'Encerramento da RJ', 'continuacao'),
              ('44.444.444/0001-44', '2025-01-10', 'pedido_rj', 'Pedido de Recuperação Judicial', 'default')])                      # episódio de mais de 365 dias sem atividade
    m = mc.default_ipe(EV, '2026-12-11')
    assert m == {'11111111': ('2026-08-16', 'pedido_rj')}
    assert mc.episodio_sem_formal(EV, '2026-12-11', m) == {'22222222', '33333333'}

def test_default_snd_em_aberto_e_vencido_ha_5_dias_uteis():
    t = lambda *d: pd.to_datetime(list(d))
    P = pd.DataFrame(dict(papel=['A', 'A', 'B', 'B', 'C', 'D', 'E', 'F', 'F', 'G'], data=t('2026-06-15', '2026-12-10', '2026-05-15', '2026-11-16', '2026-12-11', '2026-10-01', '2025-11-01', '2026-10-01', '2026-11-01', '2026-12-04'),
                          evento=['Juros', 'Juros', 'Juros', 'Juros', 'Juros', 'Prêmio', 'Juros', 'Amortização', 'Juros', 'Juros'], liquidado=[False, False, False, True, False, False, False, False, True, False]))
    D, A = mc.default_snd(P, '2026-12-11')
    assert D == {'A': ('2026-06-15', 'Juros'), 'F': ('2026-10-01', 'Amortização'), 'G': ('2026-12-04', 'Juros')}      # B pagou o mesmo evento depois; F pagou Juros, não a Amortização; G venceu há 5 dias úteis
    assert A == {}      # C vence na própria data-base: ainda pode liquidar
    D, A = mc.default_snd(P, '2026-12-11', du_min=6); assert 'G' in A and 'G' not in D and 'A' in D       # o mesmo evento, sob prazo maior, é só alerta
    D, A = mc.default_snd(P.iloc[[4]], '2026-12-14'); assert D == {} and set(A) == {'C'}       # vencido há 1 dia útil: alerta_snd, não D
    assert set(mc.default_snd(P, '2026-06-20')[0]) == {'A', 'B', 'E'}      # em junho o pagamento de B ainda não tinha ocorrido

def test_origem_do_default_no_laudo_e_preco_sozinho_nao_classifica():
    ipe = {'11111111': ('2026-08-16', 'pedido_rj')}; snd = {'X1': ('2026-11-09', 'Juros'), 'X2': ('2026-11-10', 'Juros')}
    assert mc.descricao_default('X1', '11111111', ipe, snd) == ('IPE+SND', 'IPE: pedido_rj em 2026-08-16; SND: Juros não liquidado(a) desde 2026-11-09')
    assert mc.descricao_default('X3', '11111111', ipe, snd)[0] == 'IPE' and mc.descricao_default('X2', '', ipe, snd)[0] == 'SND' and mc.descricao_default('X4', '9', ipe, snd) == ('', '')
    T = _tabela(); caro = _alvo(spread_ind=5000.0, pu_par=1000.0)      # 50% a.a. de spread e nenhum evento: continua no degrau 2
    assert mc.hierarquia(caro, _neg_pu(['2026-12-11'], pu=100.0), T, REF)['degrau'] in ('1', '2') and mc.hierarquia(caro, None, T, REF)['degrau'] == '2'
    lau = mc.laudo(dict(papel='X', tipo='debênture', data='2026-12-11', classe='tributado', flags='', degrau='D', default_evento='IPE: pedido_rj em 2026-08-16', nivel_cpc46=3))
    assert 'default (D) por: IPE: pedido_rj em 2026-08-16' in lau

# ------------------------------------------------------------------ 2) filtro do 2b
def test_2b_descarta_negocio_intragrupo_fora_da_curva_do_emissor():
    F = fluxo('DI+'); dur = mc.duration(F, curva(), 'DI+'); pu_med = mc.pu_de_spread(F, curva(), 'DI+', 210.0, dur)
    spread_pu = lambda pu: mc.spread_de_pu(F, curva(), 'DI+', pu, dur)
    dias = ['2026-12-08', '2026-12-09', '2026-12-10', '2026-12-11']
    N = pd.DataFrame([dict(data=d, spread_bps=spread_pu(pu), volume=v, n_negocios=2, pu_medio=pu, quantidade=10.0, classe='INTRAGRUPO')
                      for d, pu, v in zip(dias, [pu_med] * 3 + [0.5 * pu_med], [1e6, 1e6, 1e6, 6e6])])      # o outlier (PU pela metade) pesa mais que os outros juntos
    assert N.spread_bps.iloc[3] > 1000
    T = _tabela(); sem = dict(spread_ind=np.nan)
    r = mc.hierarquia(_alvo(**sem, s_emissor=200.0), N, T, REF)
    assert r['degrau'] == '2b' and r['spread_bps'] == pytest.approx(210.0, abs=1e-6) and r['n_negocios'] == 6 and r['filtro_2b'].startswith('curva do emissor')
    B = _base([('G3', 'x', 3.0, 190.0)] * 6)
    r = mc.hierarquia(_alvo(**sem), N, T, REF, curva_spread=B)      # sem curva do emissor: a do degrau 6
    assert r['degrau'] == '2b' and r['spread_bps'] == pytest.approx(210.0, abs=1e-6) and r['filtro_2b'] == 'curva do degrau 6'
    r = mc.hierarquia(_alvo(**sem), N, T, REF)                      # sem nenhuma curva: o que sobra é a mediana ponderada dos próprios negócios
    assert r['filtro_2b'] == 'mediana dos próprios negócios'
    r = mc.hierarquia(_alvo(**sem, s_emissor=1100.0), N, T, REF)      # nenhum negócio a até 100 bps da curva do emissor: o 2b não marca e o papel desce ao degrau 3
    assert r['degrau'] == '3' and r['spread_bps'] == 1100.0

# ------------------------------------------------------------------ 3) universo B3 e cadastro manual com PU par
def test_universo_b3_so_o_que_a_anbima_nao_tem():
    N = pd.DataFrame(dict(data=['2026-12-11'] * 5 + ['2026-10-01'], papel=['D1', 'D2', 'R1', 'C1', 'R2', 'D3'], tipo=['DEB', 'DEB', 'CRI', 'CRA', 'CRI', 'DEB'], volume=[1.0] * 6))
    assert mr.universo_b3(N, '2026-12-11', {'D1'}, {'R2'}) == (['D2'], ['C1', 'R1'])      # D3 está fora da janela de 20 dias úteis
    assert mr.universo_b3(None, '2026-12-11', set(), set()) == ([], [])

def test_indexador_do_snd():
    s = lambda i, p, c: pd.Series(dict(indice_snd=i, percentual_indice=p, juros_taxa=c))
    assert mr.indexador_snd(s('DI', 100.0, 1.5)) == 'DI+' and mr.indexador_snd(s('DI', 112.0, 0.0)) == '%DI' and mr.indexador_snd(s('DI', 112.0, 1.0)) == 'outro'
    assert mr.indexador_snd(s('IPCA', np.nan, 7.0)) == 'IPCA+' and mr.indexador_snd(s('PRÉ', np.nan, 14.0)) == 'PRE' and mr.indexador_snd(s('IGP-M', np.nan, 7.0)) == 'outro'

def test_cri_so_da_b3_com_cadastro_manual_pu_par_ou_vna(tmp_path):
    f = tmp_path / 'm.csv'
    f.write_text('codigo,indexador,taxa_emissao,vencimento,pu_par,vna\nR1,IPCA+,7.5,2029-01-15,1234.5,\nR2,DI+,2.0,2029-01-15,,980\nR3,PRE,13,2029-01-15,,\n', encoding='utf-8')
    K = cad.junta(pd.DataFrame(columns=cad.COLUNAS), cad.manual(str(f)))
    assert K.pu_par['R1'] == 1234.5 and K.vna['R2'] == 980.0
    linhas, fluxos = mr.papeis_cri_cra(mr.cri_b3(['R1', 'R2', 'R3', 'R4']), '2026-12-11', curva(), dict(quirografaria=0.7), cadastro=K)
    L = {x['papel']: x for x in linhas}
    assert L['R1']['pu_par'] == 1234.5 and not L['R1']['sem_vna'] and L['R2']['pu_par'] == 980.0
    assert L['R3']['falta_cadastro'] and 'R3' not in fluxos      # só da B3 e sem PU par/VNA: falta cadastro, nunca pela curva
    assert L['R1']['taxa_emissao'] == 7.5 and fluxos['R1'].saldo_antes.iloc[0] == pytest.approx(1234.5) and 'fora da ANBIMA' in ' '.join(L['R1']['flags'])
    assert L['R4']['falta_cadastro'] and 'R4' not in fluxos and not L['R1']['falta_cadastro']
    assert mc.marca(dict(_alvo(), **L['R3']), None, curva(), _neg_pu(['2026-12-09', '2026-12-10', '2026-12-11']), _tabela(), REF, curva_spread=_base([('G3', 'x', 3.0, 150.0)] * 6))['metodo'] == 'sem marcação: falta cadastro'
    r = mc.marca(dict(_alvo(), **L['R4']), None, curva(), _neg_pu(['2026-12-09', '2026-12-10', '2026-12-11']), _tabela(), REF)
    assert r['metodo'] == 'sem marcação: falta cadastro' and r['degrau'] == ''

# ------------------------------------------------------------------ 4) prêmio de isenção
def _base2(linhas):
    return pd.DataFrame([dict(papel=f'B{i}', raiz=f'{i:08d}', grupo='DI', classe=c, grau='G3', setor=s, duration=d, faixa_duration=mc.faixa_duration(d), spread_bps=v) for i, (c, s, d, v) in enumerate(linhas)],
                        columns=mc.COLUNAS_CURVA)

def _par30(iso=120.0, trib=170.0, n=30, grupo='DI', duration=3.0):
    B = _base2([('isento', 'x', duration, iso)] * n + [('tributado', 'x', duration, trib)] * n)
    return B.assign(grupo=grupo, papel=lambda t: grupo + t.papel)

def test_premio_de_isencao_so_com_30_isentos_e_30_tributados_por_grupo_e_faixa():
    P = mc.premios_isencao(_par30())
    assert len(P) == 1 and P.valido.all() and P.premio_bps.iloc[0] == pytest.approx(-50.0) and P.n_isento.iloc[0] == 30
    assert mc.premio_de(P, dict(setor='z', duration=3.0, grupo='DI')) == (pytest.approx(-50.0), 'grupo e faixa de duration')
    assert mc.premio_de(P, dict(duration=9.0, grupo='DI')) is None and mc.premio_de(P, dict(duration=3.0, grupo='IPCA')) is None      # outra faixa ou outro grupo: sem prêmio
    P = mc.premios_isencao(_par30(n=29))      # 29 de cada lado: a célula não vale, prêmio 0 e sem ajuste
    assert not P.valido.any() and (P.premio_bps == 0).all() and mc.premio_de(P, dict(duration=3.0, grupo='DI')) is None
    B = pd.concat([_par30(grupo='DI'), _par30(grupo='IPCA', iso=500.0, trib=800.0), _par30(duration=5.0)])
    P = mc.premios_isencao(B).set_index(['grupo', 'faixa_duration'])
    assert P.premio_bps['IPCA', '2 a 4'] == pytest.approx(-300.0) and P.premio_bps['DI', '2 a 4'] == pytest.approx(-50.0) and ('DI', '4 a 7') in P.index
    assert mc.premio_de(None, dict(duration=3.0, grupo='DI')) is None
    B = _base2([('isento', 'x', 3.0, v) for v in range(100, 130)] + [('tributado', 'x', 3.0, 150.0)] * 3)      # tributados insuficientes
    assert mc.premios_isencao(B).valido.tolist() == [False]

def test_degraus_5_e_6_do_isento_partem_da_base_tributada_mais_o_premio():
    B = _par30(); PR = mc.premios_isencao(B); T = _tabela(); sem = dict(spread_ind=np.nan)
    iso = _alvo(**sem, classe='isento', grau=None, setor=None)
    r = mc.hierarquia(iso, None, T, REF, curva_spread=B, premios=PR)
    assert r['degrau'] == '6g' and r['spread_bps'] == pytest.approx(170.0 - 50.0) and r['premio_isencao_bps'] == pytest.approx(-50.0) and 'tributados' in r['celula_curva']
    assert mc.hierarquia(iso, None, T, REF, curva_spread=B)['spread_bps'] == pytest.approx(120.0)      # sem a tabela: a curva dos isentos, como antes
    r = mc.hierarquia(dict(iso, s_modelo=100.0, s_modelo_trib=180.0), None, T, REF, curva_spread=B, premios=PR)
    assert r['degrau'] == '5' and r['spread_bps'] == pytest.approx(130.0)
    assert mc.hierarquia(dict(_alvo(**sem, s_modelo=100.0, s_modelo_trib=180.0)), None, T, REF, premios=PR)['spread_bps'] == pytest.approx(100.0)      # tributado: sem ajuste
    PR0 = mc.premios_isencao(_par30(n=29)); r = mc.hierarquia(iso, None, T, REF, curva_spread=B, premios=PR0)      # célula inválida: prêmio 0, a curva dos isentos vale
    assert r['spread_bps'] == pytest.approx(120.0) and np.isnan(r['premio_isencao_bps'])
    d = mr.mudancas_premio(pd.DataFrame(dict(papel=['A'], degrau=['6'], pct_par=[95.0], spread_bps=[170.0])), pd.DataFrame(dict(papel=['A'], pct_par=[96.0], spread_bps=[120.0], premio_isencao_bps=[-50.0])))
    assert d.dif_pct_par.iloc[0] == pytest.approx(1.0)

def test_premio_positivo_vira_zero_e_e_sinalizado():
    P = mc.premios_isencao(_par30(iso=200.0, trib=150.0))
    assert P.premio_bruto_bps.iloc[0] == 50.0 and P.premio_bps.iloc[0] == 0.0 and P.bruto_positivo.iloc[0] and P.valido.iloc[0]
    assert mc.premio_de(P, dict(duration=3.0, grupo='DI'))[0] == 0.0

def test_degrau_6g_curva_generica_nivel_3_com_aviso():
    B = _base([('G3', 'x', 3.0, 150.0)] * 6); sem = _alvo(spread_ind=np.nan, grau=None, setor=None)
    r = mc.hierarquia(sem, None, _tabela(), REF, curva_spread=B)
    assert r['degrau'] == '6g' and r['aviso_6g'] == mc.AVISO_6G and 'subestimação' in r['aviso_6g'] and mc.nivel_cpc46('6g', False, 0) == 3
    r = mc.hierarquia(_alvo(spread_ind=np.nan, grau='G3', setor='x'), None, _tabela(), REF, curva_spread=B)      # com rating e setor: degrau 6 normal
    assert r['degrau'] == '6' and 'aviso_6g' not in r or not r.get('aviso_6g')
    assert 'AVISO 6g' in mc.laudo(dict(papel='X', tipo='debênture', data='2026-12-11', classe='tributado', **mc.marca(sem, fluxo('DI+'), curva(), None, _tabela(), REF, curva_spread=B)))

def test_snd_sem_ipe_so_vira_d_com_preco_abaixo_de_80_pct_do_par():
    P = pd.DataFrame(dict(papel=['A', 'B', 'C', 'D', 'E'], raiz=['1', '2', '3', '4', '5'], pu_par=[1000.0] * 5))
    n = lambda p, pu: dict(papel=p, data=pd.Timestamp('2026-12-10'), pu_medio=pu, quantidade=10.0, volume=10 * pu)
    N = pd.DataFrame([n('A', 700.0), n('B', 800.0), n('C', 950.0), n('E', 500.0)])      # D sem negócios
    snd = {p: ('2026-10-01', 'Juros') for p in 'ABCDE'}; ipe = {'5': ('2026-05-01', 'pedido_rj')}
    firme, alerta, motivo = mr.confirma_snd(P, ipe, snd, {}, N, '2026-12-11')
    assert set(firme) == {'A', 'E'} and set(alerta) == {'B', 'C', 'D'}      # A: 70%; B: 80% não é < 80%; E tem IPE (não precisa de preço)
    assert 'sem negócios' in motivo['D'] and '95.0%' in motivo['C']

# ------------------------------------------------------------------ 5) desvio do emissor
def test_desvio_do_emissor_e_flag_pelo_p90_do_degrau_3():
    T = _tabela()      # p90 do degrau 3 (emissor) = 30 bps
    r = mc.marca(_alvo(s_emissor=220.0), fluxo('DI+'), curva(), None, T, REF)
    assert r['desvio_emissor_bps'] == pytest.approx(-20.0) and r['p90_emissor_bps'] == 30 and not r['flag_desvio_emissor']
    r = mc.marca(_alvo(s_emissor=260.0), fluxo('DI+'), curva(), None, T, REF)
    assert r['desvio_emissor_bps'] == pytest.approx(-60.0) and r['flag_desvio_emissor']
    assert np.isnan(mc.marca(_alvo(), fluxo('DI+'), curva(), None, T, REF)['desvio_emissor_bps'])      # sem curva do emissor não há desvio

# ------------------------------------------------------------------ 6) emissão implícita
@pytest.mark.parametrize('idx, taxa', [('DI+', 3.0), ('IPCA+', 7.0), ('PRE', 14.0), ('%DI', 108.0)])
def test_emissao_implicita_no_par_e_a_propria_taxa_e_abaixo_do_par_e_maior(idx, taxa):
    assert mc.emissao_implicita(idx, taxa, 100.0, 3.0, curva()) == pytest.approx(taxa, abs=1e-9)
    assert mc.emissao_implicita(idx, taxa, 90.0, 3.0, curva()) < taxa      # PU abaixo do par: emitido a taxa menor que a de mercado
    assert mc.emissao_implicita(idx, taxa, 110.0, 3.0, curva()) > taxa
    assert np.isnan(mc.emissao_implicita(idx, taxa, 100.0, 0.1, curva())) and np.isnan(mc.emissao_implicita(idx, np.nan, 100.0, 3.0, curva()))

def test_emissao_implicita_formula_e_flag():
    assert mc.emissao_implicita('DI+', 3.0, 100 * (1.02 / 1.03) ** 3, 3.0, curva()) == pytest.approx(2.0, abs=1e-9)
    assert mc.diverge_emissao('DI+', 2.30, 2.0)[1] and not mc.diverge_emissao('DI+', 2.20, 2.0)[1]      # 25 bps
    assert mc.diverge_emissao('%DI', 108.4, 108.0)[1] is False and mc.diverge_emissao('%DI', 108.6, 108.0)[1]      # 0,5 p.p. do DI
    r = mc.marca(_alvo(taxa_emissao=2.0, taxa_indicativa=3.0, pu_anbima=np.nan), fluxo('DI+', c=0.03), curva(), None, _tabela(), REF)
    assert np.isfinite(r['emissao_implicita']) and r['flag_emissao'] == (abs(r['emissao_implicita'] - 2.0) > 0.25)

# ------------------------------------------------------------------ 7) calculadora
@pytest.mark.parametrize('idx', ['DI+', '%DI', 'IPCA+', 'PRE'])
def test_calculadora_taxa_ou_pu_devolve_o_outro_valor(idx):
    F = fluxo(idx, cv=INCLINADA); dur = mc.duration(F, INCLINADA, idx); T = _tabela()
    alvo = _alvo(indexador=idx, duration=dur, spread_ind=200.0, s_emissor=210.0, taxa_emissao=2.0)
    a = mc.calcula_informado(alvo, F, INCLINADA, None, T, REF, 2.5 if idx != '%DI' else 105.0, 'taxa')
    b = mc.calcula_informado(alvo, F, INCLINADA, None, T, REF, a['pu'], 'pu')
    assert b['taxa_pct'] == pytest.approx(a['taxa_pct'], abs=1e-7) and b['spread_bps'] == pytest.approx(a['spread_bps'], abs=1e-5)
    assert a['pct_par'] == pytest.approx(100 * a['pu'] / 1000.0) and a['curva_emissor_bps'] == 210.0 and a['desvio_emissor_bps'] == pytest.approx(a['spread_bps'] - 210.0)
    assert (a['degrau'], a['nivel_cpc46']) == ('2', 2) and np.isfinite(a['emissao_implicita']) and a['curva_emissor_taxa_pct'] > 0


# ------------------------------------------------------------------ 8) coleta diária do SND
def test_historico_do_snd_o_status_novo_substitui_o_antigo(tmp_path, monkeypatch):
    from aplicacoes import snd_historico as sh
    snd = pd.DataFrame(dict(papel=['A', 'B'], emissor=['x', 'y']))
    ev = lambda liq: pd.DataFrame(dict(data=pd.to_datetime(['2026-12-01', '2026-12-02']), papel=['A', 'B'], evento='Juros', valor=1.0, liquidado=liq))
    monkeypatch.setattr(sh.db, '_snd', lambda *a, **k: snd)
    monkeypatch.setattr(sh.db, 'baixa_pagos', lambda *a, **k: ev([False, True]))
    sh.atualiza(str(tmp_path), '2026-12-03', log=lambda *a: None)
    monkeypatch.setattr(sh.db, 'baixa_pagos', lambda *a, **k: ev([True, True]).iloc[:1])      # A liquidou; B saiu da janela de revisão e fica como estava
    sh.atualiza(str(tmp_path), '2026-12-04', log=lambda *a: None)
    H = pd.read_parquet(tmp_path / 'saida' / 'historico' / sh.ARQ_EVENTOS).set_index('papel')
    assert len(H) == 2 and bool(H.liquidado['A']) and bool(H.liquidado['B']) and H.data_coleta['A'] == '2026-12-04' and H.data_coleta['B'] == '2026-12-03'
    assert len(pd.read_parquet(tmp_path / 'saida' / 'historico' / sh.ARQ_CADASTRO)) == 2

def test_distribuicao_separa_o_universo_b3_sem_cadastro():
    M = pd.DataFrame(dict(papel=list('ABC'), tipo=['debênture', 'CRI/CRA', 'CRI/CRA'], metodo=[mc.DEGRAUS['2'], mc.FALTA_CADASTRO, mc.FALTA_CADASTRO], nivel_cpc46=[2, np.nan, np.nan]))
    t = mr.distribuicao(M).set_index('degrau')
    assert mc.FALTA_CADASTRO not in t.index and t.loc['total', 'total'] == 1      # fora do quadro principal e das coberturas
    assert mr.distribuicao_b3_sem_cadastro(M).set_index('tipo').papéis.to_dict() == {'CRI/CRA': 2}
    L = mc.resumo_laudos(M.assign(degrau=['2', '', ''], dias_extra=0, volume_extra=0.0, nivel_cpc46_com_intragrupo=[2, np.nan, np.nan], default_origem=''), pd.DataFrame(columns=['tipo', 'volume', 'pct_intragrupo']))
    assert 'Universo B3 sem cadastro completo (informativo, fora destas contagens): 2' in str(L)

# ------------------------------------------------------------------ teto de resgate (callable)
def _alvo_marca(**kw):
    return dict(dict(papel='X', indexador='PRE', duration=3.0, pu_par=1000.0, pu_anbima=1050.0, taxa_indicativa=10.0, spread_ind=-150.0, classe='tributado', grupo='PRE', faixa_papeis='1',
                     faixa_valor='sem ações'), **kw)

def test_callable_limita_o_pu_ao_par_mais_premio():
    F = fluxo('PRE', c=0.13); T = _tabela()
    livre = mc.marca(_alvo_marca(), F, curva(), None, T, REF)
    assert livre['pu'] == 1050 and not livre['teto_resgate']
    r = mc.marca(_alvo_marca(resgate_antecipado=True), F, curva(), None, T, REF)
    assert not r['teto_resgate'] and r['callable_sem_preco'] and r['pu'] == 1050      # sem preço de recompra conhecido: só sinaliza
    r = mc.marca(_alvo_marca(resgate_antecipado=True, pu_resgate_manual=1000.0), F, curva(), None, T, REF)
    assert r['teto_resgate'] and r['pu'] == 1000 and r['pu_sem_teto'] == 1050 and r['pct_par'] == pytest.approx(100) and r['pu_max'] <= 1000
    assert mc.pu_de_taxa(F, curva(), 'PRE', r['taxa_pct']) == pytest.approx(1000.0, abs=1e-6)      # taxa e spread são os do PU limitado
    r = mc.marca(_alvo_marca(resgate_antecipado=True, premio_resgate=2.0), F, curva(), None, T, REF)
    assert r['teto_resgate'] and r['pu'] == pytest.approx(1020.0)
    r = mc.marca(_alvo_marca(resgate_antecipado=True, premio_resgate=10.0), F, curva(), None, T, REF)
    assert not r['teto_resgate'] and r['pu'] == 1050      # abaixo do PU de resgate: nada muda
    assert not mc.marca(_alvo_marca(resgate_antecipado=np.nan), F, curva(), None, T, REF)['teto_resgate']

def test_premio_de_resgate_do_snd():
    cols = ['Codigo do Ativo', 'Empresa', 'CNPJ', 'Situacao', 'Garantia/Especie', 'Deb. Incent. (Lei 12.431)', 'Juros Criterio Novo - Taxa', 'Resgate Antecipado', 'Premio Criterio Novo - Taxa']
    txt = '\t'.join(cols) + '\n' + '\t'.join(['AAAA11', 'x', '1', 'Registrado', 'Real', 'N', '2', 'S', '1,5'])
    s = db.le_snd(txt).iloc[0]
    assert s.premio_resgate == 1.5 and s.resgate_antecipado

# ------------------------------------------------------------------ tratamento do default e iminência
def test_manual_mvj_zera_o_pu_ate_a_recuperacao_efetiva(tmp_path):
    neg = pd.DataFrame([('2026-12-11', np.nan, 1000.0, 2, 400.0, 5)], columns=['data', 'spread_bps', 'volume', 'n_negocios', 'pu_medio', 'quantidade'])
    alvo = _alvo_marca(em_default=True, pu_anbima=np.nan)
    vj = mc.marca(alvo, None, curva(), neg, _tabela(), REF)
    assert vj['degrau'] == 'D' and vj['pu'] == 400                        # padrão: valor justo, o que o mercado pagou
    r = mc.marca(alvo, None, curva(), neg, _tabela(), REF, tratamento_default='manual_mvj')
    assert r['degrau'] == 'D' and r['pu'] == 0 and r['pct_par'] == 0 and r['nivel_cpc46'] == 3 and '100%' in r['aviso']
    r = mc.marca(dict(alvo, pu_recuperado=120.0), None, curva(), neg, _tabela(), REF, tratamento_default='manual_mvj')
    assert r['pu'] == 120 and 'recuperação efetiva' in r['aviso']
    with pytest.raises(ValueError): mc.hierarquia(alvo, neg, _tabela(), REF, tratamento_default='outro')
    f = tmp_path / 'rec.csv'; f.write_text('papel,data,pu_recuperado,responsavel,justificativa\nA,2026-12-01,10,w,x\nA,2026-12-20,99,w,x\n', encoding='utf-8')
    assert mc.le_recuperacoes('2026-12-11', str(f)) == {'A': 10.0}
    f.write_text('papel,data,pu_recuperado,responsavel,justificativa\nA,2026-12-01,10,,x\n', encoding='utf-8')
    with pytest.raises(ValueError): mc.le_recuperacoes('2026-12-11', str(f))

def test_iminencia_de_default():
    assert mc.iminencia(dict(pd_grau=0.05))[0] is False and mc.iminencia(dict(pd_grau=0.05, pd_12m=0.9))[0] is False
    for kw in (dict(alerta_snd=True), dict(rj_estudo='2026-12-01: estuda'), dict(pd_grau=0.20)):
        flag, motivo, fator = mc.iminencia(dict(dict(pd_grau=0.05), **kw))
        assert flag and motivo and fator == kw.get('pd_grau', 0.05)
    assert mc.iminencia(dict(alerta_snd=True, em_default=True))[0] is False
    EV = pd.DataFrame(dict(cnpj=['11.111.111/0001-11', '22.222.222/0001-22', '33.333.333/0001-33', '44.444.444/0001-44'], data_entrega=['2026-12-01', '2026-12-01', '2026-12-01', '2024-01-01'],
                           assunto=['Companhia avalia pedido de recuperação judicial', 'Resultados do trimestre', 'Tutela cautelar antecedente', 'Estuda recuperação judicial'],
                           categorias=['', '', 'pre_rj', ''], terceiro=False))
    assert set(mc.rj_em_estudo(EV, REF)) == {'11111111', '33333333'}

# ------------------------------------------------------------------ ordem das fontes primárias
def test_ordem_das_fontes_primarias():
    alvo = dict(spread_ind=200.0, s_emissor=220.0, s_comp=300.0, s_modelo=100.0, n_comp=7, classe='tributado', faixa_papeis='1', faixa_valor='sem ações')
    neg = _neg([('2026-12-10', 210.0, 10.0, 2), ('2026-12-11', 230.0, 10.0, 1)]); T = _tabela()
    assert mc.hierarquia(alvo, neg, T, REF)['degrau'] == '1'      # padrão: negócios primeiro
    r = mc.hierarquia(alvo, neg, T, REF, ordem_fontes='indicativa_primeiro')
    assert r['degrau'] == '2' and r['spread_bps'] == 200 and r['n_negocios'] == 0 and r['volume_janela'] == 20
    r = mc.hierarquia(dict(alvo, spread_ind=np.nan), neg, T, REF, ordem_fontes='indicativa_primeiro')
    assert r['degrau'] == '1' and r['spread_bps'] == pytest.approx(220.0)      # sem indicativa, os negócios
    with pytest.raises(ValueError): mc.hierarquia(alvo, neg, T, REF, ordem_fontes='outra')
    assert 'indicativa_primeiro' in mc.laudo(dict(papel='X', tipo='debênture', data='2026-12-11', classe='tributado', ordem_fontes='indicativa_primeiro'))

# ------------------------------------------------------------------ overrides e laudo diário
def test_override_exige_trilha_e_o_laudo_diario_registra(tmp_path):
    from aplicacoes import laudo_diario as ld
    f = tmp_path / 'ov.csv'; f.write_text('papel,data,pu,responsavel,justificativa\nX,2026-12-11,990,walter,ajuste\nX,2026-12-10,980,walter,outro dia\n', encoding='utf-8')
    O = ld.le_overrides('2026-12-11', str(f)); assert O.pu.tolist() == [990.0]
    f.write_text('papel,data,pu,responsavel,justificativa\nX,2026-12-11,990,walter,\n', encoding='utf-8')
    with pytest.raises(ValueError): ld.le_overrides('2026-12-11', str(f))
    F = fluxo('PRE', c=0.13); alvo = _alvo_marca(raiz='1', setor='x', grau='G1', tipo='debênture', emissor='E', vencimento='11/12/2030', flags=[], evento='', em_default=False, s_emissor=np.nan, s_comp=np.nan,
                                                 s_modelo=np.nan, n_emissor=0, n_comp=0, resgate_antecipado=True, pu_resgate_manual=1000.0)
    P = pd.DataFrame([dict(alvo, flags='')])
    M = mr.marca_todos(P.assign(flags=[[]]), {'X': F}, _neg([]).assign(papel=[]), _tabela(), '2026-12-11', curva()).assign(ordem_fontes='negocios_primeiro')
    M = ld.aplica_overrides(M, O, {'X': F}, curva())
    r = M.iloc[0]
    assert r.pu == 990 and r.pu_sem_override == 1000 and r.nivel_cpc46 == 3 and r.pct_par == pytest.approx(99)
    destino = ld.grava(str(tmp_path), '2026-12-11', M, P, None, dict(ordem_fontes='negocios_primeiro'))
    X = pd.read_excel(destino, sheet_name=None)
    assert destino.endswith('laudo_2026-12-11.xlsx') and set(X) == {'Laudo', 'Comparaveis', 'Negocios', 'Overrides', 'Parametros'}
    assert X['Laudo'].override_justificativa[0] == 'ajuste' and 'teto_resgate' in X['Laudo'].alertas[0] and X['Overrides'].override_responsavel[0] == 'walter'
