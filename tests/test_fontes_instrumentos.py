"""Contingência de fontes, grupos por regra, precificação por fluxo, ECL, tranches e layout da carteira."""
import io, os, sys, urllib.error
import numpy as np, pandas as pd, pytest
from scipy.stats import norm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import fontes
from aplicacoes import calibra_spread as cal, cri_cra, curvas as cv, debentures as db, ecl, grupos, juros, preco

REF = '2026-12-11'
def _503(): raise urllib.error.HTTPError('u', 503, 'Service Unavailable', {}, None)

# ------------------------------------------------------------------ contingência
def test_503_dentro_da_tolerancia_segue_com_flag(tmp_path):
    base = str(tmp_path); esperas = []
    v, reg = fontes.busca('cdi_sgs', _503, lambda: (13.65, pd.Timestamp('2026-12-04')), data_ref=REF, dorme=esperas.append, log=lambda *a: None, base=base)
    assert v == 13.65 and reg['status'] == 'contingência' and reg['defasagem'] == 5 and esperas == [10, 30, 60, 120]
    T = fontes.tabela(base)
    assert fontes.flag(T) == 'cdi_sgs (contingência)' and '5 dias úteis' in fontes.avisos(T)[0]
    f = fontes.grava(str(tmp_path / 'hist'), REF, base)
    assert os.path.exists(tmp_path / 'hist' / f'fontes_{REF}.csv') and list(f.status) == ['contingência']

@pytest.mark.parametrize('fonte, critica', [('cdi_sgs', True), ('acoes_yahoo', True), ('anbima_ettj', False), ('snd', False)])
def test_503_fora_da_tolerancia(tmp_path, fonte, critica):
    with pytest.raises(fontes.FonteDegradada) as e:
        fontes.busca(fonte, _503, lambda: (1, pd.Timestamp('2026-11-02')), data_ref=REF, dorme=lambda s: None, log=lambda *a: None, base=str(tmp_path))
    assert e.value.critica is critica and fontes.tabela(str(tmp_path)).status.iloc[0] == 'falha'      # KMV aborta; aplicações pulam

def test_recupera_na_terceira_tentativa(tmp_path):
    n = []
    def chama():
        n.append(1)
        if len(n) < 3: _503()
        return 'x'
    v, reg = fontes.busca('snd', chama, data_ref=REF, dorme=lambda s: None, log=lambda *a: None, base=str(tmp_path))
    assert v == 'x' and len(n) == 3 and reg['status'] == 'ok' and fontes.flag(fontes.tabela(str(tmp_path))) == ''

def test_nao_repete_o_que_nao_existe():
    n = []
    def f(): n.append(1); raise urllib.error.HTTPError('u', 404, 'nf', {}, None)
    with pytest.raises(urllib.error.HTTPError): fontes.tenta(f, dorme=lambda s: None)
    assert len(n) == 1

# ------------------------------------------------------------------ fluxo, preço e risco
def _curva(pre=0.13, ipca=0.07): return juros.Curva(lambda t: pre + 0 * np.asarray(t, float), lambda t: ipca + 0 * np.asarray(t, float), 'teste')

def _inst(indexador='PRE', c=0.13, anos=3, **kw):
    datas = [pd.Timestamp(REF) + pd.DateOffset(months=6 * k) for k in range(1, 2 * anos + 1)]
    E = pd.DataFrame(dict(data=datas, juros=True, amort=0.0, base='VNA', vencimento=[False] * (len(datas) - 1) + [True]))
    return dict(dict(indexador=indexador, saldo=1000.0, acumulado=1.0, p=1.0, c=c, vne=1000.0, eventos=E), **kw)

SEM = lambda t: 0.0 * np.asarray(t, float)

@pytest.mark.parametrize('indexador, c', [('PRE', 0.13), ('IPCA+', 0.07), ('DI+', 0.0), ('%DI', 0.0)])
def test_titulo_sem_risco_vale_o_par_na_curva(indexador, c):
    """Cupom igual à taxa livre de risco (no DI, spread zero): o preço de modelo com PD = 0 e ℓ = 0 é o par e coincide com o da curva."""
    r, F = preco.precifica(_inst(indexador, c), REF, _curva(), 0.0, SEM, 0.7)
    assert r['pu_modelo'] == pytest.approx(1000.0, rel=1e-9) and r['pu_livre_risco'] == pytest.approx(r['pu_modelo'], rel=1e-12)
    assert F.amortizacao.sum() == pytest.approx(1000.0)

def test_spread_zero_e_pd_zero_recuperam_o_livre_de_risco():
    r, F = preco.precifica(_inst('DI+', 0.02), REF, _curva(), 0.0, SEM, 0.7, taxa_mercado=0.0)
    assert r['pu_modelo'] == pytest.approx(r['pu_livre_risco']) == pytest.approx(r['pu_taxa_mercado']) and r['pu_modelo'] > 1000

def test_credito_reduz_o_preco_e_taxa_implicita_fecha():
    h = 0.03; Q = lambda t: -np.expm1(-h * np.asarray(t, float))
    r, F = preco.precifica(_inst('DI+', 0.02), REF, _curva(), 0.005, Q, 0.7)
    assert r['pu_modelo'] < r['pu_livre_risco'] and preco.pv_mercado(F, _curva(), 'DI+', r['taxa_modelo']) == pytest.approx(r['pu_modelo'], rel=1e-10)
    assert np.allclose(F.df_modelo, F.df_livre_risco * np.exp(-(0.005 + 0.7 * h) * F.t))      # s = ℓ + LGD·h

def test_cs01_por_diferenca_finita_e_jtd():
    h = 0.02; Q = lambda t: -np.expm1(-h * np.asarray(t, float)); i = _inst('PRE', 0.13)
    r, _ = preco.precifica(i, REF, _curva(), 0.004, Q, 0.7)
    r2, _ = preco.precifica(i, REF, _curva(), 0.004 + 1e-4, Q, 0.7)
    assert r['cs01'] == pytest.approx(r['pu_modelo'] - r2['pu_modelo'], rel=1e-8) and r['cs01'] > 0
    assert r['cs01'] == pytest.approx(1e-4 * r['duration'] * r['pu_modelo'], rel=1e-3) and r['dv01'] > 0
    assert r['ead'] == 1000 and r['jtd'] == pytest.approx(0.7 * 1000 - (1000 - r['pu_modelo']))      # LGD × EAD menos o que o preço já perdeu
    assert preco.precifica(_inst('PRE', 0.0), REF, _curva(0.9), 0.0, SEM, 0.3)[0]['jtd'] == 0

def test_dias_uteis_com_feriados():
    assert int(preco.du('2026-12-24', '2026-12-28')) == 1 and 248 <= int(preco.du('2027-01-01', '2028-01-01')) <= 253

def test_amortizacao_e_agenda():
    a = pd.DataFrame(dict(data=pd.to_datetime(['2027-04-02', '2027-10-02', '2027-10-02', '2028-04-02', '2028-04-02']), evento=['Juros', 'Juros', 'Amortização', 'Juros', 'Vencimento'],
                          tipo=['DIDI', 'DIDI', 'VNA VAR/UNIF', 'DIDI', '--'], valor=[1.6, 1.6, 50.0, 1.6, 0.0]))
    E = preco.eventos_do_papel(a, pd.Timestamp('2028-04-02'))
    F = preco.fluxos(dict(indexador='PRE', saldo=800.0, c=0.1, eventos=E), REF, _curva())
    assert list(F.amortizacao) == [0.0, 400.0, 400.0] and list(F.saldo_antes) == [800.0, 800.0, 400.0]

# ------------------------------------------------------------------ grupos
def test_regra_de_grupos():
    assert grupos.nivel(60, 'ENERGISA X DISTRIBUIDORA DE ENERGIA S.A.', None) == 'forte' and grupos.nivel(60, 'LOJAS X S.A.', 'Comércio') == 'moderado'
    assert grupos.nivel(60, 'LOJAS X S.A.', 'Comércio', fianca=True) == 'forte' and grupos.nivel(50, 'ENERGIA X', None) == 'nenhum' and grupos.nivel(99, 'X', 'Saneamento, Serv. Água e Gás') == 'forte'
    E0 = pd.DataFrame(dict(cnpj=['11.111.111/0001-11'], ticker=['HOLD3'], empresa=['Holding'], setor=['Comércio']))
    ctl = {'22222222': ('33333333', 80.0, 'Intermediária', 'x'), '33333333': ('11111111', 60.0, 'Holding', 'x'), '44444444': ('55555555', 90.0, 'Fora', 'x')}
    g = grupos.aplica_regra(pd.DataFrame(dict(cnpj=['22222222000122', '44444444000144'], nome=['Loja neta', 'Outra'])), ctl, E0, {})
    assert list(g.cnpj_emissor) == ['22222222000122'] and g.suporte[0] == 'moderado' and '60.0%' not in g.controlador[0]
    manual = g.assign(suporte='nenhum', fonte='manual')
    assert list(grupos.mescla(g, manual).suporte) == ['nenhum']      # grupos.csv tem prioridade

def test_moderado_sem_kmv_piora_um_grau():
    E = pd.DataFrame(dict(cnpj=['11.111.111/0001-11'], empresa=['A'], ticker=['A'], setor='x', EDF=[0.003], V=[300.0], DP=100.0, mu=[0.14], sigma=[0.25], grau=['G3'], grau_edf=['G3'], em_default=False))
    G = pd.DataFrame(dict(cnpj_emissor=['99999999000199', '88888888000188'], cnpj_controlador=['11111111000111'] * 2, suporte=['moderado', 'forte'], emissor=['m', 'f']))
    F = cv.efetivos(E, G).set_index('empresa')
    assert F.grau['m'] == 'G4' and F.EDF_ef['m'] > F.EDF_ef['A'] and F.grau['f'] == 'G3' and F.EDF_ef['f'] == pytest.approx(0.003)

# ------------------------------------------------------------------ ECL
def test_estagios():
    assert ecl.estagio('G3', 'G3', 0.003) == 1 and ecl.estagio('G5', 'G3', 0.01) == 1 and ecl.estagio('G6', 'G3', 0.015) == 2
    assert ecl.estagio('G7', 'G7', 0.07) == 2 and ecl.estagio('G3', 'G3', 0.003, em_default=True) == 3 and ecl.estagio('G3', 'G3', 0.003, problematico=True) == 3

def test_ecl_12m_vida_e_cenarios():
    h, lgd = 0.04, 0.6; t = np.arange(1, 6.0); saldo = np.full(5, 100.0); df = lambda x: 1.1 ** -x; p = lambda x: -np.expm1(-h * x)
    um, dois, tres = (ecl.ecl(t, saldo, df, p, lgd, k, 100.0, cenarios={'base': (0.0, 1.0)}) for k in (1, 2, 3))
    assert um['ponderada'] == pytest.approx(p(1) * lgd * 100 / 1.1) and dois['ponderada'] == pytest.approx(sum((p(k) - p(k - 1)) * lgd * 100 * 1.1 ** -k for k in range(1, 6)))
    assert dois['ponderada'] > um['ponderada'] and tres['ponderada'] == pytest.approx(60.0)
    o = ecl.ecl(t, saldo, df, p, lgd, 1, 100.0)
    assert o['otimista'] < o['base'] < o['adverso'] and o['ponderada'] == pytest.approx(0.6 * o['base'] + 0.2 * o['otimista'] + 0.2 * o['adverso'])
    curto = ecl.ecl(np.array([0.5]), saldo[:1], df, p, lgd, 1, 100.0, cenarios={'base': (0.0, 1.0)})
    assert curto['ponderada'] == pytest.approx(p(0.5) * lgd * 100 * 1.1 ** -0.5)

def test_layout_da_carteira(tmp_path):
    C, sint = ecl.carrega(REF)
    assert sint and 150 <= len(C) <= 250 and C.cnpj.str.len().eq(14).all()
    ruim = pd.read_csv(ecl.SINTETICA, dtype=str).head(3); ruim.loc[0, 'indexador'] = 'IGPM'; ruim.loc[1, 'saldo'] = '-1'
    with pytest.raises(ValueError, match='indexador.*|saldo'): ecl.valida(ruim, REF)
    with pytest.raises(ValueError, match='faltam colunas'): ecl.valida(ruim.drop(columns='garantia'))
    f = tmp_path / 'real.csv'; pd.read_csv(ecl.SINTETICA, dtype=str).head(5).to_csv(f, index=False)
    assert not ecl.carrega(REF, str(f))[1]
    with pytest.raises(ValueError, match='fora da pasta'): ecl.carrega(REF, os.path.join(ecl.REPO, 'real.csv'))

@pytest.mark.parametrize('sistema', ['bullet', 'sac', 'price'])
def test_amortizacao_do_emprestimo(sistema):
    x = ecl.valida(pd.read_csv(ecl.SINTETICA, dtype=str).head(1)).assign(sistema=sistema, periodicidade_meses=6, vencimento=pd.Timestamp('2029-12-11'), saldo=600.0, indexador='PRE').iloc[0]
    F = preco.fluxos(ecl.instrumento(x, REF), REF, _curva())
    assert len(F) == 6 and F.amortizacao.sum() == pytest.approx(600.0) and (np.diff(F.saldo_antes) <= 1e-9).all()

# ------------------------------------------------------------------ tranches (credrisk cap. 11) e CRI/CRA
E3 = pd.DataFrame(dict(tranche=['subordinada', 'mezanino', 'sênior'], attach=[0.0, 0.1, 0.3], detach=[0.1, 0.3, 1.0]))

def test_tranches_casos_limite():
    lastro = pd.DataFrame(dict(ead=[50.0, 50.0], pd=[0.10, 0.10], lgd=[0.6, 0.6]))
    # correlação zero: a perda é certa e igual a LGD·PD = 6%: a subordinada perde 60% e o resto nada
    T = cri_cra.tranches(lastro, E3, rho=0.0)
    assert np.allclose(T.EL, [0.6, 0.0, 0.0], atol=1e-4)
    # correlação um: ou ninguém ou todos (perda de 60% com probabilidade 10%)
    T = cri_cra.tranches(lastro, E3, rho=1.0)
    assert np.allclose(T.EL, [0.10, 0.10, 0.10 * 0.3 / 0.7], atol=2e-3)
    T = cri_cra.tranches(lastro, E3, rho=0.3)
    assert float(np.sum(T.EL * (E3.detach - E3.attach))) == pytest.approx(0.06, rel=1e-3)      # a soma das tranches é a perda esperada da carteira

def test_casamento_do_devedor():
    assert cri_cra.chave('SLC Agrícola II') == cri_cra.chave('SLC AGRÍCOLA S.A.') == 'SLC AGRICOLA'
    m = cri_cra.mapa_nomes([(['Marfrig Global Foods S.A.'], ['03.853.896/0001-40'])])
    t = cri_cra.casa(pd.DataFrame(dict(devedor=['MARFRIG GLOBAL FOODS S.A', 'HSL'])), m, manual='nao_existe.csv')
    assert t.cnpj_emissor[0] == '03853896000140' and pd.isna(t.cnpj_emissor[1]) and list(t.origem_devedor) == ['nome', '']

def test_fluxo_equivalente_do_cri():
    F = preco.bullet(980.0, 2.0, 'IPCA+', REF, _curva(), 0.08)
    assert preco.pv_mercado(F, _curva(), 'IPCA+', 0.08) == pytest.approx(980.0)
