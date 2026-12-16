"""α e β congelados (spread_qp): a rodada diária só reestima ℓ; a candidata não toca o vigente; promoção com trilha. Dados sintéticos."""
import json, os, shutil, sys
import numpy as np, pandas as pd, pytest

BASE = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(BASE, 'src')); sys.path.insert(0, os.path.dirname(__file__))
import recalibragem as rc
from aplicacoes import calibra_spread as cal, curvas as cv
from test_aplicacoes import R_CC, ROT, _carteira, _emissores, _gerador
from test_recalibragem import _ajusta_relatorio, _fotografia, _painel

ALFA, BETA = -0.3, 0.8

def _mercado(alpha, beta, l_di=0.004, ruido=0.0, seed=1):
    E = _emissores(); lgd = cv.carrega_lgd(); z = cv.z_hibrida(_gerador(), ROT); d = _carteira(E, 60)
    d['grau'] = E.set_index('cnpj').grau.loc[d.cnpj_kmv].values
    B = cal.Base(d.assign(spread_mercado=0.01), E, R_CC, lgd, z)
    e = np.random.default_rng(seed).normal(0, ruido, len(d))
    d['spread_mercado'] = np.expm1((np.where(B.grupo == 'DI', l_di, 0.009) + B.credito(alpha, beta)) * np.exp(e))
    return d, E, lgd, z

def _vigente(caminho, alpha=ALFA, beta=BETA):
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    json.dump(dict(data_estimacao='2025-12-15', periodo=['2025-12-15', '2025-12-15'], alpha=alpha, beta=beta, origem='teste'), open(caminho, 'w', encoding='utf-8'))
    return caminho

def test_congelado_mantem_alfa_beta_e_l_segue_diario(tmp_path):
    f = _vigente(str(tmp_path / 'v.json')); antes = open(f, 'rb').read(); l = []
    for l_di, a in ((0.004, -0.3), (0.006, -0.9)):      # dois "dias": o mercado muda o ℓ e até o α verdadeiro
        d, E, lgd, z = _mercado(a, BETA, l_di)
        C, porte = cal.calibra_rodada(d, E, R_CC, lgd, z, path=f)
        assert (C['alpha'], C['beta'], C['modo_qp'], porte) == (ALFA, BETA, 'congelado', None) and C['spread_qp']['data_estimacao'] == '2025-12-15'
        l.append({(x['indexador'], x['faixa']): x['l'] for x in C['l']}['DI', 'todas'])
    assert l[0] == pytest.approx(0.004, abs=2e-5) and abs(l[1] - l[0]) > 5e-4
    assert open(f, 'rb').read() == antes
    d, E, lgd, z = _mercado(-0.9, BETA)
    D, _ = cal.calibra_rodada(d, E, R_CC, lgd, z, modo='diario', path=f)
    assert D['modo_qp'] == 'diario' and D['alpha'] == pytest.approx(-0.9, abs=0.02)

def test_congelado_com_porte_tambem_nao_mexe_em_alfa_beta(tmp_path):
    f = _vigente(str(tmp_path / 'v.json')); d, E, lgd, z = _mercado(-0.9, 1.1, ruido=0.1)
    C, porte = cal.calibra_rodada(d, E, R_CC, lgd, z, valor_mercado={c: 1e9 * (i + 1) for i, c in enumerate(E.cnpj)}, path=f)
    assert (C['alpha'], C['beta']) == (ALFA, BETA) and porte is not None

def test_modo_invalido():
    with pytest.raises(ValueError): cal.q_fixo('semanal')

def test_vigente_do_repositorio():
    V = cal.le_vigente()
    assert V['data_estimacao'] and V['origem'] and V['beta'] > 0 and not cal.no_limite_qp(V['alpha'], V['beta'])

def _spread(n_dias, alpha=ALFA, beta=BETA):
    dias = {}
    for i, dia in enumerate(pd.bdate_range('2025-10-01', periods=n_dias)):
        d, E, lgd, z = _mercado(alpha, beta, 0.004 + 0.0002 * (i % 3), ruido=0.02, seed=i); dias[dia] = d
    return dict(dias=dias, E=E, r=R_CC, lgd=lgd, z=z, porte=None)

@pytest.fixture
def amb(tmp_path):
    import edf
    a = rc.Ambiente(str(tmp_path)); os.makedirs(a.src); os.makedirs(a.hist)
    P, E, D = _painel(n_cia=200); J, _ = edf.calibra(P, E, data_estimacao='2025-01-10')
    json.dump(J, open(os.path.join(a.src, 'edf_calibragem.json'), 'w', encoding='utf-8'))
    for f in ('escala_mestra.csv', 'recalibragem_politica.csv'): shutil.copyfile(os.path.join(BASE, 'src', f), os.path.join(a.src, f))
    _vigente(os.path.join(a.src, rc.VIGENTE_QP), -0.9, 0.8); a.painel = (P, E, D)
    p = pd.read_csv(os.path.join(a.src, 'recalibragem_politica.csv'))      # janela curta: 3 subjanelas de 2 dias
    p.loc[p.parametro == 'spread_janela_dias', 'valor'] = 6; p.loc[p.parametro == 'spread_subjanela_dias', 'valor'] = 2
    p.to_csv(os.path.join(a.src, 'recalibragem_politica.csv'), index=False)
    return a

def test_candidata_de_spread_nao_altera_vigente_e_promove_com_trilha(amb):
    antes = _fotografia(amb)
    R = rc.candidata(amb, '2026-01-20', painel=amb.painel, spread=_spread(6))
    assert _fotografia(amb) == antes
    b = R['blocos']['spread']; T = b['resumo'].set_index('indicador')
    assert b['recomendacao'] == 'TROCAR' and R['componentes']['spread_qp']['sanidade'] == []
    assert T.candidata['α'] == pytest.approx(ALFA, abs=0.05) and T.candidata['β'] == pytest.approx(BETA, abs=0.03)
    assert T.candidata['erro do log na janela'] < 0.9 * T.vigente['erro do log na janela']
    assert {'erro absoluto médio na janela (bps)', 'Spearman na janela'} <= set(T.index)
    anterior = rc.sha(os.path.join(amb.src, rc.VIGENTE_QP))
    f = os.path.join(amb.saida, '2026-01-20', 'escala_mestra.csv'); e = pd.read_csv(f)      # a escala sintética empata ratings; a sanidade recusaria
    e['pd_grau'] = e['pd_grau_suav'] = e.pd_ref; e.to_csv(f, index=False); _ajusta_relatorio(amb, '2026-01-20')
    rc.promove(amb, '2026-01-20', 'Fulano', 'teste', contra=True)      # o bloco de PD sintético recomenda MANTER
    V = cal.le_vigente(os.path.join(amb.src, rc.VIGENTE_QP)); L = rc.le_log(amb).set_index('componente')
    assert V['data_estimacao'] == '2026-01-20' and V['alpha'] == pytest.approx(T.candidata['α'])
    assert L.contra_recomendacao['spread_qp'] == 'não' and anterior in L.versao_anterior['spread_qp'] and L.versao_anterior['spread_qp'].startswith('2025-12-15')
    X = {x['componente']: x for x in rc.versoes_vigentes(amb)}
    assert X['spread_qp']['responsavel'] == 'Fulano' and X['spread_qp']['alpha'] == V['alpha']

def test_sem_as_tres_subjanelas_nao_troca(amb):
    b = rc.candidata(amb, '2026-01-20', painel=amb.painel, spread=_spread(4))['blocos']['spread']
    assert b['recomendacao'] == 'INVESTIGAR' and (b['criterios'].resultado == 'sem dados').sum() == 2

def test_regra_do_spread():
    pol = rc.politica(rc.Ambiente())
    assert rc.decide_spread(0.10, True, pol)[0] == 'TROCAR' and rc.decide_spread(0.09, True, pol)[0] == 'MANTER'
    assert rc.decide_spread(0.30, False, pol)[0] == 'INVESTIGAR' and rc.decide_spread(0.30, None, pol)[0] == 'INVESTIGAR'
