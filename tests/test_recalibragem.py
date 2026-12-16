"""Recalibragem com aprovação (src/recalibragem.py): a candidata não toca os vigentes, a promoção exige trilha e sanidade, e a regra de recomendação. Tudo em repositório sintético."""
import glob, json, os, shutil, sys
import numpy as np, pandas as pd, pytest

BASE = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(BASE, 'src'))
import edf, kmv_painel as kp, recalibragem as rc

POL = rc.politica(rc.Ambiente())

def _painel(fim='2024-12-31', n_cia=300, seed=5):
    """Painel trimestral sintético (mesmas companhias; default com logit(p) = −2,5 − 0,6·DD), eventos de default e escores."""
    rng = np.random.default_rng(seed); datas = kp.datas_trimestrais('2011-03-31', fim); L = []; D = []
    nivel = rng.normal(3.0, 2.0, n_cia)
    for i in range(n_cia):
        dd = nivel[i] + rng.normal(0, 1.0, len(datas)); y = (rng.random(len(datas)) < 1 / (1 + np.exp(-(-2.5 - 0.6 * np.clip(dd, -2, 10))))).astype(float)
        L.append(pd.DataFrame(dict(cnpj=f'{i:08d}000100', data=datas, status='analisada', DD=dd, dt_refer=datas, default_12m=y)))
        D += [(f'{i:08d}000100', d + pd.Timedelta(days=60)) for d, v in zip(datas, y) if v]
    P = pd.concat(L, ignore_index=True)
    E = pd.DataFrame(dict(cnpj=P.cnpj, data_balanco=P.dt_refer, altman_zem=rng.normal(5, 2, len(P))))
    return P, E, pd.DataFrame(D, columns=['cnpj', 'data'])

@pytest.fixture(scope='module')
def modelo(tmp_path_factory):
    """Repositório sintético com a vigente estimada no próprio painel e uma candidata gerada dele."""
    base = tmp_path_factory.mktemp('repo'); amb = rc.Ambiente(str(base)); os.makedirs(amb.src); os.makedirs(amb.hist)
    P, E, D = _painel(); J, _ = edf.calibra(P, E, data_estimacao='2025-01-10')
    json.dump(J, open(os.path.join(amb.src, 'edf_calibragem.json'), 'w', encoding='utf-8'))
    for f in ('escala_mestra.csv', 'recalibragem_politica.csv'): shutil.copyfile(os.path.join(BASE, 'src', f), os.path.join(amb.src, f))
    antes = _fotografia(amb)
    R = rc.candidata(amb, '2026-01-20', painel=(P, E, D))
    return str(base), antes, _fotografia(amb), R

def _fotografia(amb):
    return {os.path.relpath(f, amb.base): rc.sha(f) for f in glob.glob(os.path.join(amb.base, '**', '*'), recursive=True) if os.path.isfile(f) and not f.startswith(amb.saida)}

@pytest.fixture
def repo(modelo, tmp_path):
    """Cópia do repositório sintético com a escala candidata estritamente crescente (a sintética empata os ratings sem default, que a sanidade recusa)."""
    shutil.copytree(modelo[0], tmp_path / 'r'); amb = rc.Ambiente(str(tmp_path / 'r'))
    f = os.path.join(amb.saida, '2026-01-20', 'escala_mestra.csv'); e = pd.read_csv(f)
    e['pd_grau'] = e['pd_grau_suav'] = e.pd_ref; e.to_csv(f, index=False); _ajusta_relatorio(amb, '2026-01-20'); return amb

def _ajusta_relatorio(amb, data, **arquivos_alterados):
    """Recalcula no relatório os hashes de arquivos que o teste alterou de propósito (para chegar à sanidade)."""
    d = os.path.join(amb.saida, data); f = os.path.join(d, 'relatorio.json'); J = json.load(open(f, encoding='utf-8'))
    for c in J['componentes'].values():
        c['arquivos'] = {a: rc.sha(os.path.join(d, a)) for a in c['arquivos']}
    json.dump(J, open(f, 'w', encoding='utf-8'))

TODOS = ['edf', 'escala']

def test_candidata_nao_altera_vigentes(modelo):
    base, antes, depois, R = modelo
    assert antes == depois and antes
    d = os.path.join(base, 'saida', 'recalibragem', '2026-01-20')
    for f in ('edf_calibragem.json', 'escala_mestra.csv', 'relatorio.json', 'relatorio.xlsx', 'kmv_painel.parquet'): assert os.path.exists(os.path.join(d, f)), f
    assert not os.path.exists(os.path.join(base, 'src', 'recalibragens_log.csv'))
    assert R['recomendacao'] == 'MANTER' and R['blocos']['pd']['extras']['defaults_novos'] == 0        # mesmo painel: nada novo

@pytest.mark.parametrize('resp,just', [('', 'motivo'), ('Fulano', ''), (None, None), ('  ', 'motivo')])
def test_promove_exige_trilha(repo, resp, just):
    antes = _fotografia(repo)
    with pytest.raises(SystemExit, match='responsavel'): rc.promove(repo, '2026-01-20', resp, just, contra=True, componentes=TODOS)
    assert _fotografia(repo) == antes

def test_promover_contra_manter_exige_opcao(repo):
    antes = _fotografia(repo)
    with pytest.raises(SystemExit, match='contra-recomendacao'): rc.promove(repo, '2026-01-20', 'Fulano', 'teste', componentes=TODOS)
    assert _fotografia(repo) == antes

def test_promover_contra_investigar_exige_opcao(repo):
    f = os.path.join(repo.saida, '2026-01-20', 'relatorio.json'); J = json.load(open(f, encoding='utf-8'))
    for c in J['componentes'].values(): c['recomendacao'] = 'INVESTIGAR'
    json.dump(J, open(f, 'w', encoding='utf-8')); antes = _fotografia(repo)
    with pytest.raises(SystemExit, match='INVESTIGAR.*contra-recomendacao'): rc.promove(repo, '2026-01-20', 'Fulano', 'teste', componentes=TODOS)
    assert _fotografia(repo) == antes
    rc.promove(repo, '2026-01-20', 'Fulano', 'teste', contra=True, componentes=TODOS)
    assert (rc.le_log(repo).contra_recomendacao == 'sim').all()

NOME_CRIT = 'candidata melhora fora do tempo (Brier e log-loss menores)'
DELTAS = [f'holdout: Δ {n} (candidata de teste − vigente)' for n in ('Brier', 'log-loss')]

def test_holdout_usa_os_ultimos_n_trimestres(tmp_path, monkeypatch):
    usados = []; calibra = edf.calibra
    monkeypatch.setattr(edf, 'calibra', lambda P, E, **k: (usados.append(pd.to_datetime(P.data).max()), calibra(P, E, **k))[1])
    b = _quatro(tmp_path, [-6.0, -0.6])      # vigente treinada até 2021; painel até 2024
    assert b['extras']['holdout'] == ['2024-03-31', '2024-12-31'] and not b['extras']['favorece_vigente']
    assert usados[-1] == pd.Timestamp('2023-12-31') and usados[-2] == pd.Timestamp('2024-12-31')      # teste para antes do holdout; a final usa tudo
    T = b['resumo'].set_index('indicador'); C = b['criterios'].set_index('criterio')
    assert T.candidata['observações e defaults no holdout'].startswith('1200 e ')      # 4 trimestres x 300 companhias
    for delta, nome in zip(DELTAS, ('Brier', 'log-loss')):
        linha = f'{nome} no holdout (vigente × candidata de teste)'
        assert C.valor[delta] == pytest.approx(T.candidata[linha] - T.vigente[linha]) and C.valor[delta] < 0
    assert C.resultado[NOME_CRIT] == 'sim'
    taxa = T.vigente['taxa observada de default no holdout']
    for lado in (T.vigente, T.candidata):
        assert 0 < lado['EDF média no holdout (vigente × candidata de teste)'] < 1 and 0 <= lado['p-valor binomial (EDF média × taxa observada) (vigente × candidata de teste)'] <= 1
    assert 0 < taxa < 1
    assert 'favorece a vigente' not in C.limiar[NOME_CRIT] and not any('favorece a vigente' in a for a in b['avisos'])

def test_vigente_que_cobre_o_holdout_e_marcada(modelo):
    b = modelo[3]['blocos']['pd']; C = pd.DataFrame(b['criterios']).set_index('criterio'); T = pd.DataFrame(b['resumo']).set_index('indicador')
    assert b['extras']['favorece_vigente'] and 'comparação favorece a vigente' in C.limiar[NOME_CRIT]
    assert T.vigente['comparação no holdout'] == 'comparação favorece a vigente' and any(a.startswith('Comparação favorece a vigente') for a in b['avisos'])
    assert C.resultado[NOME_CRIT] == ('sim' if all(C.valor[d] < 0 for d in DELTAS) else 'não')      # só passa se vencer mesmo assim

def test_criterio_fora_do_tempo_nao_usa_auc(tmp_path, monkeypatch):
    monkeypatch.setattr(rc.mz, 'auc', lambda y, p: 0.5)      # AUC ruim não muda a comparação entre versões
    b = _quatro(tmp_path, [-6.0, -0.6]); C = b['criterios'].set_index('criterio')
    assert C.resultado[NOME_CRIT] == 'sim' and not any('AUC' in i for i in b['resumo'].indicador if 'holdout' in i)
    assert 'vigente: AUC na janela' in C.index and 'candidata: AUC na janela' not in C.index and C.resultado['vigente: AUC na janela'] == 'falhou'

def test_promove_sem_componente_recusa_e_lista(repo):
    antes = _fotografia(repo)
    with pytest.raises(SystemExit, match=r'--componente.*edf: MANTER; escala_rating: MANTER'): rc.promove(repo, '2026-01-20', 'Fulano', 'teste', contra=True)
    with pytest.raises(SystemExit, match='não tem spread_qp'): rc.promove(repo, '2026-01-20', 'Fulano', 'teste', contra=True, componentes=['spread_qp'])
    assert _fotografia(repo) == antes

@pytest.mark.parametrize('sozinho', ['edf', 'escala'])
def test_edf_e_escala_so_juntas(repo, sozinho):
    antes = _fotografia(repo)
    with pytest.raises(SystemExit, match='promovidas juntas.*PD por rating'): rc.promove(repo, '2026-01-20', 'Fulano', 'teste', contra=True, componentes=[sozinho])
    assert _fotografia(repo) == antes

def test_promover_o_par_registra_log_por_componente(repo):
    antes = _fotografia(repo); rc.promove(repo, '2026-01-20', 'Fulano', 'teste', contra=True, componentes=TODOS); depois = _fotografia(repo)
    mudou = {f.replace(os.sep, '/') for f in set(antes) | set(depois) if antes.get(f) != depois.get(f)}
    proprios = {f'{"src" if onde == "src" else "saida/historico"}/{destino}' for n in rc.JUNTOS for ds in rc.COMPONENTES[n]['arquivos'].values() for onde, destino in ds}
    assert {'src/edf_calibragem.json', 'src/escala_mestra.csv'} <= mudou and mudou <= proprios | {'src/recalibragens_log.csv'}
    L = rc.le_log(repo).set_index('componente')
    for n, arquivo in (('edf', 'edf_calibragem.json'), ('escala_rating', 'escala_mestra.csv')): assert arquivo in L.hash_arquivos[n] and arquivo in L.versao_anterior[n]

def test_contra_recomendacao_vale_por_componente(repo):
    f = os.path.join(repo.saida, '2026-01-20', 'relatorio.json'); J = json.load(open(f, encoding='utf-8')); J['componentes']['edf']['recomendacao'] = 'TROCAR'
    json.dump(J, open(f, 'w', encoding='utf-8'))
    with pytest.raises(SystemExit, match=r'MANTER \(escala_rating\)'): rc.promove(repo, '2026-01-20', 'Fulano', 'teste', componentes=TODOS)
    assert not len(rc.le_log(repo))
    rc.promove(repo, '2026-01-20', 'Fulano', 'teste', contra=True, componentes=TODOS)
    assert rc.le_log(repo).set_index('componente').contra_recomendacao.to_dict() == {'edf': 'não', 'escala_rating': 'sim'}

def test_secao_do_app_sem_candidata(tmp_path):
    from streamlit.testing.v1 import AppTest
    def pagina(src, base):
        import sys; sys.path.insert(0, src)
        import recalibragem, recalibragem_app
        recalibragem_app.secao(recalibragem.Ambiente(base))
    os.makedirs(tmp_path / 'src')
    at = AppTest.from_function(pagina, args=(os.path.join(BASE, 'src'), str(tmp_path)), default_timeout=60); at.run()
    assert not at.exception, at.exception
    assert at.subheader[0].value == 'Recalibragem periódica' and any('Ainda não há candidata' in i.value for i in at.info)
    assert any('promoção é manual' in c.value for c in at.caption) and len(at.dataframe) == 1

def test_log_registra_hash_e_recomendacao(repo):
    d = os.path.join(repo.saida, '2026-01-20'); anterior = rc.sha(os.path.join(repo.src, 'edf_calibragem.json'))
    rc.promove(repo, '2026-01-20', 'Fulano', 'teste', contra=True, componentes=TODOS)
    L = rc.le_log(repo).set_index('componente')
    assert list(rc.le_log(repo).columns) == rc.COLUNAS_LOG and set(L.index) == {'edf', 'escala_rating'}
    assert (L.recomendacao_do_relatorio == 'MANTER').all() and (L.contra_recomendacao == 'sim').all() and (L.responsavel == 'Fulano').all()
    assert rc.sha(os.path.join(d, 'edf_calibragem.json')) in L.hash_arquivos['edf'] and rc.sha(os.path.join(d, 'escala_mestra.csv')) in L.hash_arquivos['escala_rating']
    assert anterior in L.versao_anterior['edf'] and L.versao_anterior['edf'].startswith('2025-01-10')
    for onde in (repo.src, repo.hist): assert rc.sha(os.path.join(onde, 'edf_calibragem.json')) == rc.sha(os.path.join(d, 'edf_calibragem.json'))
    assert rc.sha(os.path.join(repo.src, 'escala_mestra.csv')) == rc.sha(os.path.join(d, 'escala_mestra.csv'))

def test_sanidade_bloqueia_pd_nao_monotonica(repo):
    f = os.path.join(repo.saida, '2026-01-20', 'escala_mestra.csv'); e = pd.read_csv(f); e.loc[3, 'pd_grau'] = e.pd_grau[2]; e.to_csv(f, index=False)      # empate também bloqueia
    antes = _fotografia(repo)
    with pytest.raises(SystemExit, match='alterados'): rc.promove(repo, '2026-01-20', 'Fulano', 'teste', contra=True, componentes=TODOS)
    _ajusta_relatorio(repo, '2026-01-20')
    with pytest.raises(SystemExit, match='estritamente crescente'): rc.promove(repo, '2026-01-20', 'Fulano', 'teste', contra=True, componentes=TODOS)
    assert _fotografia(repo) == antes

def test_sanidade_bloqueia_auc_baixa(repo):
    f = os.path.join(repo.saida, '2026-01-20', 'edf_calibragem.json'); J = json.load(open(f, encoding='utf-8')); J['modelos']['A']['auc'] = 0.69
    json.dump(J, open(f, 'w', encoding='utf-8')); _ajusta_relatorio(repo, '2026-01-20')
    with pytest.raises(SystemExit, match='AUC'): rc.promove(repo, '2026-01-20', 'Fulano', 'teste', contra=True, componentes=TODOS)

def _crit(**k): return dict(dict(vigente_falha=False, candidata_falha=False, melhora=False, significativa=False, material=False, defaults_novos=30), **k)

def test_regra_de_decisao():
    assert rc.decide(_crit(vigente_falha=True, melhora=True), POL)[0] == 'TROCAR'                        # por falha
    assert rc.decide(_crit(significativa=True, material=True, melhora=True), POL)[0] == 'TROCAR'         # por materialidade
    assert rc.decide(_crit(), POL)[0] == 'MANTER'
    assert rc.decide(_crit(significativa=True, melhora=True), POL)[0] == 'MANTER'                        # significativa sem materialidade
    assert rc.decide(_crit(vigente_falha=True), POL)[0] == 'MANTER'                                      # candidata não melhora
    assert rc.decide(_crit(vigente_falha=True, candidata_falha=True, melhora=True), POL)[0] == 'INVESTIGAR'

def test_defaults_novos_abaixo_do_minimo_forcam_manter():
    tudo = dict(vigente_falha=True, melhora=True, significativa=True, material=True)
    assert rc.decide(_crit(defaults_novos=9, **tudo), POL)[0] == 'MANTER' and rc.decide(_crit(defaults_novos=10, **tudo), POL)[0] == 'TROCAR'
    assert rc.decide(_crit(defaults_novos=0, vigente_falha=True, candidata_falha=True), POL)[0] == 'MANTER'

def _quatro(tmp_path, vigente_coef, seed=5):
    """Vigente com painel até 2021 e coeficientes dados; a candidata vê o painel até 2024 (janela posterior com defaults sintéticos)."""
    amb = rc.Ambiente(str(tmp_path)); os.makedirs(amb.src); os.makedirs(amb.hist)
    P, E, D = _painel(seed=seed); Pv = P[P.data <= '2021-12-31']; J, _ = edf.calibra(Pv, E, data_estimacao='2023-01-10')
    if vigente_coef: J['modelos']['A']['coef'] = vigente_coef
    json.dump(J, open(os.path.join(amb.src, 'edf_calibragem.json'), 'w', encoding='utf-8'))
    shutil.copyfile(os.path.join(BASE, 'src', 'escala_mestra.csv'), os.path.join(amb.src, 'escala_mestra.csv'))
    return rc.candidata(amb, '2026-01-20', painel=(P, E, D))['blocos']['pd']

def test_avaliacao_na_janela_vigente_descalibrada(tmp_path):
    b = _quatro(tmp_path, [-6.0, -0.6]); C = b['criterios'].set_index('criterio')      # vigente prevê muito menos default do que ocorre
    assert b['extras']['defaults_novos'] >= 10
    assert C.resultado['vigente: calibragem total (binomial, Jeffreys)'] == 'falhou'
    assert C.resultado[NOME_CRIT] == 'sim' and b['recomendacao'] in ('TROCAR', 'INVESTIGAR')

def test_jeffreys_e_psi():
    lo, hi = rc.jeffreys(0, 100); assert lo == 0 and 0 < hi < 0.03
    lo, hi = rc.jeffreys(10, 100); assert lo < 0.10 < hi
    x = np.random.default_rng(1).normal(size=5000)
    assert rc.psi(x, x) == pytest.approx(0) and rc.psi(x, x + 1.0) > 0.25 and rc.psi(x, []) is None

def test_marcos_da_rotina(repo):
    assert rc.marco_anterior('2026-01-15') == '2025-10-15' and rc.marco_anterior('2026-01-16') == '2026-01-15'
    assert not rc.devida(repo, '2026-04-15') and rc.devida(repo, '2026-04-16')        # há candidata de 2026-01-20
