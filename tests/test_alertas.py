"""Sinais de alerta (src/alertas): layout, cada sinal em caso construído à mão e no vizinho do limiar, severidade, base simulada e processamento sem disco."""
import glob, io, os, sys
import numpy as np, pandas as pd, pytest

BASE = os.path.join(os.path.dirname(__file__), '..'); HIST = os.path.join(BASE, 'saida', 'historico')
sys.path.insert(0, os.path.join(BASE, 'src'))
from alertas import layout, sinais, simulada, xlsx, metodo, relatorio_pdf

DB = '2026-12-15'
PD = dict(G1=0.0007, G2=0.0014, G3=0.0028, G4=0.0071, G5=0.0158, G6=0.0265, G7=0.0935)
ALVO = '00000001000100'
PARES = [f'{i:08d}000100' for i in (2, 3, 4)]
PAR = layout.carrega_params()

def mundo(edf, antes=None, **kw):
    """Base mínima: o alvo com EDF `edf` e três pares do mesmo setor em G4 sem movimento. antes: {meses: EDF do alvo} (padrão: a mesma EDF 1 e 3 meses antes; {} = sem histórico)."""
    cnpjs = [ALVO, *PARES]; hoje = pd.Series([edf, *[PD['G4']] * 3], index=cnpjs)
    antes = {1: edf, 3: edf} if antes is None else antes
    L = [dict(cnpj=c, data=pd.Timestamp(DB) - pd.DateOffset(months=k), EDF=v if c == ALVO else PD['G4']) for k in (1, 3) for c, v in zip(cnpjs, [antes.get(k)] * 4) if c != ALVO or v is not None]
    M = pd.DataFrame(L); M['data'] = M.data.values.astype('datetime64[ns]')
    d = dict(data=DB, edf=hoje, setor=pd.Series('Alimentos', index=cnpjs), setores={c: 'Alimentos' for c in cnpjs}, mensal=M.sort_values('data'), cal=dict(l=[], l_incentivada=[]), qp=(0.0, 1.0))
    d.update(kw); return sinais.Base(**d)

def carteira(pd_int, alvo=None, pd_pares=PD['G4']):
    L = [dict(cnpj=c, rating_interno='B1', pd_interna_12m=p, ead_total=1e6) for c, p in [(ALVO, pd_int), *[(c, pd_pares) for c in PARES]]]
    L[0].update(alvo or {})
    return layout.valida(pd.DataFrame(L), DB)[0]

def roda(base, tomadores, cnpj=ALVO):
    R, av = sinais.avalia(tomadores, base, PAR)
    return R.set_index('cnpj').loc[cnpj], R, av

def codigos(x): return set(x.sinais.split(';')) - {''}

def papeis(spread_bps, degrau='1'):
    return pd.DataFrame([dict(cnpj=ALVO, cnpj_kmv=ALVO, papel='XXXX11', degrau=degrau, indexador='DI+', incentivada=False, duration=2.0, spread_bps=spread_bps, lgd=1.0)])

def escores(z_ant, zona_ant, z, zona, cnpj=ALVO):
    return pd.DataFrame([dict(cnpj=cnpj, data_balanco=pd.Timestamp(d), dt_receb=pd.Timestamp(d), altman_zem=v, zona_altman_zem=n) for d, v, n in (('2026-06-30', z_ant, zona_ant), ('2026-09-30', z, zona))])

# ---------------------------------------------------------------- layout e parâmetros
def _linha(**kw):
    d = dict(cnpj='11.111.111/0001-11', rating_interno='A1', pd_interna_12m=0.02, ead_total=100.0); d.update(kw); return pd.DataFrame([d])

def test_valida_rejeita():
    with pytest.raises(ValueError, match='faltam colunas'): layout.valida(_linha().drop(columns='pd_interna_12m'), DB)
    for p in (0, 1.5, -0.1, 'abc'):
        with pytest.raises(ValueError, match='pd_interna_12m'): layout.valida(_linha(pd_interna_12m=p), DB)
    with pytest.raises(ValueError, match='em_default_interno'): layout.valida(_linha(em_default_interno='talvez'), DB)
    with pytest.raises(ValueError, match='ead_total'): layout.valida(_linha(ead_total=-1), DB)
    with pytest.raises(ValueError, match='repetido'): layout.valida(pd.concat([_linha(), _linha()]), DB)
    with pytest.raises(ValueError, match='dias_atraso_max'): layout.valida(_linha(dias_atraso_max=1.5), DB)
    df, av = layout.valida(_linha(cnpj='', pd_interna_12m=1, em_default_interno='Sim'), DB)
    assert df.em_default_interno.iloc[0] and df.cnpj.iloc[0] == '' and any('sem CNPJ' in a for a in av)

def test_template_roundtrip():
    X = pd.ExcelFile(io.BytesIO(layout.template_xlsx(layout.parametros_df())))
    assert X.sheet_names == ['Tomadores', 'Dicionario', 'Parametros']
    df, _ = layout.valida(pd.read_excel(X, sheet_name='Tomadores', dtype=object), DB)
    assert len(df) == 10 and df.em_default_interno.sum() == 1
    assert layout.carrega_params(pd.read_excel(X, sheet_name='Parametros')) == PAR
    assert PAR['criterios_spread'] == ('1', '2', '2b', '3') and PAR['razao_edf'] == 2.0 and PAR['razao_divergencia'] == 3.0
    with pytest.raises(ValueError, match='razao_divergencia'): layout.carrega_params(layout.parametros_df().assign(valor=lambda d: d.valor.where(d.parametro != 'razao_divergencia', '1')))

# ---------------------------------------------------------------- sinais
def test_s1_evento_formal():
    B = mundo(PD['G4'], eventos={ALVO[:8] + '000200': 'evento formal IPE'})          # pela raiz
    x = roda(B, carteira(PD['G4']))[0]; assert codigos(x) == {'S1'} and x.severidade == 'crítico'
    assert codigos(roda(B, carteira(PD['G4'], dict(em_default_interno='sim')))[0]) == set()
    assert codigos(roda(mundo(PD['G4']), carteira(PD['G4']))[0]) == set()

def test_s2_divergencia_persistente():
    B = mundo(PD['G4'])
    x = roda(B, carteira(PD['G2']))[0]
    assert codigos(x) == {'S2'} and x.severidade == 'moderado' and x.gap_notches == 2 and x.gap_setor == 0 and 'seguidos' in x.motivos
    assert codigos(roda(B, carteira(PD['G3']))[0]) == set()                                              # 1 grau
    assert codigos(roda(mundo(PD['G4'], antes={1: PD['G3'], 3: PD['G4']}), carteira(PD['G2']))[0]) == set()      # não persistiu

def test_s2_sem_persistencia_conta_como_moderado():
    B = mundo(PD['G4'], antes={}, papeis=papeis(400.0))
    x = roda(B, carteira(PD['G2']))[0]
    assert codigos(x) == {'S2', 'S4'} and sinais.SEM_PERSISTENCIA in x.motivos and x.severidade == 'moderado'
    y = roda(mundo(PD['G4'], papeis=papeis(400.0)), carteira(PD['G2']))[0]                               # com histórico, o mesmo par de sinais é alto
    assert codigos(y) == {'S2', 'S4'} and y.severidade == 'alto'

def test_desconto_do_setor():
    """Setor inteiro 2 graus pior no mercado: nenhum S2; só o alvo deslocado mais 2 graus dispara."""
    B = mundo(PD['G4'])
    R = roda(B, carteira(PD['G2'], pd_pares=PD['G2']))[1]
    assert (R.gap_notches == 2).all() and (R.gap_setor == 2).all() and (R.sinais == '').all()
    x = roda(mundo(PD['G6']), carteira(PD['G2'], pd_pares=PD['G2']))[0]
    assert x.gap_relativo == 2 and codigos(x) == {'S2'}

def test_s3_deterioracao_sem_reacao():
    velha, nova = dict(data_ultima_revisao_rating='2026-01-10'), dict(data_ultima_revisao_rating='2026-11-30', rating_interno_anterior='B2')
    caso = lambda antes, agora=0.011, campos=velha: codigos(roda(mundo(agora, antes={1: agora, 3: antes}), carteira(agora, campos))[0])
    assert caso(0.005) == {'S3'}
    assert caso(0.0058) == set()                                                 # razão 1,9
    assert caso(0.003, agora=0.0071) == set()                                    # razão 2,4, alta de 0,41 p.p.
    assert caso(0.005, campos=nova) == set()                                     # o banco reagiu
    assert caso(0.005, campos=dict(nova, rating_interno_anterior='B1')) == {'S3'}       # revisou e manteve
    R, av = roda(mundo(0.011, antes={1: 0.011, 3: 0.005}), carteira(0.011))[1:]
    assert not R.sinais.str.contains('S3').any() and any('S3 não avaliado' in a for a in av)

def test_s4_spread_implicito():
    B = mundo(PD['G2'], papeis=papeis(70.0))                                     # ℓ = 0, α = 0, β = 1, LGD = 1: PD = s / (1 + s)
    x = roda(B, carteira(PD['G2']))[0]
    assert codigos(x) == {'S4'} and x.pd_implicita_spread == pytest.approx(0.007 / 1.007, rel=1e-6) and x.severidade == 'moderado'
    assert codigos(roda(B, carteira(PD['G3']))[0]) == set()                      # G4 contra G3: dentro da folga de 1 grau
    assert codigos(roda(mundo(PD['G2'], papeis=papeis(70.0, degrau='6g')), carteira(PD['G2']))[0]) == set()

def test_s5_fundamentos():
    x = roda(mundo(PD['G4'], escores=escores(6.5, 'segura', 5.0, 'cinzenta')), carteira(PD['G4']))[0]
    assert codigos(x) == {'S5'} and x.escore_anterior == 6.5 and x.escore_atual == 5.0
    assert codigos(roda(mundo(PD['G4'], escores=escores(8.0, 'segura', 6.0, 'segura')), carteira(PD['G4']))[0]) == set()

def test_s6_divergencia_inversa():
    x = roda(mundo(PD['G2']), carteira(PD['G4']))[0]
    assert codigos(x) == {'S6'} and x.severidade == 'informativo'
    assert codigos(roda(mundo(PD['G3']), carteira(PD['G4']))[0]) == set()
    assert codigos(roda(mundo(PD['G2'], antes={}), carteira(PD['G4']))[0]) == set()        # sem persistência, não dispara

def test_s2_nao_satura_no_ultimo_grau():
    """PD interna e EDF no mesmo último grau: a razão contínua dispara S2; razão abaixo do limiar não."""
    x = roda(mundo(0.25), carteira(0.04))[0]
    assert x.gap_notches == 0 and x.razao_edf_pd == pytest.approx(6.25) and codigos(x) == {'S2'}
    assert codigos(roda(mundo(0.10), carteira(0.04))[0]) == set()                                       # 2,5x
    assert codigos(roda(mundo(0.25, antes={1: 0.05, 3: 0.05}), carteira(0.04))[0]) == set()             # não persistiu

def test_s6_exige_mercado_melhor():
    """Setor 2 graus pior no mercado e o tomador no mesmo grau: relativo ao setor parece inverso, mas o mercado não está melhor, então não há S6."""
    x = roda(mundo(PD['G4']), carteira(PD['G4'], pd_pares=PD['G2']))[0]
    assert x.gap_relativo == -2 and x.razao_edf_pd == pytest.approx(1) and codigos(x) == set()
    y = roda(mundo(0.04), carteira(0.30))[0]                                                             # os dois em G7, mercado muito melhor
    assert y.gap_notches == 0 and codigos(y) == {'S6'}

def test_severidade():
    s = sinais.severidade
    assert s(['S1', 'S6']) == 'crítico'
    assert s(['S2', 'S4']) == s(['S3', 'S5']) == 'alto'
    assert s(['S2']) == s(['S3']) == s(['S4', 'S5']) == s(['S4', 'S6']) == 'moderado'
    assert s(['S2', 'S4'], s2_verificado=False) == 'moderado' and s(['S3', 'S4'], s2_verificado=False) == 'alto'
    assert s(['S6']) == 'informativo' and s([]) == 'sem alerta'

def test_casamento_nenhum():
    fora = '00000099000100'
    B = mundo(PD['G7'], papeis=papeis(900.0).assign(cnpj=fora), escores=escores(6.5, 'segura', 3.0, 'distress', cnpj=fora), eventos={fora: 'evento formal SND'})
    T = carteira(PD['G1']); T.loc[0, 'cnpj'] = fora
    x, R, av = roda(B, T, fora)
    assert x.casamento == 'nenhum' and codigos(x) == {'S1', 'S5'} and x.rating_mercado == '' and np.isfinite(x.contexto_setor) and any('sem casamento' in a for a in av)
    assert x.severidade == 'crítico'
    assert R.severidade.map(sinais.SEVERIDADES.index).is_monotonic_increasing

def test_concordancia():
    R = roda(mundo(PD['G4']), carteira(PD['G2']))[1]
    C, P, r = sinais.concordancia(R)
    assert C.loc['G2', 'G4'] == 1 and C.loc['G4', 'G4'] == 3 and P.loc['G4', 'G4'] == 1
    assert r['diagonal'] == 0.75 and r['dois_ou_mais'] == 0.25 and r['assimetria'] == 0.25
    assert r['total'] == 4 and r['cobertura'] == 1 and r['sem_rating_mercado'] == 0 and sum(r['sem_rating'].values()) == 0

def test_sem_rating_de_mercado_e_nao_avaliado():
    """Sem casamento e sem S1 nem S5: 'não avaliado', fora das medidas de concordância e contado na coluna sem rating."""
    fora = '00000099000100'
    T = carteira(PD['G2']); T.loc[0, 'cnpj'] = fora
    x, R, _ = roda(mundo(PD['G4']), T, fora)
    assert x.rating_mercado == '' and codigos(x) == set() and x.severidade == 'não avaliado'
    assert sinais.com_cobertura('sem alerta', True) == 'sem alerta' and sinais.com_cobertura('moderado', False) == 'moderado'
    C, P, r = sinais.concordancia(R)
    assert r['tomadores'] == 3 and r['total'] == 4 and r['sem_rating_mercado'] == 1 and r['sem_rating']['G2'] == 1 and r['cobertura'] == 0.75
    assert 0 < r['cobertura_ead'] < 1 and int(C.values.sum()) == 3
    assert R.severidade.map(sinais.SEVERIDADES.index).is_monotonic_increasing

# ---------------------------------------------------------------- base simulada e XLSX
@pytest.fixture(scope='module')
def real():
    if not glob.glob(os.path.join(HIST, 'resultado_*.csv')): pytest.skip('sem histórico: rode run_all.py')
    return sinais.carrega_base(HIST)

def test_simulada_deterministica_e_cobre_os_sinais(real):
    D = simulada.gera(real)
    pd.testing.assert_frame_equal(D, simulada.gera(real))
    assert len(D) == 120 and D.simulada.all() and not D.cnpj[D.cnpj != ''].duplicated().any()
    T, _ = layout.valida(D, real.data); R = sinais.avalia(T, real, PAR)[0]
    for k in sinais.CODIGOS:
        assert R.sinais.str.contains(k).any() or any(k in a for a in D.attrs['avisos']), k
    assert set(R.casamento) == {'exato', 'raiz', 'grupo', 'nenhum'}
    assert not R[R.casamento == 'nenhum'].sinais.str.contains('S2|S3|S4|S6').any()

_VIGIA = dict(ligado=False, escritas=[], instalado=False)

def _audita(evento, args):
    if not _VIGIA['ligado']: return
    if evento == 'open' and isinstance(args[1], str) and set(args[1]) & set('wax+') and not str(args[0]).endswith('.pyc') and '__pycache__' not in str(args[0]): _VIGIA['escritas'].append(str(args[0]))
    elif evento in ('tempfile.mkstemp', 'tempfile.mkdtemp'): _VIGIA['escritas'].append(str(args[0]))

def test_nada_gravado_em_disco():
    if not _VIGIA['instalado']: sys.addaudithook(_audita); _VIGIA['instalado'] = True
    B = mundo(PD['G4'], papeis=papeis(400.0), escores=escores(6.5, 'segura', 5.0, 'cinzenta')); T = carteira(PD['G2'])
    _VIGIA.update(ligado=True, escritas=[])
    try:
        R, av = sinais.avalia(T, B, PAR); C, P, r = sinais.concordancia(R); b = xlsx.exporta(R, (C, P), r, PAR, 'a' * 64, DB, av)
        pdf = relatorio_pdf.gera(R, (C, P), r, PAR, 'a' * 64, DB, av, False)
    finally: _VIGIA['ligado'] = False
    assert _VIGIA['escritas'] == [] and pdf.startswith(b'%PDF')
    X = pd.read_excel(io.BytesIO(b), sheet_name=None)
    assert list(X) == ['Resumo', 'Alertas', 'Tomadores', 'Concordancia', 'Parametros'] and len(X['Tomadores']) == 4 and len(X['Alertas']) == 1
    assert 'a' * 64 in X['Resumo'].valor.astype(str).tolist()

# ---------------------------------------------------------------- relatório PDF e texto do método
def _pdf(base, tomadores, origem, simulada_):
    R, av = sinais.avalia(tomadores, base, PAR); C, P, r = sinais.concordancia(R)
    return relatorio_pdf.gera(R, (C, P), r, PAR, origem, base.data, av, simulada_)

def _paginas(b):
    pypdf = pytest.importorskip('pypdf')
    return [p.extract_text() for p in pypdf.PdfReader(io.BytesIO(b)).pages]

def test_pdf_da_base_simulada(real):
    b = _pdf(real, layout.valida(simulada.gera(real), real.data)[0], xlsx.BASE_SIMULADA, True)
    assert b.startswith(b'%PDF')
    P = _paginas(b); texto = '\n'.join(P)
    assert len(P) >= 5 and 'Apêndice A' in texto and 'Apêndice B' in texto
    assert all(relatorio_pdf.RODAPE_SIMULADA in p for p in P)

def test_pdf_da_base_enviada():
    b = _pdf(mundo(PD['G4']), carteira(PD['G2']), 'a' * 64, False)
    texto = '\n'.join(_paginas(b))
    assert 'a' * 64 in texto and 'BASE SIMULADA' not in texto

def test_metodo_reflete_os_parametros():
    texto = lambda par: ' '.join(t for _, t in metodo.paragrafos(par))
    assert '3,00x' in texto(PAR) and '4,00x' not in texto(PAR)
    novo = dict(PAR, razao_divergencia=4.0)
    assert '4,00x' in texto(novo) and '4,00x' in metodo.markdown_app(novo)
