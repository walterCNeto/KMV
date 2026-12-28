"""Leitor do COTAHIST, ajuste de eventos e contingência pelo Yahoo (sem rede; linhas sintéticas no layout da B3)."""
import datetime as dt, io, os, sys, urllib.error, zipfile
import numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import kmv_nucleo as nuc
import precos
from precos import cotahist as ch

def linha(data, ticker, preco, tpmerc='010', codbdi='02', especi='ON      NM', fatcot=1, volume=1000, isin='BRAAAAACNOR1', dismes=100):
    l = [' '] * 245
    def poe(i, j, v): assert len(v) == j - i + 1, (i, j, v); l[i - 1:j] = v
    num = lambda v, n: f'{int(round(v)):0{n}d}'
    poe(1, 2, '01'); poe(3, 10, f'{pd.Timestamp(data):%Y%m%d}'); poe(11, 12, codbdi); poe(13, 24, f'{ticker:<12}'); poe(25, 27, tpmerc); poe(40, 49, f'{especi:<10}')
    for i, j, m in ((57, 69, 0.99), (70, 82, 1.01), (83, 95, 0.98), (109, 121, 1.0)): poe(i, j, num(preco * m * 100, 13))
    poe(153, 170, num(volume, 18)); poe(171, 188, num(volume * preco * 100 / fatcot, 18)); poe(211, 217, num(fatcot, 7)); poe(231, 242, isin); poe(243, 245, num(dismes, 3))
    return ''.join(l) + '\n'

def zipa(linhas):
    b = io.BytesIO()
    with zipfile.ZipFile(b, 'w') as z: z.writestr('COTAHIST.TXT', ('00COTAHIST\n' + ''.join(linhas) + '99COTAHIST\n').encode('latin1'))
    return b.getvalue()

# ------------------------------------------------------------------ parsing
def test_posicoes_e_divisao_por_100():
    D = ch.le_linhas([linha('2026-03-02', 'AAAA3', 12.34, volume=500)])
    x = D.iloc[0]
    assert (x.ticker, x.codbdi, x.especi, x.codisi, x.dismes, x.fatcot) == ('AAAA3', '02', 'ON NM', 'BRAAAAACNOR1', '100', 1)
    assert x.date == pd.Timestamp('2026-03-02') and x.preco_fech == pytest.approx(12.34) and x.volume == 500
    assert x.preabe == pytest.approx(12.22) and x.premax == pytest.approx(12.46) and x.premin == pytest.approx(12.09) and x.voltot == pytest.approx(6170)

def test_fatcot_1000():
    x = ch.le_linhas([linha('2026-03-02', 'AAAA3', 2500.0, fatcot=1000)]).iloc[0]  # cotado por lote de mil
    assert x.fatcot == 1000 and x.preco_fech == pytest.approx(2.5) and x.premax == pytest.approx(2.525)

def test_filtro_exclui_fracionario_opcoes_e_termo():
    D = ch.le_linhas([linha('2026-03-02', 'AAAA3', 10), linha('2026-03-02', 'AAAA3F', 10, codbdi='96', tpmerc='020'), linha('2026-03-02', 'AAAAC100', 1, codbdi='78', tpmerc='070'),
                      linha('2026-03-02', 'AAAAO100', 1, codbdi='82', tpmerc='080'), linha('2026-03-02', 'AAAA3T', 10, codbdi='62', tpmerc='030'), '00HEADER\n', '99TRAILER\n'])
    assert list(D.ticker) == ['AAAA3']

def test_mantem_situacoes_especiais():
    D = ch.le_linhas([linha('2026-03-02', f'T{c}3', 1, codbdi=c) for c in ('05', '06', '07', '08', '09', '11', '12')])
    assert list(D.codbdi) == ['05', '06', '07', '08', '09', '11']  # 12 (fundo imobiliário) fora

def test_emenda_por_codisi():
    D = ch.le_linhas([linha('2026-03-02', 'VELH3', 10), linha('2026-03-03', 'NOVO3', 11), linha('2026-03-03', 'OUTR3', 1, isin='BROUTRACNOR1')])
    g = ch.extrai(D, 'NOVO3')
    assert list(g.ticker) == ['NOVO3', 'NOVO3'] and list(g.preco_fech) == [10, 11]

# ------------------------------------------------------------------ eventos
def _serie(n=120, k=60, fator=10.0, especi='ON EB NM', preco=100.0, semente=1):
    """Passeio aleatório com um evento de `fator` (quantidade) no pregão k."""
    d = pd.bdate_range('2026-01-05', periods=n)
    p = preco * np.exp(np.cumsum(np.random.default_rng(semente).normal(0, 0.02, n))); p[k:] /= fator
    e = ['ON NM'] * n; e[k] = especi
    dm = ['100'] * k + ['101'] * (n - k)
    return pd.DataFrame(dict(ticker='AAAA3', date=d, preco_fech=p, volume=1000.0, especi=e, dismes=dm, fonte='cotahist'))

def _sigma(s):
    lr = np.log(s).diff().dropna()
    return np.std(lr, ddof=1) * np.sqrt(252), lr

@pytest.mark.parametrize('fator,especi', [(10.0, 'ON EB NM'), (0.1, 'ON EG NM')])
def test_desdobramento_nao_gera_retorno_nem_salto_de_sigma(fator, especi):
    g = _serie(fator=fator, especi=especi); sem = _serie(fator=1.0, especi='ON NM'); sem['dismes'] = '100'
    ev = ch.detecta_eventos(g)
    assert [(e['data'], e['fator']) for e in ev] == [(g.date[60], fator)]
    A = ch.ajusta(g, ev)
    sE, lr = _sigma(A.close); sE0, lr0 = _sigma(sem.preco_fech)
    assert lr.abs().max() < 0.10 and sE == pytest.approx(sE0, rel=1e-9)
    assert _sigma(g.preco_fech)[0] > 3 * sE0  # sem o ajuste, σ_E explodiria
    assert A.close.iloc[-1] == g.preco_fech.iloc[-1]  # E usa o preço de tela
    assert np.allclose(A.close * A.volume, g.preco_fech * g.volume)  # volume financeiro preservado
    # e o KMV vê o mesmo σ_E (mesma função da rodada, sem mudança de quantidade)
    s = A.set_index(pd.DatetimeIndex(A.date)).close
    assert nuc.eventos_sigma([1e6, 1e6], [s.index[0], s.index[-1]], np.log(s).diff().dropna(), s, s.index.values, [])[4] == pytest.approx(sE0, rel=1e-9)

def test_bonificacao_usa_fator_do_yahoo_e_sem_ele_fracao_simples():
    g = _serie(fator=1.10, especi='ON EDB NM', semente=3)
    g.loc[60:, 'preco_fech'] = g.preco_fech[59] / 1.10 * g.preco_fech[60:] / g.preco_fech[60]  # dia do evento sem movimento de mercado
    assert [(e['fator'], e['origem']) for e in ch.detecta_eventos(g, [(g.date[60], 1.1022)])] == [(1.1022, 'EDB+yahoo')]
    assert [(e['fator'], e['origem']) for e in ch.detecta_eventos(g)] == [(1.10, 'EDB+preco')]

def test_queda_sem_marcador_nao_e_evento():
    g = _serie(fator=2.0, especi='ON NM'); g['dismes'] = '100'   # -50% sem evento
    assert ch.detecta_eventos(g) == []
    g = _serie(fator=2.0, especi='ON ED NM')                      # queda grande no dia ex-dividendo
    assert ch.detecta_eventos(g) == []

def test_extremo_sem_marcador_perto_de_fracao():
    g = _serie(fator=20.0, especi='ON NM'); g['dismes'] = '100'
    assert [e['fator'] for e in ch.detecta_eventos(g)] == [20.0]

def test_marcador_de_grupamento_nao_vira_bonificacao():
    g = _serie(fator=1.09, especi='ON EGS NM')  # queda de ~8% com marcador de grupamento: não há fator de grupamento possível
    assert [(e['fator'], e['origem']) for e in ch.detecta_eventos(g)] == [(1.0, 'EGS sem fator')]

# ------------------------------------------------------------------ contingência e backfill
HOJE = dt.date(2026, 3, 5)  # quinta; o anual vai até segunda 02/03
def _servidor(diarios):
    """get(url) falso: anuais e os diários informados; o resto é 404."""
    anual = {2025: zipa([linha('2025-12-30', 'AAAA3', 9.0)]), 2026: zipa([linha(d, 'AAAA3', 10.0) for d in pd.bdate_range('2026-01-02', '2026-03-02')])}
    arquivos = {ch.nome_anual(a): b for a, b in anual.items()}
    arquivos.update({ch.nome_diario(d): zipa([linha(d, 'AAAA3', p)]) for d, p in diarios.items()})
    def get(url):
        n = url.split('/')[-1]
        if n not in arquivos: raise urllib.error.HTTPError(url, 404, 'não existe', {}, None)
        return arquivos[n]
    return get

def _yahoo(chamadas):
    def f(tickers, hoje, esperados, esperas):
        chamadas.append(list(tickers))
        d = [x.date() for x in pd.bdate_range('2026-03-02', '2026-03-04')]
        return [pd.DataFrame(dict(ticker=t, date=d, close=[99.0, 10.4, 10.6], adjclose=1.0, volume=7.0)) for t in tickers], []
    return f

def test_dia_sem_arquivo_cai_no_yahoo_e_o_backfill_substitui(tmp_path):
    base, chamadas = str(tmp_path), []
    r1 = ch.Precos(HOJE, _yahoo(chamadas), base=base, get=_servidor({'2026-03-03': 10.1}), log=lambda *a: None)
    out, falhas = r1.baixa_precos(['AAAA3'])
    arq = os.path.join(base, 'data', 'cotahist', 'series', 'AAAA3.parquet')
    S = pd.read_parquet(arq).set_index('date')
    assert falhas == [] and chamadas == [['AAAA3']] and r1.dias_yahoo == {pd.Timestamp('2026-03-04')}
    assert S.fonte['2026-03-04'] == 'yahoo' and S.preco_fech['2026-03-04'] == 10.6
    assert S.fonte['2026-03-03'] == 'cotahist' and S.preco_fech['2026-03-03'] == 10.1
    assert S.preco_fech['2026-03-02'] == 10.0  # dia coberto pelo COTAHIST: o Yahoo (99) não entra
    assert list(out[0].columns) == ['ticker', 'date', 'close', 'adjclose', 'volume'] and out[0].close.iloc[-1] == 10.6 and max(out[0].date) == dt.date(2026, 3, 4)

    r2 = ch.Precos(HOJE + dt.timedelta(days=1), _yahoo(chamadas), base=base, get=_servidor({'2026-03-03': 10.1, '2026-03-04': 10.5, '2026-03-05': 10.7}), log=lambda *a: None)
    r2.baixa_precos(['AAAA3'])
    S = pd.read_parquet(arq).set_index('date')
    assert S.fonte['2026-03-04'] == 'cotahist' and S.preco_fech['2026-03-04'] == 10.5 and set(S.fonte) == {'cotahist'}
    assert len(chamadas) == 1 and r2.dias_yahoo == set() and not S.index.duplicated().any()

def test_linha_cotahist_gravada_nao_e_trocada_por_yahoo(tmp_path):
    base = str(tmp_path); quieto = lambda *a: None
    ch.Precos(HOJE, _yahoo([]), base=base, get=_servidor({'2026-03-03': 10.1, '2026-03-04': 10.5}), log=quieto).baixa_precos(['AAAA3'])
    for f in os.listdir(os.path.join(base, 'data', 'cotahist', 'raw')):
        if f.startswith('COTAHIST_D'): os.remove(os.path.join(base, 'data', 'cotahist', 'raw', f))  # cache perdido e diários fora do ar
    ch.Precos(HOJE, _yahoo([]), base=base, get=_servidor({}), log=quieto).baixa_precos(['AAAA3'])
    S = pd.read_parquet(os.path.join(base, 'data', 'cotahist', 'series', 'AAAA3.parquet')).set_index('date')
    assert S.fonte['2026-03-04'] == 'cotahist' and S.preco_fech['2026-03-04'] == 10.5

# ------------------------------------------------------------------ chave de configuração
def test_fonte_precos(tmp_path, monkeypatch):
    monkeypatch.delenv('KMV_FONTE_PRECOS', raising=False)
    assert precos.fonte_precos() == 'cotahist'      # config.json do repositório: COTAHIST principal, Yahoo de contingência
    assert precos.fonte_precos(str(tmp_path / 'sem_config.json')) == 'yahoo'      # sem config, o padrão do código
    f = tmp_path / 'c.json'; f.write_text('{"fonte_precos": "yahoo"}')
    assert precos.fonte_precos(str(f)) == 'yahoo'
    monkeypatch.setenv('KMV_FONTE_PRECOS', 'bloomberg')
    with pytest.raises(ValueError): precos.fonte_precos()

# ------------------------------------------------------------------ decisões revisadas à mão e classes de ação
def test_evento_manual_prevalece_e_nao_cria_evento():
    g = _serie(fator=1.25, especi='ON EB NM', semente=3)
    ev = ch.detecta_eventos(g); assert ev and ev[0]['fator'] != 1
    m = {g.date[60]: (1.0, 'paga em outra classe'), g.date[10]: (2.0, 'sem evento detectado nesta data')}
    r = ch.aplica_manuais(ev, m)
    assert [(e['data'], e['fator']) for e in r] == [(g.date[60], 1.0)] and r[0]['origem'] == 'manual: paga em outra classe'
    assert ch.ajusta(g, r).close.tolist() == pytest.approx(g.preco_fech.tolist())

def test_arquivo_de_eventos_manuais():
    M = ch.le_manuais()
    assert M['AXIA3'][pd.Timestamp('2025-12-22')][0] == 1 and M['BAZA3'][pd.Timestamp('2026-06-10')][0] == 1

def test_classes_de_acao_e_lote_de_mil_ficam_e_nao_sao_excluidas():
    """AXIA7 (PNC), GOLL54 (PN cotada por lote de mil) e B1003 (ON) são ações, não recibos nem direitos: passam pelo filtro."""
    D = ch.le_linhas([linha('2026-03-02', 'AXIA7', 48, especi='PNC     NM'), linha('2026-03-02', 'GOLL54', 500, especi='PN  *P  N2', fatcot=1000), linha('2026-03-02', 'B1003', 3)])
    assert list(D.ticker) == ['AXIA7', 'GOLL54', 'B1003'] and D.preco_fech.tolist() == pytest.approx([48, 0.5, 3])

# ------------------------------------------------------------------ ponta a ponta: arquivo diário da data-base ausente
def test_ponta_a_ponta_sem_o_diario_da_data_base(tmp_path):
    """Dia 1: sem o arquivo de 04/03, os preços entram pelo Yahoo (fonte='yahoo') e a série ajustada segue contínua. Dia 2: o COTAHIST substitui no backfill."""
    base = str(tmp_path); quieto = lambda *a: None
    nomes = ('AAAA3', 'BBBB4')
    def servidor(dias):
        arqs = {ch.nome_anual(2025): zipa([linha('2025-12-30', t, 10.0) for t in nomes]),
                ch.nome_anual(2026): zipa([linha(d, t, 10.0) for d in pd.bdate_range('2026-01-02', '2026-03-03') for t in nomes])}
        arqs.update({ch.nome_diario(d): zipa([linha(d, t, p) for t in nomes]) for d, p in dias.items()})
        def get(url):
            n = url.split('/')[-1]
            if n not in arqs: raise urllib.error.HTTPError(url, 404, 'não existe', {}, None)
            return arqs[n]
        return get
    def yahoo(tickers, hoje, esperados, esperas):
        return [pd.DataFrame(dict(ticker=t, date=[dt.date(2026, 3, 4)], close=[10.2], adjclose=[10.2], volume=[5.0])) for t in tickers], []
    le = lambda t: pd.read_parquet(os.path.join(base, 'data', 'cotahist', 'series', f'{t}.parquet')).set_index('date')

    r1 = ch.Precos(dt.date(2026, 3, 5), yahoo, base=base, get=servidor({}), log=quieto)
    out, falhas = r1.baixa_precos(list(nomes))
    assert falhas == [] and r1.dias_yahoo == {pd.Timestamp('2026-03-04')}
    for t, o in zip(nomes, out):
        assert le(t).fonte['2026-03-04'] == 'yahoo' and set(le(t).fonte.iloc[:-1]) == {'cotahist'}
        assert max(o.date) == dt.date(2026, 3, 4) and o.close.iloc[-1] == 10.2
    assert set(pd.read_csv(os.path.join(base, 'data', 'cotahist', 'eventos.csv')).columns) == {'ticker', 'data', 'fator', 'razao_preco', 'origem', 'flag'}

    r2 = ch.Precos(dt.date(2026, 3, 6), yahoo, base=base, get=servidor({'2026-03-04': 10.3, '2026-03-05': 10.4}), log=quieto)
    out, falhas = r2.baixa_precos(list(nomes))
    assert falhas == [] and r2.dias_yahoo == set()
    for t, o in zip(nomes, out):
        assert le(t).fonte['2026-03-04'] == 'cotahist' and le(t).preco_fech['2026-03-04'] == 10.3 and set(le(t).fonte) == {'cotahist'}
        assert not le(t).index.duplicated().any() and o.close.iloc[-1] == 10.4

def test_backfill_remove_linha_yahoo_de_quem_nao_negociou(tmp_path):
    """O Yahoo devolve preço no dia para papel sem negócio; quando o arquivo da B3 chega sem esse papel, a linha sai (não fica 'contingência' para sempre)."""
    base = str(tmp_path); quieto = lambda *a: None
    def servidor(diarios):
        sem_bbbb = _servidor(diarios)          # os arquivos só têm AAAA3
        anual = zipa([linha(d, t, 10.0) for d in pd.bdate_range('2026-01-02', '2026-03-02') for t in ('AAAA3', 'BBBB4')])
        return lambda url: anual if url.endswith(ch.nome_anual(2026)) else sem_bbbb(url)
    ch.Precos(HOJE, _yahoo([]), base=base, get=servidor({'2026-03-03': 10.1}), log=quieto).baixa_precos(['AAAA3', 'BBBB4'])
    r = ch.Precos(HOJE + dt.timedelta(days=1), _yahoo([]), base=base, get=servidor({'2026-03-03': 10.1, '2026-03-04': 10.5, '2026-03-05': 10.7}), log=quieto)
    r.baixa_precos(['AAAA3', 'BBBB4'])
    S = pd.read_parquet(os.path.join(base, 'data', 'cotahist', 'series', 'BBBB4.parquet'))
    assert set(S.fonte) == {'cotahist'} and S.date.max() == pd.Timestamp('2026-03-02') and r.dias_yahoo == set()

# ------------------------------------------------------------------ bonificação em outra classe, fator estimado e de-para
def test_bonificacao_paga_em_outra_classe_nao_ajusta_a_classe_que_nao_recebeu():
    dias = pd.bdate_range('2026-03-02', '2026-03-09')
    L = [linha(d, 'AAAA3', 100 if d < dias[3] else 80, especi='ON      NM' if d < dias[3] else 'ON  EB  NM', dismes=100 if d < dias[3] else 101) for d in dias]
    L += [linha(d, 'AAAA4', 79, especi='PN      NM', isin='BRAAAAACNPR1') for d in dias[3:]]   # classe nova estreia no dia ex
    D = ch.le_linhas(L); novas = ch.estreias(D)
    assert novas == {('AAAA', dias[3]): {'AAAA4'}}
    ev = ch.eventos_serie('AAAA3', ch.extrai(D, 'AAAA3', {}).assign(fonte='cotahist'), (), {}, {}, novas)
    assert [(e['data'], e['fator']) for e in ev] == [(dias[3], 1.0)] and 'outra classe' in ev[0]['origem']
    so_on = ch.eventos_serie('AAAA3', ch.extrai(D[D.ticker == 'AAAA3'], 'AAAA3', {}).assign(fonte='cotahist'), (), {}, {}, {})
    assert so_on[0]['fator'] == 1.25   # sem a classe nova, a bonificação é na própria classe

def test_decisoes_revisadas():
    M = ch.le_manuais()
    for t, d in (('CYRE3', '2026-01-02'), ('RENT3', '2025-12-30'), ('TRIS3', '2025-12-29')): assert M[t][pd.Timestamp(d)][0] == 1

def test_fator_estimado_so_quando_vem_do_preco():
    assert all(ch.estimado(o) for o in ('EG+preco', 'EB+preco', 'preco', 'distribuicao+preco'))
    assert not any(ch.estimado(o) for o in ('EG+yahoo', 'yahoo+preco', 'depara', 'manual: x', 'EGS sem fator'))

def test_emenda_pelo_depara_com_e_sem_grupamento():
    dias = pd.bdate_range('2026-03-02', '2026-03-06')
    D = ch.le_linhas([linha(d, 'VELH3', 2, isin='BRVELHACNOR1') for d in dias[:3]] + [linha(d, 'NOVO3', 200, isin='BRNOVOACNOR1') for d in dias[3:]])
    assert len(ch.extrai(D, 'NOVO3', {})) == 2                          # ISIN diferente: o CODISI não emenda
    dp = {'NOVO3': ('VELH3', dias[3], 0.01)}
    g = ch.extrai(D, 'NOVO3', dp).assign(fonte='cotahist')
    assert list(g.ticker) == ['NOVO3'] * 5 and list(g.preco_fech) == [2, 2, 2, 200, 200]
    ev = ch.eventos_serie('NOVO3', g, (), {}, dp, {})
    assert [(e['data'], e['fator'], e['origem']) for e in ev] == [(dias[3], 0.01, 'depara')]
    assert ch.ajusta(g, ev).close.tolist() == pytest.approx([200] * 5)
    assert ch.antecessores(['NOVO3'], {**dp, 'VELH3': ('ANTI3', dias[1], 1.0)}) == {'VELH3', 'ANTI3'}

def test_arquivo_de_depara():
    M = ch.le_depara()
    assert {M[n][0]: n for n in M} == {'FICT3': 'FASA3', 'TRAD3': 'ECOM3', 'ODPV3': 'SAUD3', 'GUAR3': 'RIAA3', 'AZUL53': 'AZUL3'}
    assert M['AZUL3'][2] == pytest.approx(1 / 150000)
