"""Testes do bloco A: correção de quantidade (A1) e macros do artigo (A2)."""
import glob, math, os, re, subprocess, sys, pandas as pd, pytest
BASE = os.path.join(os.path.dirname(__file__), '..'); HIST = os.path.join(BASE, 'saida', 'historico')
pytestmark = pytest.mark.skipif(not glob.glob(os.path.join(HIST, 'resultado_*.csv')), reason='sem histórico')
ESPERADAS = 'GFSA3 SEQL3 MEAL3 FASA3 TCSA3 ENJU3 TFCO4 RNEW4 CTAX3 VVEO3 JFEN3 PMAM3'.split()

def _res():
    f = sorted(f for f in glob.glob(os.path.join(HIST, 'resultado_*.csv')) if not os.path.basename(f).startswith('ref_'))[-1]
    return pd.read_csv(f)

def test_correcao_quantidade_yahoo():
    """Quantidade por consenso entre fontes (CVM, Yahoo, Fundamentus): dez tickers ficam com Yahoo/Fundamentus, JFEN3 e RNEW4 com a CVM."""
    R = _res().set_index('ticker'); FL = 'qtd por consenso (fontes)'
    for t in 'GFSA3 VVEO3 MEAL3 TFCO4 PMAM3 FASA3 SEQL3 CTAX3 TCSA3 ENJU3'.split():
        r = R.loc[t]; assert FL in r['flags'], t
        assert r['decisao_qtd'] == 'yahoo_consenso_fundamentus', t
        assert abs(math.log(r['shares_yahoo'] / r['fund_nro_acoes'])) < math.log(1.2), t  # quantidade do Yahoo/Fundamentus
    for t in ('JFEN3', 'RNEW4'):
        r = R.loc[t]; assert FL in r['flags'], t
        assert r['decisao_qtd'] == 'consenso_cvm_fundamentus', t
        assert abs(math.log(r['qtd_cvm'] / r['fund_nro_acoes'])) < math.log(1.2), t  # quantidade da CVM
    assert not R.loc[R['flags'].fillna('').str.contains(FL, regex=False)].index.str.endswith('11').any()

def test_macros_so_letras_sem_colisao(tmp_path):
    r = subprocess.run([sys.executable, os.path.join(BASE, 'artigo', 'tabelas.py'), '--out', str(tmp_path)], capture_output=True, text=True, encoding='utf-8')
    assert r.returncode == 0, r.stderr[-2000:]
    nomes = re.findall(r'\\newcommand\{\\(\w+)\}', open(tmp_path / 'tex' / 'stats.tex', encoding='utf-8').read())
    assert nomes and len(nomes) == len(set(nomes)) and all(re.fullmatch(r'[A-Za-z]+', n) for n in nomes)
    tx = open(os.path.join(BASE, 'artigo', 'artigo.tex'), encoding='utf-8').read()
    usados = set(re.findall(r'\\(st[A-Z][A-Za-z]*)', tx)); assert usados <= set(nomes), usados - set(nomes)


def test_pds_em_percentual(tmp_path):
    """Macros e tabelas de PD saem em % pt-BR (virgula, barra+%); DD continua com 3 casas."""
    B = chr(92); PC = B + '%'
    r = subprocess.run([sys.executable, os.path.join(BASE, 'artigo', 'tabelas.py'), '--out', str(tmp_path)], capture_output=True, text=True, encoding='utf-8')
    assert r.returncode == 0, r.stderr[-2000:]
    st = open(tmp_path / 'tex' / 'stats.tex', encoding='utf-8').read()
    for m in ('MedPdRn', 'MediaPdRn', 'MedRnConh', 'MedRnDemais', 'LimPdZero', 'LimPdMeio'):
        assert re.search(re.escape(B + 'newcommand{' + B + 'st' + m + '}') + r'\{.*\{,\}\d\d' + re.escape(PC) + r'\}$', st, re.M), m
    assert '0{,}05' + PC in st and '50{,}00' + PC in st
    cab = open(tmp_path / 'tex' / 'tab_top30.tex', encoding='utf-8').read()
    assert 'PD$_{RN}$ (' + PC + ')' in cab and 'PD$_{RW}$ (' + PC + ')' in cab
    linha = [l for l in cab.splitlines() if l.startswith('1 &')][0]
    assert linha.count(PC) == 2
    assert re.search(r'\{,\}\d\d' + re.escape(PC), open(tmp_path / 'tex' / 'fichas.tex', encoding='utf-8').read())
