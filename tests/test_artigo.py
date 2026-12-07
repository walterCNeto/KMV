"""Testes do bloco A: correção de quantidade (A1) e macros do artigo (A2)."""
import glob, os, re, subprocess, sys, pandas as pd, pytest
BASE = os.path.join(os.path.dirname(__file__), '..'); HIST = os.path.join(BASE, 'saida', 'historico')
pytestmark = pytest.mark.skipif(not glob.glob(os.path.join(HIST, 'resultado_*.csv')), reason='sem histórico')
ESPERADAS = 'GFSA3 SEQL3 MEAL3 FASA3 TCSA3 ENJU3 TFCO4 RNEW4 CTAX3 VVEO3 JFEN3 PMAM3'.split()

def _res():
    f = sorted(f for f in glob.glob(os.path.join(HIST, 'resultado_*.csv')) if not os.path.basename(f).startswith('ref_'))[-1]
    return pd.read_csv(f)

def test_correcao_quantidade_yahoo():
    """Conferência da quantidade: cada divergente fica com decisão registrada; JFEN3 (grupamento confirmado, Yahoo defasado) mantém a CVM."""
    R = _res(); fl = R['flags'].fillna('')
    subst = fl.str.contains('qtd substituída pelo Yahoo', regex=False) | fl.str.contains('evento pós-ITR registrado no Yahoo', regex=False) | fl.str.contains('não refletido na CVM', regex=False)
    assert not R[subst].ticker.str.endswith('11').any()
    dec = fl.str.contains('Yahoo defasado (evento confirmado)', regex=False) | fl.str.contains('qtd divergente sem resolução', regex=False) | subst
    assert set(ESPERADAS) <= set(R.ticker[dec])  # as 12 divergências conhecidas têm decisão
    for t in ('SEQL3', 'ENJU3', 'TCSA3', 'FASA3'):  # splits do Yahoo posteriores ao ITR explicam a divergência (CVM × Π)
        assert 'evento pós-ITR registrado no Yahoo' in R[R.ticker == t].iloc[0]['flags'], t
    assert 'não refletido na CVM (fator 0.300)' in R[R.ticker == 'CTAX3'].iloc[0]['flags']
    assert 'qtd ITR convertida' in R[R.ticker == 'LUPA3'].iloc[0]['flags'] and not R[R.ticker == 'LUPA3'].iloc[0]['flags'].count('Yahoo')
    j = R[R.ticker == 'JFEN3'].iloc[0]
    assert 'Yahoo defasado (evento confirmado)' in j['flags'] and 'qtd substituída' not in j['flags']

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
