"""Testes do bloco A: correção de quantidade (A1) e macros do relatório semanal (A2)."""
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
    r = subprocess.run([sys.executable, os.path.join(BASE, 'relatorio', 'tabelas.py'), '--out', str(tmp_path)], capture_output=True, text=True, encoding='utf-8')
    assert r.returncode == 0, r.stderr[-2000:]
    nomes = re.findall(r'\\newcommand\{\\(\w+)\}', open(tmp_path / 'tex' / 'stats.tex', encoding='utf-8').read())
    assert nomes and len(nomes) == len(set(nomes)) and all(re.fullmatch(r'[A-Za-z]+', n) for n in nomes)
    tx = open(os.path.join(BASE, 'relatorio', 'relatorio.tex'), encoding='utf-8').read()
    usados = set(re.findall(r'\\(st[A-Z][A-Za-z]*)', tx)); assert usados <= set(nomes), usados - set(nomes)


def test_pds_em_percentual(tmp_path):
    """Macros e tabelas de PD saem em % pt-BR (virgula, barra+%); DD continua com 3 casas."""
    B = chr(92); PC = B + '%'
    r = subprocess.run([sys.executable, os.path.join(BASE, 'relatorio', 'tabelas.py'), '--out', str(tmp_path)], capture_output=True, text=True, encoding='utf-8')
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


NOVAS_TABELAS = ('tab_cons_pu', 'tab_backtest_metodos', 'tab_degraus', 'tab_bt_intragrupo', 'tab_distribuicao', 'tab_bt_hierarquia', 'tab_exemplo_cri', 'tab_pla')
NOVAS_MACROS = ('ApAlfa', 'ApBeta', 'ApLgdQuiro', 'ApLiqDI', 'ApConsMed', 'ApBtCMed', 'ApMinDias', 'ApMinVol', 'ApNAtivoBaixo', 'ApNAtivoBase', 'ApNAtivoAlto', 'ApIntraCRI', 'ApBiIntraIs', 'ApPuMin',
                'ApMinCelula', 'ApNCelValida', 'ApNSeis', 'ApNMarcaveis', 'ApNNivelUm', 'ApNNivelDois', 'ApNNivelTres', 'ApHierMedTr', 'ApHierMedIs', 'ApPlaSpear', 'ApPlaKs', 'ApPlaDias', 'ApNBTresCriCra',
                'ApFigTickerUm', 'ApExPapel')


def _gera(tmp_path):
    r = subprocess.run([sys.executable, os.path.join(BASE, 'relatorio', 'tabelas.py'), '--out', str(tmp_path)], capture_output=True, text=True, encoding='utf-8')
    assert r.returncode == 0, r.stderr[-2000:]
    return open(tmp_path / 'tex' / 'stats.tex', encoding='utf-8').read()


@pytest.mark.skipif(not glob.glob(os.path.join(HIST, 'marcacao_*.csv')), reason='sem saídas da aplicação')
def test_aplicacao_macros_e_tabelas(tmp_path):
    """Seção de aplicação: macros \\stAp..., oito tabelas novas, soma dos níveis igual ao total e números com três casas (vírgula protegida)."""
    st = _gera(tmp_path)
    nomes = dict(re.findall(r'\\newcommand\{\\st(\w+)\}\{(.*)\}$', st, re.M))
    for m in NOVAS_MACROS: assert m in nomes, m
    for t in NOVAS_TABELAS:
        f = tmp_path / 'tex' / f'{t}.tex'; assert f.exists() and f.stat().st_size > 100, t
    assert int(nomes['ApNNivelUm']) + int(nomes['ApNNivelDois']) + int(nomes['ApNNivelTres']) + int(nomes['ApNSemMarc']) == int(nomes['ApNMarcaveis'])
    for m in ('ApAlfa', 'ApBeta', 'ApLiqDI', 'ApHierMedTr', 'ApPlaSpear', 'ApBtCMed'): assert re.fullmatch(r'(\\ensuremath\{-\})?\d+\{,\}\d{3}', nomes[m]), (m, nomes[m])
    assert int(nomes['ApNAtivoBaixo']) >= int(nomes['ApNAtivoBase']) >= int(nomes['ApNAtivoAlto'])   # volume mínimo maior, menos papéis no nível 1
    d = open(tmp_path / 'tex' / 'tab_distribuicao.tex', encoding='utf-8').read(); assert 'Total' in d and '(6g)' in d and '(D)' in d


RL_TABELAS = ('tab_rl_graus', 'tab_rl_setores', 'tab_rl_top20', 'tab_rl_pioras', 'tab_rl_melhoras', 'tab_rl_eventos', 'tab_rl_curvas', 'tab_rl_default', 'tab_rl_alerta', 'tab_rl_desvios', 'tab_rl_fontes', 'tab_rl_coleta')
RL_MACROS = ('RlFraseRef', 'RlNComp', 'RlNPioraram', 'RlNMelhoraram', 'RlPiorUm', 'RlPiorUmTk', 'RlMelhorUm', 'RlMedPdRw', 'RlMedEdf', 'RlNGrauAlto', 'RlMaiorDesvio', 'RlNFontes', 'RlNContingencia')


@pytest.mark.skipif(not glob.glob(os.path.join(HIST, 'marcacao_*.csv')), reason='sem saídas da aplicação')
def test_relatorio_macros_e_tabelas(tmp_path):
    """Macros \\stRl... e tabelas do relatório existem, e nenhuma tabela passa de 25 linhas de dados."""
    st = _gera(tmp_path)
    nomes = set(re.findall(r'\\newcommand\{\\st(\w+)\}', st))
    for m in RL_MACROS: assert m in nomes, m
    for t in RL_TABELAS:
        f = tmp_path / 'tex' / f'{t}.tex'; assert f.exists() and f.stat().st_size > 100, t
    for f in (tmp_path / 'tex').glob('tab_*.tex'):
        linhas = [l for l in f.read_text(encoding='utf-8').splitlines() if l.rstrip().endswith('\\\\') and not l.startswith(('\\toprule', '\\midrule'))]
        if f.stem.startswith('tab_rl_') or f.stem in ('tab_distribuicao', 'tab_pla', 'tab_cons_pu'): assert len(linhas) <= 26, (f.name, len(linhas))


def test_relatorio_estilo_e_referencias():
    """O texto cita só obras da bibliografia e todas as da bibliografia, não tem 'calibração', não digita decimais nem usa dois-pontos ligando orações; o PDF, se existir, tem menos de 40 páginas."""
    tx = open(os.path.join(BASE, 'relatorio', 'relatorio.tex'), encoding='utf-8').read()
    itens = set(re.findall(r'\\bibitem\[[^\]]*\]\{(\w+)\}', tx)); corpo = tx.split(r'\begin{thebibliography}')[0]
    citados = {k.strip() for c in re.findall(r'\\cite[pt]?\*?(?:\[[^\]]*\])*\{([^}]*)\}', corpo) for k in c.split(',')}
    assert citados <= itens, citados - itens
    assert itens <= citados, itens - citados
    assert 'calibração' not in tx.lower()
    assert tx.count(r'\section{') >= 5 and r'\section{Sumário executivo}' in tx and r'\section{Fundamentos teóricos}' in tx
    prosa = re.sub(r'\\(?:begin|end)\{equation\}.*?\\end\{equation\}|\$[^$]*\$|\\(?:input|includegraphics|label|ref|eqref|cite[pt]?|caption|st\w+)(?:\[[^\]]*\])?\{[^}]*\}', ' ', corpo, flags=re.S)
    prosa = prosa.split(r'\begin{document}')[1]
    assert not re.findall(r'(?<![\w.])\d+[,.]\d+', prosa), re.findall(r'(?<![\w.])\d+[,.]\d+', prosa)
    assert ':' not in re.sub(r'\\section\{[^}]*\}', ' ', prosa), 'dois-pontos ligando orações'
    assert not re.search(r'(?:^|[.!?]\s+)(Mas|Porém|Contudo|Todavia|Entretanto)\b', prosa)
    pdf = os.path.join(BASE, 'saida', 'relatorio', 'KMV_B3_relatorio.pdf')
    if os.path.exists(pdf):
        import shutil
        if shutil.which('pdfinfo'):
            n = int(re.search(r'Pages:\s+(\d+)', subprocess.run(['pdfinfo', pdf], capture_output=True, text=True).stdout).group(1)); assert 0 < n < 40, n
