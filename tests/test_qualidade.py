"""Proteção contra rodada degradada: funções de src/qualidade.py, aviso do app e simulação ponta a ponta (50% dos tickers sem preço -> código 2, saida/historico intacto)."""
import datetime as dt, hashlib, os, subprocess, sys, urllib.request
import pandas as pd, pytest
BASE = os.path.join(os.path.dirname(__file__), '..'); HIST = os.path.join(BASE, 'saida', 'historico')
sys.path.insert(0, os.path.join(BASE, 'src'))
import qualidade as q

def test_cobertura_e_motivos():
    assert q.cobertura_precos(['A', 'B', 'C', 'D'], {'A', 'B'}) == 0.5 and q.cobertura_precos([], set()) == 1.0
    assert q.razao_empresas(['1', '2', '3', '4'], ['1', '2', '3', '9']) == 0.75 and q.razao_empresas([], ['1']) == 1.0
    assert q.motivos_precos(0.95, 0.99, 0.9, 0.95) == [] and len(q.motivos_precos(0.5, 0.5, 0.9, 0.95)) == 2

def test_avalia_resultado_consenso_ausente():
    R = pd.DataFrame(dict(status=['analisada'] * 10 + ['excluída'], shares_yahoo=[1.0] * 6 + [None] * 4 + [None], fund_nro_acoes=[1.0] * 10 + [None]))
    m, razao, qtd = q.avalia_resultado(R, 10, 0.95, 0.9)
    assert razao == 1.0 and qtd == 0.6 and len(m) == 1 and 'consenso' in m[0]
    assert q.avalia_resultado(R, 20, 0.95, 0.5)[0][0].startswith('empresas analisadas ou com EDF congelada 10')

def test_registra_falha_e_le_falha(tmp_path):
    (tmp_path / 'saida').mkdir()
    q.registra_falha(str(tmp_path), ['cobertura baixa', 'outro'], '2026-12-08', dt.datetime(2026, 12, 9, 9, 30))
    assert q.le_falha(str(tmp_path / 'saida' / 'historico')) == (dt.datetime(2026, 12, 9, 9, 30), '2026-12-08', ['cobertura baixa', 'outro'])
    assert 'RODADA DEGRADADA' in (tmp_path / 'saida' / 'run.log').read_text(encoding='utf-8')
    assert q.le_falha(str(tmp_path)) is None

def test_bat_so_commita_com_codigo_zero():
    t = open(os.path.join(BASE, 'run_kmv.bat'), encoding='utf-8').read().splitlines()
    i_py = next(i for i, l in enumerate(t) if 'run_all.py' in l and 'python.exe' in l)
    assert t[i_py + 1 + next(j for j, l in enumerate(t[i_py + 1:]) if l.startswith('if errorlevel 1 goto fim'))].startswith('if errorlevel 1 goto fim')
    assert next(i for i, l in enumerate(t) if l.startswith('if errorlevel 1 goto fim')) < next(i for i, l in enumerate(t) if l.startswith('git add'))
    assert ':fim' in t and t[0].lower() == '@echo off' and 'git pull --rebase' in t[2]

def _hashes():
    return {f: hashlib.md5(open(os.path.join(HIST, f), 'rb').read()).hexdigest() for f in sorted(os.listdir(HIST)) if f != 'ultima_falha.txt'}

@pytest.mark.skipif(os.environ.get('KMV_TESTE_LENTO') != '1', reason='teste lento (roda o pipeline inteiro): defina KMV_TESTE_LENTO=1')
def test_simulacao_50_por_cento_sem_preco_aborta_sem_gravar():
    try: urllib.request.urlopen('https://dados.cvm.gov.br', timeout=10)
    except Exception: pytest.skip('sem rede')
    antes = _hashes(); falha0 = os.path.exists(os.path.join(HIST, 'ultima_falha.txt')); log = os.path.join(BASE, 'saida', 'run.log')
    log0 = open(log, 'rb').read() if os.path.exists(log) else None
    r = subprocess.run([sys.executable, os.path.join(BASE, 'run_all.py')], cwd=BASE, capture_output=True, text=True, encoding='utf-8', errors='replace',
                       env={**os.environ, 'KMV_SIMULA_SEM_PRECO': '0.5', 'KMV_ESPERA_REPETICAO': '0', 'PYTHONIOENCODING': 'utf-8'}, timeout=1500)
    try:
        assert r.returncode == 2, r.stdout[-2000:] + r.stderr[-2000:]
        assert _hashes() == antes  # nenhum arquivo do histórico mudou (nem surgiu)
        txt = open(os.path.join(HIST, 'ultima_falha.txt'), encoding='utf-8').read()
        assert 'cobertura de preços' in txt and 'RODADA DEGRADADA' in open(log, encoding='utf-8', errors='replace').read()
    finally:
        if not falha0 and os.path.exists(os.path.join(HIST, 'ultima_falha.txt')): os.remove(os.path.join(HIST, 'ultima_falha.txt'))
        if log0 is not None: open(log, 'wb').write(log0)
