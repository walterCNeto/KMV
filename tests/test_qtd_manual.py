"""Override manual da quantidade (src/qtd_manual.csv): prioridade sobre qualquer decisão. Roda kmv.py numa cópia de src/ e work/."""
import glob, json, os, shutil, subprocess, sys, pandas as pd, pytest
BASE = os.path.join(os.path.dirname(__file__), '..')
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(BASE, 'work', 'precos.csv')), reason='sem work/: rode run_all.py')

def test_override_manual(tmp_path):
    assert open(os.path.join(BASE, 'src', 'qtd_manual.csv'), encoding='utf-8').readline().strip() == 'ticker,qtd_on,qtd_pn,data_ref,fonte,observacao'
    src, w = tmp_path / 'src', tmp_path / 'work'
    shutil.copytree(os.path.join(BASE, 'src'), src, ignore=shutil.ignore_patterns('__pycache__')); shutil.copytree(os.path.join(BASE, 'work'), w)
    with open(src / 'qtd_manual.csv', 'a', encoding='utf-8') as f: f.write('GFSA3,100000000,50000000,2026-09-30,RI teste,\n')
    h = sorted(glob.glob(os.path.join(BASE, 'saida', 'historico', 'params_*.json')))[-1]
    cdi = json.load(open(h))['cdi_pct']
    r = subprocess.run([sys.executable, str(src / 'kmv.py'), str(w), str(w / 'precos.csv'), str(cdi), str(w / 'ibov.csv'), '0.05'], capture_output=True, text=True, encoding='utf-8', errors='replace',
                       env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    assert r.returncode == 0, r.stderr[-1500:]
    x = pd.read_csv(w / 'resultado.csv').set_index('ticker').loc['GFSA3']
    assert x['decisao_qtd'] == 'manual' and 'qtd manual (RI teste)' in x['flags'] and 'sem resolução' not in x['flags']
    assert x['qt_on'] == 1e8 and x['qt_pn'] == 5e7
