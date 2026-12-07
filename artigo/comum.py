"""Utilitários comuns de figs.py e tabelas.py: data da rodada, caminhos, fonte e estilo das figuras."""
import argparse, glob, json, os, re, sys
import matplotlib; matplotlib.use('Agg')
from matplotlib import font_manager as fm

AQUI = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(AQUI)
HIST = os.path.join(BASE, 'saida', 'historico')
sys.path.insert(0, os.path.join(BASE, 'src'))

def ultima_data(hist=HIST):
    """Data mais recente entre saida/historico/resultado_*.csv (ignora os arquivos ref_*)."""
    ds = sorted(m.group(1) for p in glob.glob(os.path.join(hist, 'resultado_*.csv'))
                if (m := re.search(r'resultado_(\d{4}-\d{2}-\d{2})\.csv$', os.path.basename(p))))
    if not ds: raise SystemExit(f'sem saida/historico/resultado_*.csv em {hist}: rode run_all.py')
    return ds[-1]

def args(extra=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', help='data da rodada (AAAA-MM-DD); padrão: a mais recente em saida/historico')
    ap.add_argument('--hist', default=HIST); ap.add_argument('--out', default=AQUI)
    for a, kw in (extra or []): ap.add_argument(a, **kw)
    a = ap.parse_args(); a.data = a.data or ultima_data(a.hist); return a

def fonte():
    """TeX Gyre Termes, se existir; senão Times New Roman; senão a fonte padrão do Matplotlib."""
    for f in fm.findSystemFonts():
        if 'texgyretermes' in f.lower().replace('-', '').replace('_', ''):
            try: fm.fontManager.addfont(f)
            except Exception: pass
    nomes = {x.name for x in fm.fontManager.ttflist}
    for n in ('TeX Gyre Termes', 'Times New Roman', 'Liberation Serif', 'Nimbus Roman'):
        if n in nomes: return n
    return 'DejaVu Serif'

def rc():
    return {'font.family': fonte(), 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': 0.6, 'xtick.major.width': 0.5,
            'ytick.major.width': 0.5, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'pdf.fonttype': 3}

def carrega_params(hist, data):
    return json.load(open(os.path.join(hist, f'params_{data}.json')))
