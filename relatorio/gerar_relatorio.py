"""Gera o relatório semanal: tabelas.py -> figs.py (sem fichas) -> latexmk -xelatex -> saida/relatorio/KMV_B3_relatorio.pdf (sempre o mesmo nome, sobrescrito).
Uso: python relatorio/gerar_relatorio.py [--data AAAA-MM-DD]. Sem xelatex/latexmk, gera só tabelas e figuras e termina com aviso (código 0)."""
import os, shutil, subprocess, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(AQUI)
PDF = os.path.join(BASE, 'saida', 'relatorio', 'KMV_B3_relatorio.pdf')
extra = sys.argv[1:]
env = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}

for s in ('tabelas.py', 'figs.py'):
    subprocess.run([sys.executable, os.path.join(AQUI, s), *extra], cwd=AQUI, check=True, env=env)

if not (shutil.which('xelatex') and shutil.which('latexmk')):
    print('AVISO: xelatex/latexmk não encontrado; o PDF não foi gerado (tabelas e figuras estão em relatorio/tex e relatorio/fig). '
          'Instale o MiKTeX: https://miktex.org')
    sys.exit(0)
r = subprocess.run(['latexmk', '-xelatex', '-interaction=nonstopmode', '-halt-on-error', '-file-line-error', 'relatorio.tex'], cwd=AQUI, env=env,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
if r.returncode != 0:
    print(r.stdout[-4000:]); print('AVISO: a compilação LaTeX falhou (ver relatorio/relatorio.log); o PDF anterior foi mantido.'); sys.exit(0)
os.makedirs(os.path.dirname(PDF), exist_ok=True)
shutil.copyfile(os.path.join(AQUI, 'relatorio.pdf'), PDF)
print('PDF:', PDF, f'({os.path.getsize(PDF) / 1e6:.1f} MB)')
