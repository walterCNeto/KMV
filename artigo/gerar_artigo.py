"""Gera o artigo: tabelas.py -> figs.py -> latexmk -xelatex -> saida/artigo/KMV_B3_artigo.pdf (sempre o mesmo nome, sobrescrito).
Uso: python artigo/gerar_artigo.py [--data AAAA-MM-DD]. Sem xelatex/latexmk, gera só tabelas e figuras e termina com aviso (código 0)."""
import os, shutil, subprocess, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(AQUI)
PDF = os.path.join(BASE, 'saida', 'artigo', 'KMV_B3_artigo.pdf')
extra = sys.argv[1:]
env = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}

for s in ('tabelas.py', 'figs.py'):
    subprocess.run([sys.executable, os.path.join(AQUI, s), *extra], cwd=AQUI, check=True, env=env)

if not (shutil.which('xelatex') and shutil.which('latexmk')):
    print('AVISO: xelatex/latexmk não encontrado; o PDF não foi gerado (tabelas e figuras estão em artigo/tex e artigo/fig). '
          'Instale o MiKTeX: https://miktex.org')
    sys.exit(0)
r = subprocess.run(['latexmk', '-xelatex', '-interaction=nonstopmode', '-halt-on-error', '-file-line-error', 'artigo.tex'], cwd=AQUI, env=env,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
if r.returncode != 0:
    print(r.stdout[-4000:]); print('AVISO: a compilação LaTeX falhou (ver artigo/artigo.log); o PDF anterior foi mantido.'); sys.exit(0)
os.makedirs(os.path.dirname(PDF), exist_ok=True)
shutil.copyfile(os.path.join(AQUI, 'artigo.pdf'), PDF)
print('PDF:', PDF, f'({os.path.getsize(PDF) / 1e6:.1f} MB)')
