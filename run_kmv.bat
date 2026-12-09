@echo off
cd /d "C:\Users\Lenovo\Desktop\Desktop\Mestrado FGV\KMV"
git pull --rebase --autostash >> saida\run.log 2>&1
rem o PDF do artigo (~9 MB) so e gerado as sextas-feiras, para nao inflar o git diariamente
set ARTIGO=
for /f %%d in ('C:\Users\Lenovo\anaconda3\python.exe -c "import datetime; print(datetime.date.today().weekday())"') do if "%%d"=="4" set ARTIGO=--artigo
C:\Users\Lenovo\anaconda3\python.exe run_all.py %ARTIGO% >> saida\run.log 2>&1
if errorlevel 2 goto falha
if errorlevel 1 goto fim
git add saida/historico >> saida\run.log 2>&1
if exist saida\artigo\KMV_B3_artigo.pdf git add saida/artigo/KMV_B3_artigo.pdf >> saida\run.log 2>&1
git commit -m "KMV: rodada automatica" >> saida\run.log 2>&1
goto envia
:falha
git add saida/historico/ultima_falha.txt >> saida\run.log 2>&1
git commit -m "KMV: rodada degradada abortada (nada gravado)" >> saida\run.log 2>&1
:envia
git pull --rebase --autostash >> saida\run.log 2>&1
git push >> saida\run.log 2>&1
:fim
