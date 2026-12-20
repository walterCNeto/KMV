@echo off
cd /d "C:\Users\Lenovo\Desktop\Desktop\Mestrado FGV\KMV"
git pull --rebase --autostash >> saida\run.log 2>&1
rem o PDF do relatorio semanal so e gerado as sextas-feiras, para nao inflar o git diariamente
set RELATORIO=
for /f %%d in ('C:\Users\Lenovo\anaconda3\envs\capitalrm\python.exe -c "import datetime; print(datetime.date.today().weekday())"') do if "%%d"=="4" set RELATORIO=--relatorio
C:\Users\Lenovo\anaconda3\envs\capitalrm\python.exe run_all.py %RELATORIO% >> saida\run.log 2>&1
if errorlevel 2 goto falha
if errorlevel 1 goto fim
rem observacoes mensais do painel (persistencia do SICR); se falhar, a rodada segue e o log registra
C:\Users\Lenovo\anaconda3\envs\capitalrm\python.exe run_aplicacoes.py >> saida\run.log 2>&1
if errorlevel 1 echo %date% %time% AVISO: run_aplicacoes.py falhou; marcacao, laudo e instrumentos nao atualizados >> saida\run.log
git add src/aplicacoes/calibragem_spread.json src/aplicacoes/tolerancias_marcacao.csv >> saida\run.log 2>&1
C:\Users\Lenovo\anaconda3\envs\capitalrm\python.exe src\provisao\painel_mensal.py >> saida\run.log 2>&1
if errorlevel 1 echo %date% %time% AVISO: painel_mensal.py falhou; a rodada segue sem atualizar kmv_mensal.parquet >> saida\run.log
git add saida/historico >> saida\run.log 2>&1
rem eventos e tabelas do COTAHIST: DESATIVADO ate a validacao da troca de fonte (tools\compara_fontes_precos.py). Para ativar, tire o "rem " das duas linhas abaixo;
rem o git add so roda com fonte_precos == "cotahist" (src\precos\config.json ou KMV_FONTE_PRECOS)
rem C:\Users\Lenovo\anaconda3\envs\capitalrm\python.exe -c "import sys; sys.path.insert(0,'src'); import precos; sys.exit(precos.fonte_precos()!='cotahist')" >> saida\run.log 2>&1
rem if not errorlevel 1 git add data/cotahist/eventos.csv src/precos/eventos_manuais.csv src/precos/depara_tickers.csv src/precos/config.json >> saida\run.log 2>&1
rem candidata de recalibragem na primeira rodada apos 15/01, 15/04, 15/07 e 15/10 (so gera; promover e manual); falha nao interrompe a rodada
C:\Users\Lenovo\anaconda3\envs\capitalrm\python.exe src\recalibragem.py candidata --se-devida >> saida\run.log 2>&1
if errorlevel 1 echo %date% %time% AVISO: recalibragem.py falhou; a rodada segue sem candidata nova >> saida\run.log
if exist saida\recalibragem git add saida/recalibragem >> saida\run.log 2>&1
if exist saida\historico\kmv_mensal.parquet git add saida/historico/kmv_mensal.parquet >> saida\run.log 2>&1
if exist saida\relatorio\KMV_B3_relatorio.pdf git add saida/relatorio/KMV_B3_relatorio.pdf >> saida\run.log 2>&1
git commit -m "KMV: rodada automatica" >> saida\run.log 2>&1
goto envia
:falha
git add saida/historico/ultima_falha.txt >> saida\run.log 2>&1
git commit -m "KMV: rodada degradada abortada (nada gravado)" >> saida\run.log 2>&1
:envia
git pull --rebase --autostash >> saida\run.log 2>&1
git push >> saida\run.log 2>&1
:fim
