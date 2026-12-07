@echo off
cd /d "C:\Users\Lenovo\Desktop\Desktop\Mestrado FGV\KMV"
C:\Users\Lenovo\anaconda3\python.exe run_all.py >> saida\run.log 2>&1
git add saida/historico
git commit -m "KMV: rodada automatica" >> saida\run.log 2>&1
git push >> saida\run.log 2>&1
