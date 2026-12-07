"""Pipeline completo Merton/KMV B3. Uso (na pasta do repo):
    pip install -r requirements.txt
    python run_all.py
Gera saida/KMV_B3_<data>.xlsx"""
import datetime as dt, io, json, os, subprocess, sys, urllib.request, zipfile
import pandas as pd, yfinance as yf

BASE = os.path.dirname(os.path.abspath(__file__))
RAW, WORK, OUT = (os.path.join(BASE, d) for d in ('raw', 'work', 'saida'))
for d in (RAW, WORK, OUT): os.makedirs(d, exist_ok=True)
CVM = 'https://dados.cvm.gov.br/dados/CIA_ABERTA'
hoje = dt.date.today(); ano = hoje.year

def get(url):
    with urllib.request.urlopen(url, timeout=120) as r: return r.read()

def baixa_zip(rel, nome):
    dest = os.path.join(RAW, nome)
    if not os.path.isdir(dest):
        print('baixando', rel); zipfile.ZipFile(io.BytesIO(get(f'{CVM}/{rel}'))).extractall(dest)

# 1) CVM: FCA (ano e ano-1), ITR do ano, DFP do ano-1, cadastro
baixa_zip(f'DOC/FCA/DADOS/fca_cia_aberta_{ano}.zip', f'fca_cia_aberta_{ano}')
baixa_zip(f'DOC/FCA/DADOS/fca_cia_aberta_{ano-1}.zip', f'fca_cia_aberta_{ano-1}')
baixa_zip(f'DOC/ITR/DADOS/itr_cia_aberta_{ano}.zip', f'itr_cia_aberta_{ano}')
baixa_zip(f'DOC/DFP/DADOS/dfp_cia_aberta_{ano-1}.zip', f'dfp_cia_aberta_{ano-1}')
cad = os.path.join(RAW, 'cad_cia_aberta.csv')
if not os.path.exists(cad): open(cad, 'wb').write(get(f'{CVM}/CAD/DADOS/cad_cia_aberta.csv'))
subprocess.run([sys.executable, os.path.join(BASE, 'src', 'build_cvm.py'), RAW, WORK, str(ano)], check=True)

# 2) CDI anualizado (SGS 4389), último valor
cdi = json.loads(get('https://api.bcb.gov.br/dados/serie/bcdata.sgs.4389/dados/ultimos/1?formato=json'))[0]
print('CDI', cdi)

# 3) Preços yfinance (até D-1)
tick = sorted(pd.read_csv(os.path.join(WORK, 'tickers.csv')).ticker)
L = []
for i in range(0, len(tick), 50):
    lote = [x + '.SA' for x in tick[i:i + 50]]
    d = yf.download(lote, start=hoje - dt.timedelta(days=430), end=hoje, auto_adjust=False,
                    group_by='ticker', progress=False, threads=True)
    for x in lote:
        if x not in d.columns.get_level_values(0): continue
        q = d[x].dropna(subset=['Close']).reset_index()
        if q.empty: continue
        L.append(pd.DataFrame(dict(ticker=x[:-3], date=q['Date'].dt.date, close=q['Close'],
                                   adjclose=q['Adj Close'], volume=q['Volume'])))
    print(f'preços {min(i + 50, len(tick))}/{len(tick)}')
precos = os.path.join(WORK, 'precos.csv'); pd.concat(L).to_csv(precos, index=False)

# 4) Modelo + planilha
subprocess.run([sys.executable, os.path.join(BASE, 'src', 'kmv.py'), WORK, precos, cdi['valor']], check=True)
subprocess.run([sys.executable, os.path.join(BASE, 'src', 'relatorio.py'), WORK, OUT, cdi['valor'], cdi['data']], check=True)
