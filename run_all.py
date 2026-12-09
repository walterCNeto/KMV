"""Pipeline completo Merton/KMV B3. Uso (na pasta do repo):
    pip install -r requirements.txt
    python run_all.py [--artigo]
Gera saida/KMV_B3_<data>.xlsx; com --artigo, também o PDF saida/artigo/KMV_B3_artigo.pdf (artigo/gerar_artigo.py)."""
import datetime as dt, glob, io, json, os, subprocess, sys, time, urllib.request, zipfile
import pandas as pd, yfinance as yf

os.environ.setdefault('PYTHONIOENCODING', 'utf-8')  # saída UTF-8 também em subprocessos
BASE = os.path.dirname(os.path.abspath(__file__))
RAW, WORK, OUT = (os.path.join(BASE, d) for d in ('raw', 'work', 'saida'))
for d in (RAW, WORK, OUT): os.makedirs(d, exist_ok=True)
CVM = 'https://dados.cvm.gov.br/dados/CIA_ABERTA'
hoje = dt.date.today(); ano = hoje.year
ESPERAS = (5, 15, 45)  # espera (s) antes de cada nova tentativa de um lote do Yahoo
MAX_DEFASAGEM = 5  # pregões: idade máxima do último preço do histórico usado como reserva
PREMIO = 0.05  # prêmio de risco de mercado (CAPM) sobre o CDI; μ = CDI + β_V × PREMIO

def get(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'kmv-pipeline', 'Cache-Control': 'no-cache'})
    with urllib.request.urlopen(req, timeout=120) as r: return r.read()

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
_ini = (hoje - dt.timedelta(days=20)).strftime('%d/%m/%Y')  # janela de datas (o endpoint /ultimos/1 às vezes responde 304)
cdi = json.loads(get(f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.4389/dados?formato=json&dataInicial={_ini}&dataFinal={hoje.strftime('%d/%m/%Y')}"))[-1]
print('CDI', cdi)

# 3) Preços yfinance (até D-1)
tkdf = pd.read_csv(os.path.join(WORK, 'tickers.csv'), dtype={'ticker': str})
tick = sorted(tkdf.ticker)
HIST = os.path.join(OUT, 'historico'); os.makedirs(HIST, exist_ok=True)

sys.path.insert(0, os.path.join(BASE, 'src'))
import precos_yahoo as py
HP = py.historico_precos(HIST)
# tickers que deveriam ter cotação: negociados nas últimas 2 semanas segundo o histórico (só para estes vale esperar e tentar de novo)
ESPERADOS = {t for t, g in HP.items() if pd.Timestamp(max(g.date)).date() >= hoje - dt.timedelta(days=14)}
baixa_precos = lambda tickers, esperas=ESPERAS: py.baixa_precos(tickers, hoje, ESPERADOS, esperas)

L, sem_preco = baixa_precos(tick)

# 3a) Reserva pelo histórico: ticker sem preço após as tentativas usa o histórico se o último pregão tiver <= MAX_DEFASAGEM pregões de defasagem
L2, recuperados = py.recupera_historico(sem_preco, L, HP, MAX_DEFASAGEM); L += L2
print(f'tickers sem preço no download: {len(sem_preco)}; recuperados pelo histórico: {len(recuperados)}', recuperados)
pd.DataFrame(dict(ticker=recuperados)).to_csv(os.path.join(WORK, 'precos_historico.csv'), index=False)  # lido por kmv.py (flag)

# 3b) Tickers desatualizados: sem preço -> mesma raiz com sufixos 3,4,5,6,11 (>= 20 pregões nos últimos 60 dias)
#     e mapa manual (src/ticker_map.csv). A classe (ON/PN/UNIT) vem do sufixo.
CLASSE = {'3': 'ON', '4': 'PN', '5': 'PN', '6': 'PN', '11': 'UNIT'}
P0 = pd.concat(L); com_preco = set(P0.ticker)  # (tickers recuperados pelo histórico já têm preço aqui)
faltam = [t for t in tick if t not in com_preco]
conhecidos = set(tick)
cand = {t: [t[:4] + sfx for sfx in CLASSE if t[:4] + sfx not in conhecidos] for t in faltam}
manual = pd.read_csv(os.path.join(BASE, 'src', 'ticker_map.csv'), dtype=str).dropna(subset=['antigo', 'novo'])
manual = {a.strip().upper(): n.strip().upper() for a, n in zip(manual.antigo, manual.novo)}
extra = sorted({c for v in cand.values() for c in v} | set(manual.values()))
_n = baixa_precos(extra, esperas=())[0] if extra else []  # palpites de ticker: sem espera/repetição
Pn = pd.concat(_n) if _n else pd.DataFrame(columns=P0.columns)
corte = hoje - dt.timedelta(days=60)
n60 = Pn[Pn.date >= corte].groupby('ticker').size().to_dict() if len(Pn) else {}
remap = []
for antigo in faltam:
    for novo in cand[antigo]:
        if n60.get(novo, 0) >= 20 and novo not in {r['novo'] for r in remap}:
            remap.append(dict(antigo=antigo, novo=novo, origem='auto', pregoes_60d=n60[novo], observacao=''))
    if antigo in manual and manual[antigo] in set(Pn.ticker) | com_preco and manual[antigo] not in {r['novo'] for r in remap}:
        remap.append(dict(antigo=antigo, novo=manual[antigo], origem='manual', pregoes_60d=n60.get(manual[antigo], 0), observacao=''))
RM = pd.DataFrame(remap, columns=['antigo', 'novo', 'origem', 'pregoes_60d', 'observacao'])
RM.to_csv(os.path.join(WORK, 'ticker_map_auto.csv'), index=False)
print('remapeados:', len(RM)); print(RM.to_string(index=False))
if len(RM):
    L.append(Pn[Pn.ticker.isin(RM.novo)])
    base = tkdf.set_index('ticker')
    novos = []
    for _, m in RM.iterrows():
        o = base.loc[m.antigo]; sfx = m.novo[4:]
        novos.append(dict(cnpj=o.cnpj, Nome_Empresarial=o.Nome_Empresarial, ticker=m.novo, classe=CLASSE.get(sfx, 'PN'),
                          Segmento=o.Segmento, qtd_on_unit=float('nan'), qtd_pn_unit=float('nan'), remapeado_de=m.antigo))
    tkdf = pd.concat([tkdf, pd.DataFrame(novos)], ignore_index=True)
tkdf.to_csv(os.path.join(WORK, 'tickers.csv'), index=False)
precos = os.path.join(WORK, 'precos.csv'); PP = pd.concat(L); PP.to_csv(precos, index=False)

# 3c) Ações em circulação (yfinance) para validar a escala da composição de capital da CVM
subprocess.run([sys.executable, os.path.join(BASE, 'src', 'shares_yahoo.py'), WORK], check=True)

# 3c') Fundamentus: terceira fonte de quantidade (ticker σ_E; cache de 7 dias; falha de rede não interrompe a rodada)
subprocess.run([sys.executable, os.path.join(BASE, 'src', 'shares_fundamentus.py'), WORK])

# 3c'') Eventos de crédito (IPE da CVM, 2010-hoje): work/eventos_credito.csv e saida/historico/defaults.csv; falha de rede não interrompe a rodada
subprocess.run([sys.executable, os.path.join(BASE, 'src', 'eventos_credito.py'), BASE])

# 3d) Ibovespa (^BVSP) na mesma janela, para o β_V do CAPM
_ib = yf.download('^BVSP', start=hoje - dt.timedelta(days=430), end=hoje, auto_adjust=False, progress=False)
_ib.columns = _ib.columns.get_level_values(0) if isinstance(_ib.columns, pd.MultiIndex) else _ib.columns
_ib = _ib.dropna(subset=['Close']).reset_index()
pd.DataFrame(dict(date=_ib['Date'].dt.date, close=_ib['Close'])).to_csv(os.path.join(WORK, 'ibov.csv'), index=False)
print('ibov:', len(_ib), 'pregões')

# 4) Modelo + planilha
subprocess.run([sys.executable, os.path.join(BASE, 'src', 'kmv.py'), WORK, precos, cdi['valor'], os.path.join(WORK, 'ibov.csv'), str(PREMIO)], check=True)
subprocess.run([sys.executable, os.path.join(BASE, 'src', 'relatorio.py'), WORK, OUT, cdi['valor'], cdi['data'], str(PREMIO)], check=True)

# 5) Histórico: resultado completo + preços dos tickers usados (sobrescreve se a data já existir)
ult = max(PP.date).isoformat()
res = pd.read_csv(os.path.join(WORK, 'resultado.csv'), dtype={'cnpj': str})
res.to_csv(os.path.join(HIST, f'resultado_{ult}.csv'), index=False)
usados = set(','.join(res.tickers_preco.dropna()).split(',')) | set(res.ticker.dropna()); usados.discard('')
PP[PP.ticker.isin(usados)].to_parquet(os.path.join(HIST, f'precos_{ult}.parquet'), index=False)
import shutil
shutil.copy(os.path.join(WORK, 'series.parquet'), os.path.join(HIST, f'series_{ult}.parquet'))
_tr = os.path.join(WORK, 'tratamento.csv')
if os.path.exists(_tr): shutil.copy(_tr, os.path.join(HIST, f'tratamento_{ult}.csv'))
json.dump(dict(data=ult, cdi_pct=float(cdi['valor']), data_cdi=cdi['data'], r_continuo=float(__import__('math').log(1 + float(cdi['valor']) / 100)), premio=PREMIO,
               tickers_falha_download=len(sem_preco), tickers_recuperados_historico=len(recuperados),
               lista_falha_download=sorted(sem_preco), lista_recuperados_historico=sorted(recuperados)),
          open(os.path.join(HIST, f'params_{ult}.json'), 'w'))
print('histórico:', ult)

# 6) Artigo em PDF (opcional): não interrompe o pipeline se falhar
if '--artigo' in sys.argv:
    r = subprocess.run([sys.executable, os.path.join(BASE, 'artigo', 'gerar_artigo.py'), '--data', ult])
    if r.returncode != 0: print('AVISO: geração do artigo falhou (código', r.returncode, '); o restante da rodada está salvo.')
