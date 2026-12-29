"""Pipeline completo Merton/KMV B3. Uso (na pasta do repo):
    pip install -r requirements.txt
    python run_all.py [--relatorio]
Gera saida/KMV_B3_<data>.xlsx; com --relatorio, também o PDF saida/relatorio/KMV_B3_relatorio.pdf (relatorio/gerar_relatorio.py)."""
import datetime as dt, glob, io, json, os, shutil, subprocess, sys, time, urllib.error, urllib.request, zipfile
import pandas as pd, yfinance as yf

os.environ.setdefault('PYTHONIOENCODING', 'utf-8')  # saída UTF-8 também em subprocessos
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, 'src'))
import cvm_zip, fontes
RAW, WORK, OUT = (os.path.join(BASE, d) for d in ('raw', 'work', 'saida'))
for d in (RAW, WORK, OUT): os.makedirs(d, exist_ok=True)
CVM = 'https://dados.cvm.gov.br/dados/CIA_ABERTA'
hoje = dt.date.today(); ano = hoje.year
ESPERAS = fontes.ESPERAS  # espera (s) antes de cada nova tentativa de um lote do Yahoo: as 4 da contingência (src/fontes.py)
MAX_DEFASAGEM = 5  # pregões: idade máxima do último preço do histórico usado como reserva
# --- proteção contra rodada degradada (src/qualidade.py): se qualquer limiar falhar após as repetições, nada é gravado em saida/historico e o código de saída é 2
COBERTURA_PRECOS_MIN = 0.90  # fração dos tickers esperados (negociados nas últimas 2 semanas) com preço baixado agora
EMPRESAS_MIN = 0.95  # fração das empresas analisadas na última rodada que ainda chegam ao KMV (com preço; e, depois do KMV, analisadas)
QTD_FONTES_MIN = 0.90  # fração das analisadas com shares_yahoo e shares_fundamentus (consenso de quantidade possível)
REPETICOES = 2  # novas tentativas dos tickers que faltaram
ESPERA_REPETICAO = float(os.environ.get('KMV_ESPERA_REPETICAO', 60))  # segundos entre as repetições
SIMULA_SEM_PRECO = float(os.environ.get('KMV_SIMULA_SEM_PRECO', 0))  # só para teste: fração dos tickers que o download "perde"
PREMIO = 0.05  # prêmio de risco de mercado (CAPM) sobre o CDI; μ = CDI + β_V × PREMIO

def get(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'kmv-pipeline', 'Cache-Control': 'no-cache'})
    def chama():
        with urllib.request.urlopen(req, timeout=120) as r: return r.read()
    return fontes.tenta(chama, nome=url.split('/')[-1][:40])

def baixa_zip(rel, nome):
    dest = os.path.join(RAW, nome)
    if not os.path.isdir(dest):
        print('baixando', rel); zipfile.ZipFile(io.BytesIO(get(f'{CVM}/{rel}'))).extractall(dest)

def baixa_zip_recente(rel, nome, extrai=True):
    """ITR/DFP do ano corrente e do anterior: rebaixa a cada rodada se o zip local tem mais de 1 dia ou mudou no servidor (src/cvm_zip.py); o zip em
    raw/zips/ é o mesmo que build_cvm.py usa para os escores. Só se extrai o que o KMV lê (ITR do ano corrente, DFP do ano anterior); ao baixar de novo, a pasta é refeita."""
    zp, novo = cvm_zip.obtem_zip(f'{CVM}/{rel}', os.path.join(RAW, 'zips', f'{nome}.zip'), recente=True)
    dest = os.path.join(RAW, nome)
    if extrai and (novo or not os.path.isdir(dest)):
        print('extraindo', rel, '(zip novo)' if novo else '(pasta ausente)'); shutil.rmtree(dest, ignore_errors=True); zipfile.ZipFile(zp).extractall(dest)

fontes.limpa(BASE)
HIST = os.path.join(OUT, 'historico'); os.makedirs(HIST, exist_ok=True)

def falha(motivos):
    print('RODADA DEGRADADA; nada de resultado foi gravado em saida/historico:'); [print(' -', m) for m in motivos]
    data = globals().get('ULT_DATA') or q.ultima_rodada(HIST)[0]
    fontes.grava(HIST, hoje.isoformat()); q.registra_falha(BASE, motivos, data); sys.exit(2)
import qualidade as q
import cobertura

# 1) CVM: FCA (ano e ano-1), ITR do ano, DFP do ano-1, cadastro
def baixa_cvm():
    baixa_zip(f'DOC/FCA/DADOS/fca_cia_aberta_{ano}.zip', f'fca_cia_aberta_{ano}')
    baixa_zip(f'DOC/FCA/DADOS/fca_cia_aberta_{ano-1}.zip', f'fca_cia_aberta_{ano-1}')
    for _a in (ano, ano - 1):  # ITR e DFP do ano corrente e do anterior (o que ainda não existe, como a DFP do ano corrente, é ignorado)
        for _doc in ('ITR', 'DFP'):
            try: baixa_zip_recente(f'DOC/{_doc}/DADOS/{_doc.lower()}_cia_aberta_{_a}.zip', f'{_doc.lower()}_cia_aberta_{_a}', extrai=(_doc, _a) in (('ITR', ano), ('DFP', ano - 1)))
            except urllib.error.HTTPError as e:
                if e.code != 404: raise
    cad = os.path.join(RAW, 'cad_cia_aberta.csv')
    if not os.path.exists(cad): open(cad, 'wb').write(get(f'{CVM}/CAD/DADOS/cad_cia_aberta.csv'))
try:
    baixa_cvm()
    if 'cvm' not in set(fontes.tabela(BASE).fonte): fontes.registra('cvm', 'ok', hoje)  # cvm_zip registra a contingência quando usa o zip antigo
except fontes.FonteDegradada as e: falha([str(e)])
except Exception as e:
    fontes.registra('cvm', 'falha', mensagem=repr(e)); falha([f'cvm: {e!r:.150}'])
subprocess.run([sys.executable, os.path.join(BASE, 'src', 'build_cvm.py'), RAW, WORK, str(ano)], check=True)

# 2) CDI anualizado (SGS 4389), último valor; reserva: o da última rodada gravada
_ini = (hoje - dt.timedelta(days=20)).strftime('%d/%m/%Y')  # janela de datas (o endpoint /ultimos/1 às vezes responde 304)
def chama_cdi():
    req = urllib.request.Request(f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.4389/dados?formato=json&dataInicial={_ini}&dataFinal={hoje.strftime('%d/%m/%Y')}", headers={'User-Agent': 'kmv-pipeline'})
    with urllib.request.urlopen(req, timeout=60) as r: return json.loads(r.read())[-1]
def reserva_cdi():
    P = sorted(glob.glob(os.path.join(HIST, 'params_????-??-??.json')))
    if not P: return None
    p = json.load(open(P[-1])); d = dt.datetime.strptime(p['data_cdi'], '%d/%m/%Y').date()
    return dict(valor=str(p['cdi_pct']), data=p['data_cdi']), d
try: cdi, _ = fontes.busca('cdi_sgs', chama_cdi, reserva_cdi, data_dado=lambda v: dt.datetime.strptime(v['data'], '%d/%m/%Y'))
except fontes.FonteDegradada as e: falha([str(e)])
print('CDI', cdi)

# 3) Preços até D-1: COTAHIST da B3 (Yahoo como contingência) ou Yahoo, conforme fonte_precos (src/precos/config.json)
tkdf = pd.read_csv(os.path.join(WORK, 'tickers.csv'), dtype={'ticker': str})
tick = sorted(tkdf.ticker)

sys.path.insert(0, os.path.join(BASE, 'src'))
import precos_yahoo as py
HP = py.historico_precos(HIST)
# tickers que deveriam ter cotação: negociados nas últimas 2 semanas segundo o histórico (só para estes vale esperar e tentar de novo)
ESPERADOS = {t for t, g in HP.items() if pd.Timestamp(max(g.date)).date() >= hoje - dt.timedelta(days=14)}
import zlib
from precos import cotahist, fonte_precos
FONTE = fonte_precos(); FONTE_REG = 'precos_' + FONTE; print('fonte de preços:', FONTE)
CH = cotahist.Precos(hoje, py.baixa_precos, base=BASE) if FONTE == 'cotahist' else None
def baixa_precos(tickers, esperas=ESPERAS):
    out, falhas = CH.baixa_precos(tickers, ESPERADOS, esperas) if CH else py.baixa_precos(tickers, hoje, ESPERADOS, esperas)
    if SIMULA_SEM_PRECO:  # teste: descarta de forma determinística essa fração dos tickers
        perde = lambda t: zlib.crc32(t.encode()) % 100 < SIMULA_SEM_PRECO * 100
        falhas += [x.ticker.iloc[0] for x in out if perde(x.ticker.iloc[0])]; out = [x for x in out if not perde(x.ticker.iloc[0])]
    return out, falhas

ULT_DATA, ULT_RES = q.ultima_rodada(HIST)  # última rodada commitada (referência da comparação)
ULT_CNPJS = set(ULT_RES.cnpj[ULT_RES.status == 'analisada']) if ULT_RES is not None else set()  # quem precisa ter preço hoje
ULT_COBERTAS = cobertura.cobertas(ULT_RES) if ULT_RES is not None else set()  # analisadas ou com EDF congelada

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

# 3b') Cobertura de preços e empresas que chegam ao KMV, contra a última rodada; degradada -> repete o download dos que faltaram e, se persistir, aborta (código 2)
ESP = sorted(set(tick) & ESPERADOS) or tick
rec = set(recuperados)
def avalia_precos():
    fresco = (set(PP.ticker) - rec) | set(RM.antigo)  # preço baixado agora (o histórico como reserva não conta); ticker remapeado conta pelo antigo
    cob = q.cobertura_precos(ESP, fresco); emp = q.razao_empresas(ULT_CNPJS, set(tkdf.cnpj[tkdf.ticker.isin(set(PP.ticker))]))
    return q.motivos_precos(cob, emp, COBERTURA_PRECOS_MIN, EMPRESAS_MIN), cob, emp, fresco
mot, cob, emp, fresco = avalia_precos()
print(f'cobertura de preços: {cob:.1%} dos {len(ESP)} tickers esperados; empresas da última rodada ({ULT_DATA}) com preço: {emp:.1%}')
for tent in range(1, REPETICOES + 1):
    if not mot: break
    falt = [t for t in ESP if t not in fresco]
    print(f'rodada degradada ({"; ".join(mot)}); repetindo {len(falt)} tickers ({tent}/{REPETICOES}) em {ESPERA_REPETICAO:.0f} s'); time.sleep(ESPERA_REPETICAO)
    novos, _ = baixa_precos(falt, esperas=())
    if novos:
        got = {x.ticker.iloc[0] for x in novos}; rec -= got
        PP = pd.concat([PP[~PP.ticker.isin(got)]] + novos, ignore_index=True); PP.to_csv(precos, index=False)
    mot, cob, emp, fresco = avalia_precos()
    print(f'  cobertura {cob:.1%}; empresas {emp:.1%}')
if mot:
    fontes.registra(FONTE_REG, 'falha', max(PP.date) if len(PP) else None, mensagem='; '.join(mot)); falha(mot)
msg = [f'{len(recuperados)} tickers com o preço do histórico'] if recuperados else []
if CH and CH.dias_yahoo: msg.append('pregões pelo Yahoo (COTAHIST indisponível): ' + ', '.join(f'{d:%d/%m/%Y}' for d in sorted(CH.dias_yahoo)[-5:]))
fontes.registra(FONTE_REG, 'contingência' if CH and CH.dias_yahoo else 'ok', max(PP.date), mensagem='; '.join(msg))

# 3c) Ações em circulação (yfinance) e Fundamentus (terceira fonte; cache de 7 dias; falha de rede não interrompe), 3d) Ibovespa (^BVSP) para o β_V do CAPM
def quantidades():
    for s in ('shares_yahoo.py', 'shares_fundamentus.py'):
        r = subprocess.run([sys.executable, os.path.join(BASE, 'src', s), WORK])
        if r.returncode != 0:
            T = fontes.fora_do_normal(fontes.tabela(BASE))
            falha(fontes.avisos(T[T.status == 'falha']) or [f'{s} terminou com código {r.returncode}'])
quantidades()
if CH:  # o splits_yahoo.csv acabou de ser atualizado: refaz o ajuste dos preços do COTAHIST (os recuperados do histórico ficam como estão)
    aj = CH.reajusta([t for t in sorted(set(PP.ticker)) if t not in rec])
    if aj: PP = pd.concat([PP[~PP.ticker.isin(aj)]] + list(aj.values()), ignore_index=True); PP.to_csv(precos, index=False)
def chama_ibov():
    d = yf.download('^BVSP', start=hoje - dt.timedelta(days=430), end=hoje, auto_adjust=False, progress=False)
    if d is None or d.empty: raise ValueError('Ibovespa sem dados')
    d.columns = d.columns.get_level_values(0) if isinstance(d.columns, pd.MultiIndex) else d.columns
    d = d.dropna(subset=['Close']).reset_index()
    return pd.DataFrame(dict(date=d['Date'].dt.date, close=d['Close']))
try:
    _ib, _reg = fontes.busca('ibovespa', chama_ibov, lambda: fontes.le_ultimo('ibov.csv'), data_dado=lambda v: max(v.date))
    if _reg['status'] == 'ok': fontes.salva_ultimo('ibov.csv', _ib, max(_ib.date))
except fontes.FonteDegradada as e: falha([str(e)])
_ib.to_csv(os.path.join(WORK, 'ibov.csv'), index=False)
print('ibov:', len(_ib), 'pregões')

# 4) Modelo + planilha
def roda_kmv():
    subprocess.run([sys.executable, os.path.join(BASE, 'src', 'kmv.py'), WORK, precos, cdi['valor'], os.path.join(WORK, 'ibov.csv'), str(PREMIO)], check=True)
    arq = os.path.join(WORK, 'resultado.csv')
    R = cobertura.congela(pd.read_csv(arq, dtype={'cnpj': str}), HIST, max(PP.date).isoformat()); R.to_csv(arq, index=False)  # sem cotação: última EDF válida
    return q.avalia_resultado(R, len(ULT_COBERTAS), EMPRESAS_MIN, QTD_FONTES_MIN)
mot, razao, qtd = roda_kmv()
print(f'analisadas: {razao:.1%} da última rodada; analisadas com shares_yahoo e shares_fundamentus: {qtd:.1%}')
for tent in range(1, REPETICOES + 1):
    if not mot: break
    print(f'rodada degradada ({"; ".join(mot)}); repetindo quantidades e KMV ({tent}/{REPETICOES}) em {ESPERA_REPETICAO:.0f} s'); time.sleep(ESPERA_REPETICAO)
    quantidades(); mot, razao, qtd = roda_kmv()
    print(f'  analisadas {razao:.1%}; quantidades {qtd:.1%}')
if mot: falha(mot)

# 4a) Eventos de crédito (IPE da CVM, 2010-hoje): work/eventos_credito.csv e saida/historico/{eventos_credito,defaults}.csv; só depois das verificações (nada em saida/historico antes delas)
subprocess.run([sys.executable, os.path.join(BASE, 'src', 'eventos_credito.py'), BASE])

# 5) Histórico: resultado completo + preços dos tickers usados (sobrescreve se a data já existir)
ult = max(PP.date).isoformat()
res = pd.read_csv(os.path.join(WORK, 'resultado.csv'), dtype={'cnpj': str})
res['fontes_contingencia'] = fontes.flag(fontes.tabela(BASE), fontes.FONTES_KMV)  # coluna de flag: fontes do KMV fora do normal nesta rodada
res.to_csv(os.path.join(WORK, 'resultado.csv'), index=False)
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
# 5a0) Histórico das debêntures e da ETTJ da ANBIMA (src/aplicacoes/historico.py): a ANBIMA só mantém ~5 dias públicos; só baixa e acumula, sem calibrar; falha não interrompe
r = subprocess.run([sys.executable, os.path.join(BASE, 'src', 'aplicacoes', 'historico.py'), BASE])
if r.returncode != 0: print('AVISO: histórico ANBIMA falhou (código', r.returncode, '); o restante da rodada está salvo.')
fontes.grava(HIST, ult)
# 5a) Escores contábeis (src/escores.py): corte atual saida/historico/escores_<data-base>.csv e painel saida/historico/escores_painel.parquet; só depois das verificações de qualidade
r = subprocess.run([sys.executable, os.path.join(BASE, 'src', 'escores.py'), BASE, ult])
if r.returncode != 0: print('AVISO: cálculo dos escores contábeis falhou (código', r.returncode, '); o restante da rodada está salvo.')
else:  # matrizes de PD por escore (src/matrizes.py): saida/historico/matrizes_<data-base>.csv
    r = subprocess.run([sys.executable, os.path.join(BASE, 'src', 'matrizes.py'), BASE, ult])
    if r.returncode != 0: print('AVISO: matrizes de PD por escore falharam (código', r.returncode, '); o restante da rodada está salvo.')
# 5a') EDF (calibragem DD→EDF, src/edf.py): colunas EDF (modelo A) e EDF_DD_Z (modelo B, com o Z″-EM do corte) em resultado.csv e no histórico; antes da planilha
r = subprocess.run([sys.executable, os.path.join(BASE, 'src', 'edf.py'), 'aplica', BASE, ult])
if r.returncode != 0: print('AVISO: cálculo da EDF falhou (código', r.returncode, '); o restante da rodada está salvo.')
fontes.grava(HIST, ult)
# 5b) Planilha (inclui as abas de escores e matrizes, por isso vem depois delas)
subprocess.run([sys.executable, os.path.join(BASE, 'src', 'relatorio.py'), WORK, OUT, cdi['valor'], cdi['data'], str(PREMIO)], check=True)
_f = os.path.join(HIST, 'ultima_falha.txt')
if os.path.exists(_f): os.remove(_f)  # rodada boa: apaga o aviso de falha anterior

# 5c) EDF v2b em paralelo (src/paralelo_v2b.py): só grava saida/historico/resultado_v2b_<data>.csv e o resumo no log; não interrompe o pipeline se falhar
import versao_edf
if versao_edf.paralelo():
    try: ok = subprocess.run([sys.executable, os.path.join(BASE, 'src', 'paralelo_v2b.py'), BASE, ult], timeout=900).returncode == 0
    except subprocess.TimeoutExpired: ok = False
    if not ok: print('AVISO: v2b paralela falhou; o resultado oficial está salvo.')

# 6) Relatório semanal em PDF (opcional): não interrompe o pipeline se falhar
if '--relatorio' in sys.argv:
    r = subprocess.run([sys.executable, os.path.join(BASE, 'relatorio', 'gerar_relatorio.py'), '--data', ult])
    if r.returncode != 0: print('AVISO: geração do relatório falhou (código', r.returncode, '); o restante da rodada está salvo.')
