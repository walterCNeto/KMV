"""Monta base CVM: tickers, setor, balanço (PC, PNC) e ações em circulação."""
import sys, re, unicodedata, pandas as pd, numpy as np
RAW = sys.argv[1]; OUT = sys.argv[2]; ANO = int(sys.argv[3]) if len(sys.argv) > 3 else 2026
rd = lambda p: pd.read_csv(f"{RAW}/{p}", sep=';', encoding='latin1', dtype=str)

# --- parse da composição das units (ex.: "1 ON e 2 PN", "1 KLBN3 + 4 KLBN4"); NaN se não interpretável
def _classe_tok(t):
    if re.fullmatch(r'ON|ORDINARIAS?', t): return 'ON'
    if re.fullmatch(r'PN[A-Z]?S?|PREFERENCIAIS|PREFERENCIAL', t): return 'PN'
    m = re.fullmatch(r'[A-Z0-9]{4}(\d{1,2})', t)
    if m: return 'ON' if m.group(1) == '3' else ('PN' if m.group(1) in ('4', '5', '6', '7', '8') else None)
    return None

def parse_unit(txt):
    if not isinstance(txt, str): return (np.nan, np.nan)
    z = unicodedata.normalize('NFKD', txt).encode('ascii', 'ignore').decode().upper()
    q = {'ON': 0, 'PN': 0}
    for part in re.split(r'\s*(?:\+|/|,|;|&)\s*|\s+E\s+', z.strip()):
        m = re.fullmatch(r'(\d+)\s*X?\s*(?:ACOES?\s+|ACAO\s+)?([A-Z0-9]+)', part.strip())
        c = _classe_tok(m.group(2)) if m else None
        if c is None: return (np.nan, np.nan)
        q[c] += int(m.group(1))
    return (float(q['ON']), float(q['PN'])) if q['ON'] > 0 and q['PN'] > 0 else (np.nan, np.nan)

# --- nomes com acentuação quebrada (mojibake utf8 lido como latin1)
def fix_nome(s, fca):
    if not isinstance(s, str): return fca
    if re.search(r'Ã(?![A-Z ,.\-/)]|$)', s):
        try: return s.encode('latin1').decode('utf8')
        except (UnicodeEncodeError, UnicodeDecodeError): return fca
    return s

# --- tickers (FCA 2026, fallback FCA 2025 para CNPJ ausente)
def vm(year):
    v = rd(f"fca_cia_aberta_{year}/fca_cia_aberta_valor_mobiliario_{year}.csv")
    v = v[(v.Mercado == 'Bolsa') & v.Valor_Mobiliario.isin(['Ações Ordinárias', 'Ações Preferenciais', 'Units'])
          & v.Data_Fim_Negociacao.isna() & v.Codigo_Negociacao.notna()]
    v = v.sort_values('Versao', key=lambda s: s.astype(int)).drop_duplicates(['CNPJ_Companhia', 'Codigo_Negociacao'], keep='last')
    return v
v = vm(ANO)
try:
    v25 = vm(ANO - 1); v = pd.concat([v, v25[~v25.CNPJ_Companhia.isin(v.CNPJ_Companhia)]])
except FileNotFoundError:
    pass
v['ticker'] = v.Codigo_Negociacao.str.strip().str.upper()
v['classe'] = np.select([v.Valor_Mobiliario.eq('Units'), v.Valor_Mobiliario.eq('Ações Ordinárias')], ['UNIT', 'ON'], 'PN')
u = v.Composicao_BDR_Unit.where(v.classe == 'UNIT').map(parse_unit)
v['qtd_on_unit'] = u.map(lambda x: x[0] if isinstance(x, tuple) else np.nan); v['qtd_pn_unit'] = u.map(lambda x: x[1] if isinstance(x, tuple) else np.nan)
tk = v[['CNPJ_Companhia', 'Nome_Empresarial', 'ticker', 'classe', 'Segmento', 'qtd_on_unit', 'qtd_pn_unit']].rename(columns={'CNPJ_Companhia': 'cnpj'})
tk = tk[tk.ticker.str.match(r'^[A-Z0-9]{4}\d{1,2}$')].drop_duplicates('ticker')

# --- cadastro
cad = rd('cad_cia_aberta.csv')
cad = cad.sort_values('DT_REG').drop_duplicates('CNPJ_CIA', keep='last')
cad = cad[['CNPJ_CIA', 'DENOM_SOCIAL', 'DENOM_COMERC', 'SETOR_ATIV', 'SIT', 'SIT_EMISSOR']].rename(columns={'CNPJ_CIA': 'cnpj'})

# --- balanços
def bpp(doc, year, tipo):
    f = rd(f"{doc}_cia_aberta_{year}/{doc}_cia_aberta_BPP_{tipo}_{year}.csv")
    f = f[f.ORDEM_EXERC == 'ÚLTIMO']
    f['VERSAO'] = f.VERSAO.astype(int)
    f = f[f.VERSAO == f.groupby(['CNPJ_CIA', 'DT_REFER']).VERSAO.transform('max')]
    f = f[f.CD_CONTA.isin(['2.01', '2.02', '2.03'])]
    f['v'] = f.VL_CONTA.astype(float) * np.where(f.ESCALA_MOEDA == 'MIL', 1e3, 1.0)
    p = f.pivot_table(index=['CNPJ_CIA', 'DT_REFER'], columns='CD_CONTA', values='v', aggfunc='sum').reset_index()
    p['fonte'] = f"{doc.upper()} {'consolidado' if tipo == 'con' else 'individual'}"
    p['doc'] = doc; p['ano'] = year
    return p
cands = []
for doc, year in [('itr', ANO), ('dfp', ANO - 1)]:
    for pri, tipo in [(0, 'con'), (1, 'ind')]:
        b = bpp(doc, year, tipo); b['pri_tipo'] = pri; cands.append(b)
B = pd.concat(cands).rename(columns={'CNPJ_CIA': 'cnpj', '2.01': 'PC', '2.02': 'PNC', '2.03': 'PL', 'DT_REFER': 'dt_bal'})
# mais recente; empate -> consolidado
B = B.sort_values(['cnpj', 'dt_bal', 'pri_tipo'], ascending=[True, False, True]).drop_duplicates('cnpj')

# --- composição de capital do mesmo documento/data
def cc(doc, year):
    f = rd(f"{doc}_cia_aberta_{year}/{doc}_cia_aberta_composicao_capital_{year}.csv")
    f['VERSAO'] = f.VERSAO.astype(int)
    f = f.sort_values('VERSAO').drop_duplicates(['CNPJ_CIA', 'DT_REFER'], keep='last')
    for c in ['QT_ACAO_ORDIN_CAP_INTEGR', 'QT_ACAO_PREF_CAP_INTEGR', 'QT_ACAO_ORDIN_TESOURO', 'QT_ACAO_PREF_TESOURO']:
        f[c] = pd.to_numeric(f[c], errors='coerce').fillna(0)
    f['qt_on'] = f.QT_ACAO_ORDIN_CAP_INTEGR - f.QT_ACAO_ORDIN_TESOURO
    f['qt_pn'] = f.QT_ACAO_PREF_CAP_INTEGR - f.QT_ACAO_PREF_TESOURO
    f['doc'] = doc
    return f[['CNPJ_CIA', 'DT_REFER', 'doc', 'qt_on', 'qt_pn']].rename(columns={'CNPJ_CIA': 'cnpj', 'DT_REFER': 'dt_bal'})
C = pd.concat([cc('itr', ANO), cc('dfp', ANO - 1)])
# histórico da quantidade em circulação (on+pn, sem tesouraria) de todos os ITR/DFP disponíveis: detecção de eventos societários
QH = C.assign(qt_total=C.qt_on + C.qt_pn).rename(columns={'dt_bal': 'dt_refer'})
QH = QH[QH.qt_total > 0].sort_values(['cnpj', 'dt_refer']).drop_duplicates(['cnpj', 'dt_refer'], keep='last')[['cnpj', 'dt_refer', 'qt_total']]
QH.to_csv(f"{OUT}/qtd_historico.csv", index=False)
B = B.merge(C, on=['cnpj', 'dt_bal', 'doc'], how='left')
# fallback: composição mais recente disponível
Cl = C.sort_values('dt_bal').drop_duplicates('cnpj', keep='last').set_index('cnpj')
m = B.qt_on.isna()
if m.any():     # pandas 3 recusa atribuir uma seleção vazia (dtype str) em coluna numérica
    B.loc[m, 'qt_on'] = B.loc[m, 'cnpj'].map(Cl.qt_on); B.loc[m, 'qt_pn'] = B.loc[m, 'cnpj'].map(Cl.qt_pn)

emp = tk.groupby('cnpj').agg(nome_fca=('Nome_Empresarial', 'first'), tickers=('ticker', lambda s: ','.join(sorted(s)))).reset_index()
emp = emp.merge(cad, on='cnpj', how='left')
for c in ['DENOM_COMERC', 'DENOM_SOCIAL']: emp[c] = [fix_nome(a, b) for a, b in zip(emp[c], emp.nome_fca)]
emp = emp.merge(B[['cnpj', 'dt_bal', 'fonte', 'PC', 'PNC', 'PL', 'qt_on', 'qt_pn']], on='cnpj', how='left')
tk.to_csv(f"{OUT}/tickers.csv", index=False); emp.to_csv(f"{OUT}/empresas.csv", index=False)
print(len(tk), 'tickers;', len(emp), 'empresas;', emp.dt_bal.value_counts().head(6).to_dict(), '; sem balanço', emp.dt_bal.isna().sum())
print(emp.fonte.value_counts().to_dict())

# --- demonstrações para os escores contábeis (src/escores.py): BPA, BPP e DRE (consolidado; individual como reserva) do ITR (2011+) e da DFP (2010+),
#     com DT_REFER e DT_RECEB. Cada ano vem do zip da CVM em raw/zips/ (src/cvm_zip.py) e fica em cache em raw/escores/; os dois últimos anos são refeitos quando o zip é rebaixado.
import io, os, time, urllib.error, urllib.request, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import balancos, cvm_zip
CVM_URL = 'https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC'; ANO_INI = {'itr': 2011, 'dfp': 2010}
CACHE = os.path.join(RAW, 'escores'); os.makedirs(CACHE, exist_ok=True)
ESCALA = {'MIL': 1e3, 'UNIDADE': 1.0}

def _zip(doc, ano):
    """(zip aberto, baixado agora) do ITR/DFP; compartilha raw/zips/ com run_all.py. Anos antigos só baixam se faltar; os dois últimos seguem a regra de src/cvm_zip.py."""
    nome = f'{doc}_cia_aberta_{ano}'
    try: path, novo = cvm_zip.obtem_zip(f'{CVM_URL}/{doc.upper()}/DADOS/{nome}.zip', os.path.join(RAW, 'zips', nome + '.zip'), recente=ano >= ANO - 1)
    except urllib.error.HTTPError as e:
        if e.code == 404: return None, False
        raise
    return zipfile.ZipFile(path), novo

def _csv(z, doc, ano, nome, **kw):
    """Lê um CSV do zip em pedaços (latin-1, tudo texto)."""
    with z.open(f'{doc}_cia_aberta_{nome}_{ano}.csv'.replace('_cia_aberta__', '_cia_aberta_')) as f:
        yield from pd.read_csv(f, sep=';', encoding='latin1', dtype=str, chunksize=400_000, **kw)

def le_ano(doc, ano):
    """(linhas longas das demonstrações, cabeçalho com DT_RECEB e composição de capital) de um ITR/DFP anual; None se o zip não existe."""
    z, _ = _zip(doc, ano)
    if z is None: return None
    H = pd.concat(_csv(z, doc, ano, '')).rename(columns={'CNPJ_CIA': 'cnpj', 'DT_REFER': 'dt_refer', 'VERSAO': 'versao', 'DT_RECEB': 'dt_receb'})[['cnpj', 'dt_refer', 'versao', 'dt_receb']]
    H['doc'] = doc.upper()
    try: cc_ = pd.concat(_csv(z, doc, ano, 'composicao_capital'))  # ausente nos zips anteriores a 2020
    except KeyError: cc_ = pd.DataFrame(columns=['CNPJ_CIA', 'DT_REFER', 'VERSAO', 'QT_ACAO_ORDIN_CAP_INTEGR', 'QT_ACAO_PREF_CAP_INTEGR', 'QT_ACAO_ORDIN_TESOURO', 'QT_ACAO_PREF_TESOURO'])
    cc_ = cc_.rename(columns={'CNPJ_CIA': 'cnpj', 'DT_REFER': 'dt_refer', 'VERSAO': 'versao'})
    for c in ['QT_ACAO_ORDIN_CAP_INTEGR', 'QT_ACAO_PREF_CAP_INTEGR', 'QT_ACAO_ORDIN_TESOURO', 'QT_ACAO_PREF_TESOURO']: cc_[c] = pd.to_numeric(cc_[c], errors='coerce').fillna(0)
    cc_['qt_on'] = cc_.QT_ACAO_ORDIN_CAP_INTEGR - cc_.QT_ACAO_ORDIN_TESOURO; cc_['qt_pn'] = cc_.QT_ACAO_PREF_CAP_INTEGR - cc_.QT_ACAO_PREF_TESOURO
    H = H.merge(cc_[['cnpj', 'dt_refer', 'versao', 'qt_on', 'qt_pn']].drop_duplicates(['cnpj', 'dt_refer', 'versao'], keep='last'), on=['cnpj', 'dt_refer', 'versao'], how='left')
    L = []
    for dem in ('BPA', 'BPP', 'DRE'):
        for tipo in ('con', 'ind'):
            for ch in _csv(z, doc, ano, f'{dem}_{tipo}'):
                ch = ch[ch.ORDEM_EXERC.isin(['ÚLTIMO']) | ((ch.ORDEM_EXERC == 'PENÚLTIMO') & (dem == 'DRE'))]
                ch = ch[[balancos.mantem_conta(dem, c) for c in ch.CD_CONTA]]
                if ch.empty: continue
                esc = ch.ESCALA_MOEDA.map(ESCALA)
                if esc.isna().any(): raise ValueError(f'ESCALA_MOEDA desconhecida em {doc} {ano} {dem}_{tipo}: {ch.ESCALA_MOEDA[esc.isna()].unique()}')
                L.append(pd.DataFrame(dict(doc=doc.upper(), cnpj=ch.CNPJ_CIA, dt_refer=ch.DT_REFER, versao=ch.VERSAO.astype(int), tipo=tipo, dem=dem,
                                           ordem=np.where(ch.ORDEM_EXERC == 'ÚLTIMO', 'ULT', 'PEN'), dt_ini=ch.get('DT_INI_EXERC', ch.DT_FIM_EXERC if dem != 'DRE' else None),
                                           dt_fim=ch.DT_FIM_EXERC, cd=ch.CD_CONTA, ds=ch.DS_CONTA, valor=ch.VL_CONTA.astype(float) * esc, moeda=ch.MOEDA)))
    return pd.concat(L, ignore_index=True), H

def carrega_demonstracoes():
    Ls, Hs = [], []
    for doc in ('itr', 'dfp'):
        for ano in range(ANO_INI[doc], ANO + 1):  # a DFP do ano corrente existe para exercícios que não fecham em dezembro
            f_l, f_h = f'{CACHE}/{doc}_{ano}_linhas.parquet', f'{CACHE}/{doc}_{ano}_cab.parquet'
            ok = os.path.exists(f_l) and os.path.exists(f_h)
            if ano >= ANO - 1:  # anos recentes: confere o zip (rebaixa se > 1 dia ou mudou no servidor) e refaz o cache se o zip é mais novo
                try:
                    z, novo = _zip(doc, ano)
                    zp = os.path.join(RAW, 'zips', f'{doc}_cia_aberta_{ano}.zip')
                    if z is not None and (novo or not ok or os.path.getmtime(zp) > os.path.getmtime(f_l)): ok = False
                except Exception as e: print(f'AVISO: {doc.upper()} {ano} não conferido ({e!r:.100}); ' + ('usando o cache' if ok else 'ano ausente'))
            if not ok:
                try: r = le_ano(doc, ano)
                except Exception as e:
                    print(f'AVISO: {doc.upper()} {ano} não baixado ({e!r:.100}); ano ausente'); r = None
                if r is None: continue
                r[0].to_parquet(f_l, index=False); r[1].to_parquet(f_h, index=False)
            Ls.append(pd.read_parquet(f_l)); Hs.append(pd.read_parquet(f_h))
    return pd.concat(Ls, ignore_index=True), pd.concat(Hs, ignore_index=True)

_L, _H = carrega_demonstracoes()
_moeda = _L.moeda.value_counts().to_dict(); _L = _L.drop(columns='moeda')
BAL = balancos.monta_larga(_L, _H)
BAL.to_parquet(f"{OUT}/balancos.parquet", index=False)
print(f'balanços para escores: {len(BAL)} (companhias {BAL.cnpj.nunique()}; {BAL.dt_refer.min().date()} a {BAL.dt_refer.max().date()}); moedas {_moeda}; planos {BAL.plano.value_counts().to_dict()}')

# --- EDF v2 (src/versao_edf.py): passivos operacionais de cada balanço, para o ponto de default operacional; na versão atual só roda para a v2b paralela
import time, versao_edf
_paralelo = versao_edf.paralelo()

def _passivo_por_empresa(anos):
    """(W de todos os balanços lidos, `emp` com OP_PC, OP_PNC, SACADO, COM_PC, COM_PNC do balanço usado). anos: {doc: anos dos zips}; cache em raw/escores, refeito quando muda o zip ou a regra."""
    import passivo_operacional as po
    Ws = []
    for doc, lista in anos.items():
        for ano in lista:
            c, zp = f'{CACHE}/{doc}_{ano}_oper.parquet', os.path.join(RAW, 'zips', f'{doc}_cia_aberta_{ano}.zip')
            W = pd.read_parquet(c) if os.path.exists(c) and (not os.path.exists(zp) or os.path.getmtime(c) >= os.path.getmtime(zp)) else None
            if W is None or 'regra' not in W or not (W.regra == po.REGRA).all():
                z = zipfile.ZipFile(zp) if os.path.exists(zp) else _zip(doc, ano)[0]      # os anos recentes acabaram de ser conferidos acima
                if z is None: continue
                W = po.le_zip(z, doc, ano).assign(regra=po.REGRA); W.to_parquet(c, index=False)
            Ws.append(W.drop(columns='regra'))
    W = pd.concat(Ws, ignore_index=True)
    u = W.sort_values('versao').drop_duplicates(['cnpj', 'doc', 'dt_refer', 'tipo'], keep='last')
    k = emp.fonte.str.split(' ', expand=True).reindex(columns=[0, 1]); X = emp.assign(doc=k[0], tipo=k[1].map({'consolidado': 'con', 'individual': 'ind'}), dt_refer=pd.to_datetime(emp.dt_bal))
    X = X.merge(u[['cnpj', 'doc', 'dt_refer', 'tipo', 'OP_PC', 'OP_PNC', 'SACADO', 'COM_PC', 'COM_PNC']], on=['cnpj', 'doc', 'dt_refer', 'tipo'], how='left').drop(columns=['doc', 'tipo', 'dt_refer'])
    return W, po.limita(X)

if versao_edf.versao_edf() in versao_edf.OPERACIONAIS:
    W, X = _passivo_por_empresa({doc: range(ANO_INI[doc], ANO + 1) for doc in ('itr', 'dfp')})
    W.to_parquet(f"{OUT}/operacionais.parquet", index=False); X.to_csv(f"{OUT}/empresas.csv", index=False)
    print(f'EDF {versao_edf.versao_edf()}: passivo operacional em {int(X.OP_PC.notna().sum())} de {int(X.dt_bal.notna().sum())} balanços; sem o detalhe, o ponto de default fica o atual')
elif _paralelo:      # só os zips dos balanços da rodada; empresas.csv não muda, e uma falha aqui não interrompe o resultado oficial
    _t0, _f = time.time(), f"{OUT}/empresas_v2b.csv"
    if os.path.exists(_f): os.remove(_f)
    try:
        X = _passivo_por_empresa({'itr': [ANO], 'dfp': [ANO - 1]})[1]
        X.assign(segundos=time.time() - _t0)[['cnpj', 'PC', 'PNC', 'PL', 'COM_PC', 'COM_PNC', 'segundos']].to_csv(_f, index=False)
    except Exception as e: print(f'AVISO: v2b paralela sem os passivos comerciais ({e!r:.150}); o resultado oficial não é afetado')
