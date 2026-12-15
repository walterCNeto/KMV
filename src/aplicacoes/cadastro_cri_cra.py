"""Indexador e taxa de emissão dos CRI/CRA que a ANBIMA publica com 'Índice / Correção' em branco, de duas fontes públicas:
  - informe mensal das securitizadoras (CVM, dados abertos): código CETIP, ISIN e a taxa declarada em texto ('Pré fixada 12,30%', 'CDI', '12,4437% a.a.');
  - base de códigos ISIN da B3 (NUMERACA.TXT): indexador, taxa e percentual do indexador no registro.
Regras (nada é deduzido pelo nível da taxa; fontes em conflito ficam sem cadastro):
  1. o texto da CVM diz que é prefixado (PRÉ, FIXO): PRE, com a taxa do texto;
  2. o texto diz IPCA: IPCA+, com a taxa do texto;
  3. o texto diz CDI: DI+ só se a B3 também registrar DI1 e a taxa for a mesma (ou o texto não trouxer taxa: vale o spread da B3);
  4. o texto traz só a taxa: PRE se a B3 registrar PRE.
O que sobrar vai para cadastro_manual_cri_cra.csv (codigo, indexador, taxa_emissao, vencimento, pu_par, vna), que tem prioridade sobre as fontes públicas. indexador: DI+, %DI, IPCA+ ou PRE;
taxa_emissao em % a.a. (no %DI, o percentual do DI); vencimento em AAAA-MM-DD; pu_par (ou vna) é o saldo atualizado por unidade, opcional: sem ele o PU é indicativo (sobre nominal de 1.000) e os negócios não viram taxa."""
import base64, csv, io, json, os, re, unicodedata, urllib.request, zipfile
import numpy as np, pandas as pd
import fontes
from aplicacoes import juros

AQUI = os.path.dirname(os.path.abspath(__file__))
MANUAL = os.path.join(AQUI, 'cadastro_manual_cri_cra.csv')
ARQUIVO = 'cadastro_cri_cra.csv'      # em saida/historico/: o que as fontes públicas disseram de cada papel
URL_CVM = 'https://dados.cvm.gov.br/dados/SECURIT/DOC/INF_MENSAL_{T}/DADOS/inf_mensal_{t}_{ano}.zip'
URL_ISIN = 'https://sistemaswebb3-listados.b3.com.br/isinProxy/IsinCall'
INDEXADORES = ('DI+', '%DI', 'IPCA+', 'PRE')
COLUNAS_CVM = ['papel', 'isin', 'cvm_texto', 'cvm_ref', 'vencimento']
COLUNAS_ISIN = ['isin', 'isin_indexador', 'isin_taxa', 'isin_pct', 'isin_data']
COLUNAS = ['papel', 'indexador', 'taxa_emissao', 'vencimento', 'regra', 'cvm_texto', 'cvm_ref', 'isin', 'isin_indexador', 'isin_taxa', 'isin_pct', 'isin_data']

# ------------------------------------------------------------------ leitura
def le_cvm(conteudo, t, ano, codigos, ate):
    """Linha mais recente (até a data-base) de cada código no arquivo de classes do informe mensal."""
    with zipfile.ZipFile(io.BytesIO(conteudo)) as z: b = z.read(f'inf_mensal_{t}_classe_{ano}.csv')
    d = pd.read_csv(io.BytesIO(b), sep=';', encoding='latin-1', dtype=str, quoting=csv.QUOTE_NONE, on_bad_lines='skip')
    d = d[d.Codigo_CETIP.isin(set(codigos)) & (d.Data_Referencia <= ate)].sort_values(['Codigo_CETIP', 'Data_Referencia', 'Versao']).drop_duplicates('Codigo_CETIP', keep='last')
    return pd.DataFrame(dict(papel=d.Codigo_CETIP, isin=d.Codigo_ISIN, cvm_texto=d.Taxa_Juros.fillna(''), cvm_ref=d.Data_Referencia, vencimento=d.Data_Vencimento))

def le_isin(linhas, isins):
    """Indexador, taxa de juros e percentual do indexador dos ISINs pedidos (layout NUMERACA.TXT: colunas 0 data, 2 ISIN, 10 taxa, 14 indexador, 15 percentual)."""
    alvo, out = set(isins), []
    for l in linhas:
        if l[16:28] not in alvo: continue      # "AAAAMMDD","X","ISIN"...
        v = next(csv.reader([l]))
        out.append(dict(isin=v[2], isin_indexador=v[14], isin_taxa=_num(v[10]), isin_pct=_num(v[15]), isin_data=f'{pd.Timestamp(v[0]):%Y-%m-%d}'))
    return pd.DataFrame(out, columns=COLUNAS_ISIN).drop_duplicates('isin', keep='last')

def _num(s):
    try: return float(str(s).replace(',', '.'))
    except ValueError: return np.nan

# ------------------------------------------------------------------ regras
def classifica(texto, isin_indexador, isin_taxa, isin_pct):
    """(indexador, taxa em % a.a., regra) a partir do texto da CVM e do registro da B3; indexador None quando não se sabe (a regra diz por quê)."""
    s = unicodedata.normalize('NFKD', str(texto)).encode('ascii', 'ignore').decode().upper()
    nums = [_num(x) for x in re.findall(r'(\d+(?:[.,]\d+)?)\s*%', s)]
    taxas = [x for x in nums if x != 100]; taxa = taxas[0] if len(taxas) == 1 else np.nan
    di = bool(re.search(r'\bCDI\b|\bDI\b', s)); ipca = 'IPCA' in s; pre = bool(re.search(r'\bPRE\b|PRE.?FIXAD|\bFIXO\b', s))
    nao = lambda motivo: (None, np.nan, motivo)
    if pre and not di and not ipca: return ('PRE', taxa, 'CVM diz prefixado') if np.isfinite(taxa) else nao('prefixado sem taxa legível na CVM')
    if ipca and not di: return ('IPCA+', taxa, 'CVM diz IPCA') if np.isfinite(taxa) else nao('IPCA sem taxa legível na CVM')
    if di and not ipca:
        spread = isin_taxa if isin_indexador == 'DI1' and (isin_pct == 100 or not np.isfinite(isin_pct)) else np.nan
        if np.isfinite(spread) and (not taxas or (np.isfinite(taxa) and abs(taxa - spread) < 0.01)): return ('DI+', float(spread), 'CVM diz CDI; B3 confirma DI1 e o spread')
        return nao('CVM diz CDI e a B3 não confirma o spread')
    if not di and not ipca and np.isfinite(taxa):
        return ('PRE', taxa, 'CVM traz só a taxa; B3 registra PRE') if isin_indexador == 'PRE' else nao(f'CVM traz só a taxa e a B3 registra {isin_indexador or "nada"}')
    return nao('sem informação de indexador' if not str(texto).strip() else 'texto da CVM não interpretado')

def combina(C, I):
    x = C.merge(I, on='isin', how='left'); linhas = []
    for r in x.to_dict('records'):
        idx, taxa, regra = classifica(r['cvm_texto'], r.get('isin_indexador') if isinstance(r.get('isin_indexador'), str) else '', r.get('isin_taxa', np.nan), r.get('isin_pct', np.nan))
        linhas.append(dict(r, indexador=idx or '', taxa_emissao=taxa, regra=regra))
    return pd.DataFrame(linhas, columns=COLUNAS)

def manual(path=MANUAL):
    """Linhas do CSV manual já preenchidas (indexador válido e taxa)."""
    if not os.path.exists(path): return pd.DataFrame(columns=['papel', 'indexador', 'taxa_emissao', 'vencimento', 'pu_par', 'vna'])
    m = pd.read_csv(path, dtype=str).rename(columns={'codigo': 'papel'})
    for c in ('pu_par', 'vna'):
        if c not in m: m[c] = np.nan
        m[c] = m[c].map(_num)
    m['taxa_emissao'] = m.taxa_emissao.map(_num)
    return m[m.indexador.isin(INDEXADORES) & m.taxa_emissao.notna()].reset_index(drop=True)

def junta(publico, m):
    """Cadastro por papel (índice): o manual vale sobre o público. Colunas indexador, taxa_emissao, vencimento, fonte."""
    a = publico[publico.indexador.astype(str).isin(INDEXADORES)].assign(fonte='cadastro público (CVM/B3)')
    b = m.assign(fonte='cadastro manual')
    cols = ['papel', 'indexador', 'taxa_emissao', 'vencimento', 'pu_par', 'vna', 'fonte']
    x = pd.concat([v.reindex(columns=cols) for v in (a, b) if len(v)] or [pd.DataFrame(columns=cols)])
    return x.drop_duplicates('papel', keep='last').set_index('papel')

# ------------------------------------------------------------------ coleta
def _baixa(url, destino):
    if not os.path.exists(destino):
        with urllib.request.urlopen(urllib.request.Request(url, headers=juros.AGENTE), timeout=300) as r: b = r.read()
        if b[:2] != b'PK': raise fontes.SemDado(f'resposta que não é um zip: {url[:80]}')
        os.makedirs(os.path.dirname(destino), exist_ok=True)
        with open(destino + '.tmp', 'wb') as h: h.write(b)
        os.replace(destino + '.tmp', destino)
    with open(destino, 'rb') as h: return h.read()

def baixa_cvm(base, data, codigos):
    d = pd.Timestamp(data); partes = []
    for t in ('cri', 'cra'):
        for ano in ([d.year - 1, d.year] if d.month <= 3 else [d.year]):
            b = _baixa(URL_CVM.format(T=t.upper(), t=t, ano=ano), os.path.join(base, 'raw', 'securit', f'cvm_{t}_{ano}_{d:%Y-%m-%d}.zip'))
            partes.append(le_cvm(b, t, ano, codigos, f'{d:%Y-%m-%d}'))
    x = pd.concat(partes, ignore_index=True).sort_values(['papel', 'cvm_ref']).drop_duplicates('papel', keep='last')
    if not len(x): raise fontes.SemDado('nenhum dos códigos no informe mensal')
    return x.reset_index(drop=True)

def baixa_isin(base, data, isins):
    d = pd.Timestamp(data); destino = os.path.join(base, 'raw', 'securit', f'isin_{d:%Y-%m-%d}.zip')
    if not os.path.exists(destino):
        with urllib.request.urlopen(urllib.request.Request(f'{URL_ISIN}/GetTextDownload/', headers=juros.AGENTE), timeout=120) as r: i = json.loads(r.read())['geralPt']['id']
        _baixa(f'{URL_ISIN}/GetFileDownload/{base64.b64encode(str(i).encode()).decode()}', destino)
    with zipfile.ZipFile(destino) as z, z.open('NUMERACA.TXT') as h: x = le_isin(io.TextIOWrapper(h, encoding='latin-1'), isins)
    if not len(x): raise fontes.SemDado('nenhum dos ISINs na base da B3')
    return x

def carrega(base, data, codigos, log=print, esperas=fontes.ESPERAS):
    """Cadastro dos códigos (índice papel): manual sobre público. Grava o que as fontes disseram em saida/historico/; em falha, usa o gravado dentro da tolerância de fontes.py."""
    codigos = sorted(set(codigos)); m = manual()
    f = os.path.join(base, 'saida', 'historico', ARQUIVO)
    if not codigos: return junta(pd.DataFrame(columns=COLUNAS), m)
    def gravado(cols, col_data):
        if not os.path.exists(f): return None
        v = pd.read_csv(f).dropna(subset=[col_data])
        return (v[cols].drop_duplicates(cols[0]), v[col_data].max()) if len(v) else None
    try:
        C = fontes.busca('cvm_securit', lambda: baixa_cvm(base, data, codigos), lambda: gravado(COLUNAS_CVM, 'cvm_ref'), data_ref=data, data_dado=lambda t: t.cvm_ref.max(), esperas=esperas, log=log)[0]
        I = fontes.busca('b3_isin', lambda: baixa_isin(base, data, C['isin'].dropna()), lambda: gravado(COLUNAS_ISIN, 'isin_data'), data_ref=data, data_dado=lambda t: t.isin_data.max(),
                         esperas=esperas, log=log)[0]
    except fontes.FonteDegradada as e:
        log(f'AVISO: cadastro público de CRI/CRA indisponível ({e}); só o manual'); return junta(pd.DataFrame(columns=COLUNAS), m)
    T = combina(C, I)
    os.makedirs(os.path.dirname(f), exist_ok=True); T.sort_values('papel').to_csv(f, index=False)
    log(f'cadastro de CRI/CRA sem índice na ANBIMA: {len(codigos)} códigos; {int((T.indexador != "").sum())} pelas fontes públicas; {len(m)} no CSV manual')
    return junta(T, m)

def sem_indice(cri):
    """Códigos da ANBIMA com 'Índice / Correção' em branco."""
    return [] if cri is None else sorted(set(cri.papel[(cri.indexador == 'outro') & (cri.indice.astype(str).str.strip() == '')]))
