"""Base de eventos de crédito a partir dos dados abertos da CVM (IPE: fatos relevantes e comunicados).
Uso: python eventos_credito.py [<raiz do repo>]  ->  work/eventos_credito.csv (todos os documentos classificados)
                                                      saida/historico/defaults.csv (cnpj, data_evento, tipo, link)
Baixa ipe_cia_aberta_<ano>.zip de 2010 até o ano corrente (cache em raw/ipe/; o zip do ano corrente é renovado a cada 24 h), classifica o campo Assunto
por regras de texto de src/eventos_padroes.csv (acentos e caixa normalizados) e deriva os eventos de default. Falha de rede não interrompe o pipeline."""
import datetime as dt, io, os, re, sys, time, unicodedata, urllib.request, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fontes
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(AQUI)
URL = 'https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/IPE/DADOS/ipe_cia_aberta_{}.zip'
ANO0 = 2010
PADROES = os.path.join(AQUI, 'eventos_padroes.csv')
EXCLUIDAS = os.path.join(AQUI, 'eventos_empresas_excluidas.csv')  # regex (nome normalizado) de emissores fora da base (securitizadoras)
REVISAO = os.path.join(AQUI, 'eventos_revisao.csv')  # protocolo,decisao[incluir|excluir|data_corrigida],data,tipo,observacao: prioridade sobre as regras
FONTES = os.path.join(AQUI, 'eventos_fontes.csv')  # categorias do IPE classificadas (atas/editais de assembleia e reuniões trazem pautas longas: ruído)
TIPOS_DEFAULT = ['pedido_rj', 'rec_extrajudicial', 'falencia', 'chapter_11', 'vencimento_antecipado', 'inadimplemento']
JANELA_DIAS = 365
CAT_RJ = 'Informações de Companhias em Recuperação Judicial ou Extrajudicial'  # documentos desta categoria mantêm o episódio em curso
LIMITE_PALAVRA_COMUM = 25  # empresas distintas cujos assuntos usam a palavra
COLS = ['CNPJ_Companhia', 'Nome_Companhia', 'Data_Entrega', 'Data_Referencia', 'Categoria', 'Tipo', 'Especie', 'Assunto', 'Link_Download', 'Protocolo_Entrega']
SAIDA = ['cnpj', 'nome', 'data_entrega', 'data_referencia', 'categoria', 'tipo', 'especie', 'assunto', 'link', 'protocolo']

def norm(s):
    """Minúsculas, sem acentos, espaços colapsados."""
    s = re.sub(r'(?<=[A-Za-z])[\u00b8\u00b4`\u00a8~^](?=[A-Za-z])', '', str(s))  # acento solto da codificação quebrada: "Recuperac¸a~o" -> "recuperacao"
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode()
    return re.sub(r'\s+', ' ', s.lower()).strip()

def baixa(ano, raw, hoje=None):
    """DataFrame do ano (cache raw/ipe/ipe_cia_aberta_<ano>.zip, latin-1). Ano corrente: renova se o cache tem mais de 24 h; sem rede usa o cache."""
    hoje = hoje or dt.date.today(); os.makedirs(raw, exist_ok=True)
    zp = os.path.join(raw, f'ipe_cia_aberta_{ano}.zip')
    velho = not os.path.exists(zp) or (ano >= hoje.year and time.time() - os.path.getmtime(zp) > 86400)
    if velho:
        try:
            req = urllib.request.Request(URL.format(ano), headers={'User-Agent': 'kmv-pipeline', 'Cache-Control': 'no-cache'})
            def chama():
                with urllib.request.urlopen(req, timeout=180) as r: return r.read()
            dados = fontes.tenta(chama, nome=f'IPE {ano}')
            zipfile.ZipFile(io.BytesIO(dados)).testzip(); open(zp, 'wb').write(dados); print('baixado', ano)
        except Exception as e:
            print(f'AVISO: IPE {ano} não baixado ({type(e).__name__}: {e})')
            if not os.path.exists(zp): return pd.DataFrame(columns=COLS)
            d = dt.date.fromtimestamp(os.path.getmtime(zp))
            fontes.registra('cvm', 'contingência' if fontes.defasagem('cvm', d) <= fontes.TOLERANCIA['cvm'][0] else 'falha', d, mensagem=f'IPE {ano}: {type(e).__name__}')
    with zipfile.ZipFile(zp) as z:
        nome = next(n for n in z.namelist() if n.lower().endswith('.csv'))
        return pd.read_csv(z.open(nome), sep=';', encoding='latin-1', dtype=str, usecols=lambda c: c in COLS)

def carrega_padroes(path=PADROES):
    P = pd.read_csv(path, sep=';', dtype=str).fillna('')
    return [(r.categoria, re.compile(r.padrao), re.compile(r.excluir) if r.excluir else None) for r in P.itertuples()]

def classifica_texto(txt, padroes):
    """Categorias (ordem da tabela, sem repetição) de um assunto já normalizado: algum padrão casa e o de exclusão não."""
    cats = []
    for cat, pat, exc in padroes:
        if cat not in cats and pat.search(txt) and not (exc and exc.search(txt)): cats.append(cat)
    return cats

def classifica(D, padroes=None, fontes=None):
    """D com colunas padronizadas (SAIDA); devolve só os documentos das categorias do IPE em `fontes` com ao menos uma categoria de evento, com a coluna 'categorias' (separadas por '|')."""
    padroes = padroes or carrega_padroes()
    fontes = set(pd.read_csv(FONTES, dtype=str).categoria_ipe) if fontes is None else set(fontes)
    D = D[D.assunto.notna() & D.categoria.isin(fontes)].copy()
    ex = '|'.join(f'(?:{p})' for p in pd.read_csv(EXCLUIDAS, sep=';', dtype=str).padrao)
    D = D[~D.nome.map(norm).str.contains(ex, regex=True)]
    D['categorias'] = ['|'.join(classifica_texto(norm(a), padroes)) for a in D.assunto]
    return D[D.categorias != ''].sort_values(['data_entrega', 'cnpj']).reset_index(drop=True)

# ------------------------------------------------------------------ evento de terceiro
SUFIXOS = {'sa', 's', 'a', 'ltda', 'participacoes', 'participacao', 'holding', 'holdings', 'sociedade', 'anonima', 'em', 'recuperacao', 'judicial', 'extrajudicial',
           'falida', 'massa', 'de', 'e', 'do', 'da', 'dos', 'das', 'cia', 'companhia', 'grupo', 'ind', 'com', 'industria', 'comercio'}
GENERICAS = {'brasil', 'brasileira', 'brasileiro', 'nacional', 'energia', 'eletrica', 'eletricas', 'servicos', 'empreendimentos', 'imobiliarios', 'saude', 'banco', 'financeira',
             'seguros', 'minas', 'paulista', 'paulo', 'rio', 'sul', 'norte', 'centrais', 'sao', 'santa', 'novo', 'nova', 'vale', 'via', 'ser', 'lojas', 'distribuicao', 'investimentos',
             'participacoes', 'gerais', 'geral', 'global', 'internacional', 'educacao', 'transportes', 'telecomunicacoes', 'tecnologia', 'agro', 'petroleo', 'gas', 'agua', 'saneamento',
             'siderurgica', 'mineracao', 'metalurgica', 'textil', 'papel', 'celulose', 'alimentos', 'bebidas', 'construcao', 'engenharia', 'securitizadora', 'securitizacao'}
PARADAS = {'de', 'da', 'do', 'das', 'dos', 'em', 'um', 'no', 'na', 'se', 'ou', 'ao', 'as', 'os', 'e', 'a', 'o', 'por', 'com', 'que', 'sa'}

def tokens(t): return re.sub(r'[^a-z0-9]+', ' ', norm(t)).split()

def chaves_nome(nome):
    """Chaves de um nome de companhia: nome sem sufixos (S.A., Participações, em Recuperação...) e a primeira palavra, se específica."""
    tk = tokens(nome)
    while tk and tk[0] in SUFIXOS: tk = tk[1:]
    while tk and tk[-1] in SUFIXOS: tk = tk[:-1]
    ch = set()
    if tk and not (len(tk) == 1 and (tk[0] in GENERICAS or tk[0] in PARADAS)) and (len(tk) > 1 or len(tk[0]) >= 2): ch.add(' '.join(tk))
    if len(tk) > 1 and len(tk[0]) >= 4 and tk[0] not in GENERICAS and tk[0] not in PARADAS: ch.add(tk[0])
    return ch

def indice_nomes(base, D=None):
    """{chave: {cnpj}} do cadastro CVM (razão social, nome comercial), dos tickers de work/tickers.csv e dos nomes do IPE; vazio se não há cadastro."""
    idx = {}
    add = lambda k, c: idx.setdefault(k, set()).add(c)
    cad = os.path.join(base, 'raw', 'cad_cia_aberta.csv')
    if os.path.exists(cad):
        C = pd.read_csv(cad, sep=';', encoding='latin-1', dtype=str, usecols=['CNPJ_CIA', 'DENOM_SOCIAL', 'DENOM_COMERC'])
        for r in C.itertuples():
            for n in (r.DENOM_SOCIAL, r.DENOM_COMERC):
                if isinstance(n, str):
                    for k in chaves_nome(n): add(k, r.CNPJ_CIA)
    tk = os.path.join(base, 'work', 'tickers.csv')
    if os.path.exists(tk):
        for r in pd.read_csv(tk, dtype=str, usecols=['cnpj', 'ticker']).dropna().itertuples(): add(r.ticker.lower(), r.cnpj)
    if D is not None:
        for c, n in D[['cnpj', 'nome']].drop_duplicates().itertuples(index=False):
            for k in chaves_nome(n): add(k, c)
        # chave de uma só palavra usada nos assuntos de muitas empresas (plano, concessão, BNDES...) é palavra comum, não nome
        fontes = set(pd.read_csv(FONTES, dtype=str).categoria_ipe)
        S = D[D.categoria.isin(fontes) & D.assunto.notna()]
        freq = {}
        for c, a in zip(S.cnpj, S.assunto.drop_duplicates().index.map(S.assunto.get) if False else S.assunto):
            for t in set(tokens(a)): freq.setdefault(t, set()).add(c)
        for k in [k for k in idx if ' ' not in k and len(freq.get(k, ())) >= LIMITE_PALAVRA_COMUM and not re.search(r'\d', k)]: del idx[k]
    return idx

def eh_terceiro(txt, cnpj, idx):
    """True se o assunto (normalizado) cita outra companhia aberta do índice e não cita a própria (nome, nome curto) nem a "Companhia"."""
    tk = tokens(txt)
    citadas = {' '.join(tk[i:i + n]) for n in range(1, 6) for i in range(len(tk) - n + 1)} & idx.keys()
    if not citadas or any(cnpj in idx[k] for k in citadas) or {'companhia', 'emissora', 'cia'} & set(tk): return False
    return True

# ------------------------------------------------------------------ revisão manual, episódios e defaults
def revisao_manual(path=REVISAO):
    return pd.read_csv(path, dtype=str).fillna('') if os.path.exists(path) else pd.DataFrame(columns=['protocolo', 'decisao', 'data', 'tipo', 'observacao'])

def aplica_revisao(E, D, rev):
    """Revisão manual, com prioridade sobre as regras. incluir: o documento entra (mesmo que as regras o rejeitem ou o tratem como de terceiro) como default do `tipo` indicado
    (ou da categoria já atribuída); excluir: sai de qualquer contagem; data_corrigida: a data de entrega passa a ser `data`."""
    E = E.copy(); E['revisao'] = E.get('revisao', '')
    for r in rev.itertuples():
        if r.decisao not in ('incluir', 'excluir', 'data_corrigida'): raise ValueError(f'decisao inválida em eventos_revisao.csv: {r.decisao!r}')
        if not (E.protocolo == r.protocolo).any():
            if r.decisao == 'excluir': continue
            novo = D[D.protocolo == r.protocolo].copy()
            if novo.empty: print(f'AVISO: protocolo {r.protocolo} da revisão manual não encontrado no IPE'); continue
            novo['categorias'] = r.tipo; novo['terceiro'] = False; novo['revisao'] = ''; E = pd.concat([E, novo], ignore_index=True)
        m = E.protocolo == r.protocolo
        E.loc[m, 'revisao'] = r.decisao
        if r.decisao == 'incluir':
            E.loc[m, 'terceiro'] = False
            if r.tipo:
                E.loc[m, 'categorias'] = E.loc[m, 'categorias'].map(lambda c: c if r.tipo in c.split('|') else (c + '|' if c else '') + r.tipo)
        if r.decisao == 'data_corrigida': E.loc[m, 'data_entrega'] = r.data
    return E.sort_values(['data_entrega', 'cnpj']).reset_index(drop=True)

def episodios(E, tipos=TIPOS_DEFAULT, janela=JANELA_DIAS, atividade=None):
    """Coluna 'situacao': 'default' (abre um episódio), 'continuacao' (documento do episódio em curso) ou ''.
    Um default só abre episódio novo depois de um documento encerramento_rj ou de `janela` dias sem eventos da empresa. Terceiros e excluídos na revisão ficam de fora.
    `atividade` (cnpj, data_entrega): documentos de companhias em recuperação (IPE), mesmo sem categoria, que contam como atividade e mantêm o episódio aberto."""
    E = E.copy(); E['situacao'] = ''
    for c in ('terceiro', 'revisao'):
        if c not in E: E[c] = False if c == 'terceiro' else ''
    E['terceiro'] = E.terceiro.astype(str).str.lower().eq('true')
    d = pd.to_datetime(E.data_entrega)
    ativ = {c: pd.to_datetime(g.data_entrega).tolist() for c, g in atividade.groupby('cnpj')} if atividade is not None and len(atividade) else {}
    for cnpj, g in E.assign(d=d).sort_values('d', kind='stable').groupby('cnpj'):
        itens = [(r.d, 0, i, r) for i, r in g.iterrows()] + [(x, 1, None, None) for x in ativ.get(cnpj, [])]
        em, ult = False, None
        for dd, pseudo, i, r in sorted(itens, key=lambda t: (t[0], t[1])):
            if em and (dd - ult).days > janela: em = False
            if pseudo:
                if em: ult = dd
                continue
            if r.terceiro or r.revisao == 'excluir': continue
            cats = set(r.categorias.split('|'))
            if r.revisao == 'incluir' or (cats & set(tipos) and not em): E.at[i, 'situacao'] = 'default'; em = True
            elif em:
                E.at[i, 'situacao'] = 'continuacao'
                if 'encerramento_rj' in cats: em = False
            ult = dd
    return E

def defaults(E, tipos=TIPOS_DEFAULT, janela=JANELA_DIAS):
    """Eventos de default (cnpj, data_evento, tipo, link): documentos com situacao 'default' (ver `episodios`; terceiros e excluídos não contam)."""
    E = E if 'situacao' in E else episodios(E, tipos, janela)
    F = E[E.situacao == 'default']
    tp = F.categorias.map(lambda c: next(t for t in c.split('|') if t in tipos))
    return pd.DataFrame(dict(cnpj=F.cnpj, data_evento=F.data_entrega, tipo=tp, link=F.link)).sort_values(['cnpj', 'data_evento']).reset_index(drop=True)

PUBLICO = ['cnpj', 'nome', 'data_entrega', 'categorias', 'assunto', 'link', 'terceiro', 'situacao', 'revisao']

def principal(base=BASE, hoje=None):
    hoje = hoje or dt.date.today(); raw = os.path.join(base, 'raw', 'ipe')
    partes = [baixa(a, raw, hoje) for a in range(ANO0, hoje.year + 1)]
    D = pd.concat([p for p in partes if len(p)], ignore_index=True)
    D.columns = [dict(zip(COLS, SAIDA))[c] for c in D.columns]
    D = D.drop_duplicates(['cnpj', 'data_entrega', 'categoria', 'tipo', 'especie', 'assunto', 'link', 'protocolo'])
    E = classifica(D)
    idx = indice_nomes(base, D)
    if len(idx) > len(D[['cnpj']].drop_duplicates()): E['terceiro'] = [eh_terceiro(norm(a), c, idx) for a, c in zip(E.assunto, E.cnpj)]
    else: print('AVISO: sem cadastro CVM (raw/cad_cia_aberta.csv); eventos de terceiros não identificados'); E['terceiro'] = False
    E = episodios(aplica_revisao(E, D, revisao_manual()), atividade=D[D.categoria == CAT_RJ][['cnpj', 'data_entrega']])
    os.makedirs(os.path.join(base, 'work'), exist_ok=True); hist = os.path.join(base, 'saida', 'historico'); os.makedirs(hist, exist_ok=True)
    E.to_csv(os.path.join(base, 'work', 'eventos_credito.csv'), index=False, encoding='utf-8')
    P = E[PUBLICO].copy(); P['assunto'] = P.assunto.str.slice(0, 300)
    P.to_csv(os.path.join(hist, 'eventos_credito.csv'), index=False, encoding='utf-8')
    F = defaults(E); F.to_csv(os.path.join(hist, 'defaults.csv'), index=False, encoding='utf-8')
    print(f'IPE: {len(D)} documentos; {len(E)} classificados ({int(E.terceiro.sum())} de terceiros); {len(F)} defaults ({F.cnpj.nunique()} empresas)')
    return D, E, F

if __name__ == '__main__':
    principal(sys.argv[1] if len(sys.argv) > 1 else BASE)
