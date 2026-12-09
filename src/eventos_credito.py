"""Base de eventos de crédito a partir dos dados abertos da CVM (IPE: fatos relevantes e comunicados).
Uso: python eventos_credito.py [<raiz do repo>]  ->  work/eventos_credito.csv (todos os documentos classificados)
                                                      saida/historico/defaults.csv (cnpj, data_evento, tipo, link)
Baixa ipe_cia_aberta_<ano>.zip de 2010 até o ano corrente (cache em raw/ipe/; o zip do ano corrente é renovado a cada 24 h), classifica o campo Assunto
por regras de texto de src/eventos_padroes.csv (acentos e caixa normalizados) e deriva os eventos de default. Falha de rede não interrompe o pipeline."""
import datetime as dt, io, os, re, sys, time, unicodedata, urllib.request, zipfile
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(AQUI)
URL = 'https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/IPE/DADOS/ipe_cia_aberta_{}.zip'
ANO0 = 2010
PADROES = os.path.join(AQUI, 'eventos_padroes.csv')
EXCLUIDAS = os.path.join(AQUI, 'eventos_empresas_excluidas.csv')  # regex (nome normalizado) de emissores fora da base (securitizadoras)
FONTES = os.path.join(AQUI, 'eventos_fontes.csv')  # categorias do IPE classificadas (atas/editais de assembleia e reuniões trazem pautas longas: ruído)
TIPOS_DEFAULT = ['pedido_rj', 'rec_extrajudicial', 'falencia', 'chapter_11', 'vencimento_antecipado', 'inadimplemento']
JANELA_DIAS = 365
COLS = ['CNPJ_Companhia', 'Nome_Companhia', 'Data_Entrega', 'Data_Referencia', 'Categoria', 'Tipo', 'Especie', 'Assunto', 'Link_Download']
SAIDA = ['cnpj', 'nome', 'data_entrega', 'data_referencia', 'categoria', 'tipo', 'especie', 'assunto', 'link']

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
            with urllib.request.urlopen(req, timeout=180) as r: dados = r.read()
            zipfile.ZipFile(io.BytesIO(dados)).testzip(); open(zp, 'wb').write(dados); print('baixado', ano)
        except Exception as e:
            print(f'AVISO: IPE {ano} não baixado ({type(e).__name__}: {e})')
            if not os.path.exists(zp): return pd.DataFrame(columns=COLS)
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
    D['categorias'] = [ '|'.join(classifica_texto(norm(a), padroes)) for a in D.assunto]
    return D[D.categorias != ''].sort_values(['data_entrega', 'cnpj']).reset_index(drop=True)

def defaults(E, tipos=TIPOS_DEFAULT, janela=JANELA_DIAS):
    """Primeira ocorrência por empresa de um tipo de default; ocorrências até `janela` dias do último default mantido pertencem ao mesmo episódio e são descartadas."""
    linhas = []
    for cnpj, g in E.assign(d=pd.to_datetime(E.data_entrega)).sort_values('d').groupby('cnpj'):
        ult = None
        for r in g.itertuples():
            tp = [t for t in r.categorias.split('|') if t in tipos]
            if not tp or (ult is not None and (r.d - ult).days <= janela): continue
            linhas.append(dict(cnpj=cnpj, data_evento=r.d.date().isoformat(), tipo=tp[0], link=r.link)); ult = r.d
    return pd.DataFrame(linhas, columns=['cnpj', 'data_evento', 'tipo', 'link'])

def principal(base=BASE, hoje=None):
    hoje = hoje or dt.date.today(); raw = os.path.join(base, 'raw', 'ipe')
    partes = [baixa(a, raw, hoje) for a in range(ANO0, hoje.year + 1)]
    D = pd.concat([p for p in partes if len(p)], ignore_index=True)
    D.columns = [dict(zip(COLS, SAIDA))[c] for c in D.columns]
    D = D.drop_duplicates(['cnpj', 'data_entrega', 'categoria', 'tipo', 'especie', 'assunto', 'link'])
    E = classifica(D)
    os.makedirs(os.path.join(base, 'work'), exist_ok=True); os.makedirs(os.path.join(base, 'saida', 'historico'), exist_ok=True)
    E.to_csv(os.path.join(base, 'work', 'eventos_credito.csv'), index=False, encoding='utf-8')
    F = defaults(E); F.to_csv(os.path.join(base, 'saida', 'historico', 'defaults.csv'), index=False, encoding='utf-8')
    print(f'IPE: {len(D)} documentos; {len(E)} classificados; {len(F)} defaults ({F.cnpj.nunique()} empresas)')
    return D, E, F

if __name__ == '__main__':
    principal(sys.argv[1] if len(sys.argv) > 1 else BASE)
