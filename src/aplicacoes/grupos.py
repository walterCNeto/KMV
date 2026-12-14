"""Suporte de grupo por regra, sobre a cadeia de controle do FRE (posição acionária da própria companhia e participações em sociedades das controladoras).
forte: controle > 50% e (fiança ou garantia do controlador na escritura, ou setor regulado: energia, saneamento, concessão rodoviária ou ferroviária); moderado: controle > 50% sem
isso; nenhum: demais. O arquivo de características do SND não tem campo de fiança/garantia do controlador, então na prática 'forte' sai só do setor (ou de grupos.csv).
O controlador é a primeira companhia da cadeia que está no KMV. As linhas de grupos.csv (decisões manuais) têm prioridade sobre a regra."""
import io, os, re, unicodedata, zipfile
import pandas as pd
import cvm_zip
from aplicacoes import curvas as cv

URL_FRE = 'https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/FRE/DADOS/fre_cia_aberta_{ano}.zip'
MIN_CONTROLE = 50.0
SETOR_REGULADO = re.compile(r'ENERGIA ELETRICA|SANEAMENTO')
NOME_REGULADO = re.compile(r'ENERGI|ELETRIC|TRANSMIS|SANEAMENTO|\bAGUAS\b|ESGOTO|RODOVI|AUTOPISTA|ECOVIAS|FERROVI|\bMALHA\b|\bMETRO')
COLUNAS = ['cnpj_emissor', 'cnpj_controlador', 'suporte', 'fonte', 'emissor', 'controlador', 'ticker_emissor']

def normaliza(s):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().upper()).strip()

def raiz(c): return re.sub(r'\D', '', str(c))[:8] if pd.notna(c) else ''

def setor_regulado(nome, setor):
    return bool(SETOR_REGULADO.search(normaliza(setor or '')) or NOME_REGULADO.search(normaliza(nome or '')))

def nivel(pct, nome, setor, fianca=False):
    if not pct > MIN_CONTROLE: return 'nenhum'
    return 'forte' if fianca or setor_regulado(nome, setor) else 'moderado'

def le_fre(base, anos):
    """(posição acionária, participações em sociedades) da entrega mais recente de cada companhia."""
    P, S = [], []
    for ano in anos:
        zp, _ = cvm_zip.obtem_zip(URL_FRE.format(ano=ano), os.path.join(base, 'raw', 'zips', f'fre_cia_aberta_{ano}.zip'), recente=True)
        z = zipfile.ZipFile(zp)
        for L, nome in ((P, 'posicao_acionaria'), (S, 'participacao_sociedade')):
            L.append(pd.read_csv(z.open(f'fre_cia_aberta_{nome}_{ano}.csv'), sep=';', encoding='latin1', dtype=str, on_bad_lines='skip'))
    out = []
    for L in (P, S):
        d = pd.concat(L, ignore_index=True)
        d['_v'] = pd.to_numeric(d.Versao, errors='coerce')
        ult = d.sort_values(['Data_Referencia', '_v']).drop_duplicates('CNPJ_Companhia', keep='last')[['CNPJ_Companhia', 'Data_Referencia', '_v']]
        out.append(d.merge(ult, on=['CNPJ_Companhia', 'Data_Referencia', '_v']))
    return out[0], out[1]

def controladores(posicao, participacoes):
    """{raiz da companhia: (raiz do controlador, % , nome do controlador, via)}: acionista direto com mais de 50% das ON; sem ele, a controladora que a declara com mais de 50%."""
    out = {}
    s = participacoes.assign(pct=pd.to_numeric(participacoes.Participacao_Emissor, errors='coerce'), f=participacoes.CNPJ.map(raiz), m=participacoes.CNPJ_Companhia.map(raiz))
    s = s[(s.pct > MIN_CONTROLE) & (s.f.str.len() == 8) & (s.f != s.m)].sort_values('pct')      # entre várias declarantes, a de maior participação (a mãe direta)
    for x in s.itertuples(): out[x.f] = (x.m, float(x.pct), x.Nome_Companhia, 'FRE: participação em sociedades da controladora')
    p = posicao[posicao.ID_Acionista_Relacionado.isna()]
    p = p.assign(pct=pd.to_numeric(p.Percentual_Acao_Ordinaria_Circulacao, errors='coerce'), f=p.CNPJ_Companhia.map(raiz), m=p.CPF_CNPJ_Acionista.where(p.CPF_CNPJ_Acionista.str.len() == 18).map(raiz))
    for x in p[(p.pct > MIN_CONTROLE) & (p.m.str.len() == 8) & (p.f != p.m)].itertuples(): out[x.f] = (x.m, float(x.pct), x.Acionista, 'FRE: posição acionária')
    return out

def cadeia(r, ctl, no_kmv, max_passos=6):
    """Sobe a cadeia até a primeira companhia do KMV: (raiz no KMV, menor % do caminho, caminho) ou None."""
    pct, caminho, visto = 100.0, [], {r}
    for _ in range(max_passos):
        if r not in ctl: return None
        m, p, nome, via = ctl[r]
        if m in visto: return None
        visto.add(m); pct = min(pct, p); caminho.append(f'{nome} ({p:.1f}%)')
        if m in no_kmv: return m, pct, ' <- '.join(caminho)
        r = m
    return None

def aplica_regra(emissores, ctl, E0, setores, fiancas=()):
    """emissores: DataFrame (cnpj, nome). E0: companhias do KMV. setores: {raiz: setor CVM}. Uma linha por emissor com controlador no KMV."""
    kmv = {raiz(c): (c, t, e, s) for c, t, e, s in zip(E0.cnpj, E0.ticker, E0.empresa, E0.setor)}
    linhas = []
    for x in emissores.itertuples():
        r = raiz(x.cnpj)
        if len(r) != 8: continue
        a = cadeia(r, ctl, set(kmv) - {r})
        if a is None: continue
        m, pct, caminho = a; c, _, empresa, setor_ctl = kmv[m]
        setor = setores.get(r) or setor_ctl
        sup = nivel(pct, x.nome, setor, r in fiancas)
        linhas.append(dict(cnpj_emissor=re.sub(r'\D', '', x.cnpj).zfill(14), cnpj_controlador=re.sub(r'\D', '', c), suporte=sup,
                           fonte=f'regra (FRE): {caminho}', emissor=x.nome, controlador=empresa, ticker_emissor=kmv[r][1] if r in kmv else ''))
    return pd.DataFrame(linhas, columns=COLUNAS)

def mescla(regra, manual):
    """As linhas de grupos.csv substituem as da regra para o mesmo emissor (raiz do CNPJ)."""
    g = regra[~regra.cnpj_emissor.map(raiz).isin(set(manual.cnpj_emissor.map(raiz)))]
    return pd.concat([manual, g], ignore_index=True).drop_duplicates('cnpj_emissor').reset_index(drop=True)

def cadastro(base):
    c = pd.read_csv(os.path.join(base, 'raw', 'cad_cia_aberta.csv'), sep=';', encoding='latin1', dtype=str)
    return c.sort_values('DT_REG').drop_duplicates('CNPJ_CIA', keep='last')

def gera(base, data, emissores, E0, manual=None):
    """Grupos da data-base: regra sobre o FRE + grupos.csv."""
    ano = pd.Timestamp(data).year
    ctl = controladores(*le_fre(base, (ano - 1, ano)))
    cad = cadastro(base); setores = {raiz(c): s for c, s in zip(cad.CNPJ_CIA, cad.SETOR_ATIV) if isinstance(s, str)}
    return mescla(aplica_regra(emissores, ctl, E0, setores), cv.carrega_grupos() if manual is None else manual)
