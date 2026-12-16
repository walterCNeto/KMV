"""CRI e CRA: taxas indicativas públicas da ANBIMA (CSV dos últimos 5 dias úteis, com o nome do devedor em 'Risco de Crédito' e sem CNPJ), casamento do devedor por nome
(cri_cra_devedores.csv tem prioridade) e tranches por cópula gaussiana (credrisk cap. 11) para estruturas com subordinação (cri_cra_estruturas.csv). Sem cronograma público, o
papel é precificado pelo fluxo equivalente na duration (preco.bullet). Lastro pulverizado, sem devedor identificável, fica fora com flag."""
import io, os, re, urllib.request
import numpy as np, pandas as pd
import fontes
import literatura as lt
from aplicacoes import debentures as db, grupos, juros

URL = 'https://www.anbima.com.br/pt_br/anbima/TaxasCriCraExport/exportarCSV?filtroTermo=&filtroData='
AQUI = os.path.dirname(os.path.abspath(__file__))
DEVEDORES = os.path.join(AQUI, 'cri_cra_devedores.csv')
ESTRUTURAS = os.path.join(AQUI, 'cri_cra_estruturas.csv')
HISTORICO = 'anbima_cri_cra.parquet'
RHO_PADRAO = 0.20      # correlação de ativos do lastro (parâmetro)

def le(texto):
    d = pd.read_csv(io.StringIO(texto), sep=';', dtype=str, index_col=False, quoting=3); d.columns = [c.strip() for c in d.columns]
    col = lambda ini: d[next(c for c in d.columns if c.startswith(ini))].fillna('').str.strip()
    out = pd.DataFrame(dict(data=pd.to_datetime(col('Data de'), format='%d/%m/%Y', errors='coerce').dt.strftime('%Y-%m-%d'), devedor=col('Risco de'), securitizadora=col('Emissor'),
                            serie=col('S'), emissao=col('Emiss'), papel=col('C'), vencimento=pd.to_datetime(col('Vencimento'), format='%d/%m/%Y', errors='coerce'),
                            indice=col('ndice') if any(c.startswith('ndice') for c in d.columns) else col(next(c for c in d.columns if 'ndice' in c)),
                            taxa_indicativa=col('Taxa Indicativa').map(db.numero), pu=col('PU').map(db.numero), pct_par=col('% PU').map(db.numero), duration_anos=col('Duration').map(db.numero) / 252))
    v = out.vencimento; out['vencimento'] = v.where(v < pd.Timestamp.max.floor('D')).astype('datetime64[ns]')      # 31/12/9999 (sem vencimento) fica vazio
    out['indexador'] = out.indice.map(db.indexador)
    return out.dropna(subset=['data']).reset_index(drop=True)

def confere(t):
    n = int(t.taxa_indicativa.notna().sum())
    return '' if n >= 50 else f'só {n} papéis com taxa indicativa'

def baixa(esperas=()):
    def chama():
        req = urllib.request.Request(URL, headers=juros.AGENTE)
        with urllib.request.urlopen(req, timeout=120) as r: t = le(r.read().decode('latin-1'))
        if confere(t): raise fontes.SemDado(confere(t))
        return t
    return fontes.tenta(chama, esperas, nome='ANBIMA CRI/CRA')

def atualiza(base, t=None, log=print, esperas=()):
    """Acrescenta as datas novas a saida/historico/anbima_cri_cra.parquet (o público guarda 5 dias úteis)."""
    from aplicacoes import historico
    try: t = baixa(esperas) if t is None else t
    except Exception as e: log(f'AVISO: ANBIMA CRI/CRA sem dado novo ({e!r:.100})'); return None
    path = os.path.join(base, 'saida', 'historico', HISTORICO)
    novas = sorted(set(t.data) - historico._datas(path))
    if novas: historico.acrescenta(path, t)
    log(f'histórico ANBIMA CRI/CRA: dias novos {novas}; acumulado {len(historico._datas(path))} dias')
    return t

def carrega(base, data, log=print, esperas=fontes.ESPERAS):
    """Papéis da data-base (ou do último dia disponível até ela); em falha, o histórico dentro da tolerância."""
    d = f'{pd.Timestamp(data):%Y-%m-%d}'
    def ate(t):
        t = t[t.data <= d]
        if not len(t): raise fontes.SemDado(f'sem CRI/CRA até {d}')
        return t[t.data == t.data.max()].reset_index(drop=True)
    def chama():
        t = atualiza(base, baixa(), log); x = ate(t)
        if fontes.defasagem('anbima_cri_cra', x.data.iloc[0], d) > 0: raise fontes.SemDado(f'o arquivo público ainda não tem {d}')
        return x
    def reserva():
        f = os.path.join(base, 'saida', 'historico', HISTORICO)
        if not os.path.exists(f): return None
        x = ate(pd.read_parquet(f)); return x, x.data.iloc[0]
    return fontes.busca('anbima_cri_cra', chama, reserva, data_ref=d, esperas=esperas, log=log)[0]

# ------------------------------------------------------------------ devedor
def chave(nome):
    """Nome sem acento, pontuação, forma societária e numeração de série ('SLC AGRÍCOLA II' -> 'SLC AGRICOLA')."""
    s = re.sub(r'[^A-Z0-9 ]+', ' ', grupos.normaliza(nome).replace('S/A', ' ').replace('S.A', ' '))
    s = re.sub(r'\b(SA|S|A|LTDA|CIA|COMPANHIA|EM RECUPERACAO JUDICIAL)\b', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return re.sub(r'( (I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII))+$', '', s)

def mapa_nomes(fontes_nomes):
    """{chave: cnpj} de listas (nome, cnpj) em ordem de prioridade."""
    m = {}
    for nomes, cnpjs in fontes_nomes:
        for n, c in zip(nomes, cnpjs):
            if isinstance(n, str) and isinstance(c, str) and len(re.sub(r'\D', '', c)) == 14 and chave(n): m.setdefault(chave(n), re.sub(r'\D', '', c))
    return m

def casa(t, mapa, manual=DEVEDORES):
    """Acrescenta cnpj_emissor e origem_devedor ('manual', 'nome' ou '')."""
    M = pd.read_csv(manual, dtype=str) if os.path.exists(manual) else pd.DataFrame(columns=['devedor', 'cnpj'])
    man = {chave(a): re.sub(r'\D', '', b) for a, b in zip(M.devedor, M.cnpj) if isinstance(b, str)}
    k = t.devedor.map(chave)
    t = t.assign(cnpj_emissor=k.map(man).astype(object)); t['origem_devedor'] = np.where(t.cnpj_emissor.notna(), 'manual', '')
    m = t.cnpj_emissor.isna(); t.loc[m, 'cnpj_emissor'] = k[m].map(mapa); t.loc[m & t.cnpj_emissor.notna(), 'origem_devedor'] = 'nome'
    return t

# ------------------------------------------------------------------ estruturas com subordinação
def tranches(lastro, estrutura, rho=RHO_PADRAO):
    """Perda esperada por tranche (fração do nominal da tranche) sobre a carteira de lastro, cópula gaussiana de um fator no limite granular (credrisk cap. 11).
    lastro: DataFrame(ead, pd, lgd), PD no horizonte do papel. estrutura: DataFrame(tranche, attach, detach)."""
    w = lastro.ead / lastro.ead.sum()
    lgd = float(np.sum(w * lastro.lgd)); pd_ = float(np.sum(w * lastro.lgd * lastro.pd) / lgd)
    rho = float(np.clip(rho, 1e-10, 1 - 1e-10))
    T = lt.tranches_gaussiana(min(max(pd_, 1e-10), 1 - 1e-10), rho, lgd, estrutura)
    return T.assign(pd_lastro=pd_, lgd_lastro=lgd, rho=rho)
