"""Títulos públicos federais (LTN, NTN-F, NTN-B, LFT): referência de consistência do motor de preço.
Fontes públicas da ANBIMA (janela de ~5 dias úteis, acumulada em saida/historico/anbima_titulos_publicos.parquet e anbima_vna.parquet): taxas indicativas e PU (ms<AAMMDD>.txt) e
VNA da NTN-B (IPCA, com a projeção da ANBIMA) e da LFT (Selic).
(a) PU à taxa indicativa pelas regras oficiais: base 252, du/252 truncado na 14ª casa; LTN e PU final truncados na 6ª; fluxos da NTN-F arredondados na 9ª e da NTN-B na 10ª;
cotação da NTN-B e da LFT truncada na 4ª (% do VNA).
(b) Preço pela ETTJ (pré para LTN e NTN-F, real para NTN-B): taxa implícita × taxa indicativa, por vértice."""
import os, urllib.parse, urllib.request
import numpy as np, pandas as pd
from scipy.optimize import brentq
import fontes
from aplicacoes import juros, preco

URL_TAXAS = 'https://www.anbima.com.br/informacoes/merc-sec/arqs/ms{d:%y%m%d}.txt'
URL_VNA = 'https://www.anbima.com.br/informacoes/vna/vna-down.asp'
ARQ_TAXAS, ARQ_VNA = 'anbima_titulos_publicos.parquet', 'anbima_vna.parquet'
TITULOS = ('LTN', 'NTN-F', 'NTN-B', 'LFT')
CUPOM_NTNF = 48.80885          # 1000 × (1,10^0,5 − 1), 5 casas
CUPOM_NTNB = 2.956301          # 100 × (1,06^0,5 − 1), 6 casas
TOL_BP = 0.01

def trunca(x, casas): return float(np.floor(x * 10 ** casas + 1e-7) / 10 ** casas)

def _num(x): return float(x.replace('.', '').replace(',', '.'))

def le_taxas(texto):
    linhas = []
    for l in texto.splitlines():
        c = l.split('@')
        if c[0] not in TITULOS or len(c) < 9: continue
        d = lambda x: f'{pd.Timestamp(x):%Y-%m-%d}'
        linhas.append(dict(data=d(c[1]), titulo=c[0], selic=c[2], emissao=d(c[3]), vencimento=d(c[4]), taxa=_num(c[7]), pu=_num(c[8])))
    return pd.DataFrame(linhas)

def le_vna(texto, data):
    linhas = []
    for l in texto.splitlines():
        c = l.split(';')
        if c[0] not in ('NTN-B', 'LFT') or len(c) < 4: continue
        linhas.append(dict(data=f'{pd.Timestamp(data):%Y-%m-%d}', titulo=c[0], vna=_num(c[2]), indice=_num(c[3]), ref=c[4].strip() if len(c) > 4 else ''))
    return pd.DataFrame(linhas)

def baixa_taxas(base, d):
    d = pd.Timestamp(d)
    arq = juros.baixa(URL_TAXAS.format(d=d), os.path.join(base, 'raw', 'titulos', f'ms{d:%y%m%d}.txt'), valida=lambda b: b.count(b'@') > 100, timeout=40)
    return le_taxas(open(arq, encoding='latin-1').read())

def baixa_vna(base, d):
    d = pd.Timestamp(d); f = os.path.join(base, 'raw', 'titulos', f'vna_{d:%Y-%m-%d}.txt')
    if not os.path.exists(f):
        corpo = urllib.parse.urlencode(dict(Idioma='PT', saida='txt', Data=f'{d:%d%m%Y}', Dt_Ref=f'{d:%d/%m/%Y}')).encode()
        with urllib.request.urlopen(urllib.request.Request(URL_VNA, data=corpo, headers=juros.AGENTE), timeout=60) as r: b = r.read()
        if b'NTN-B;' not in b: raise fontes.SemDado(f'sem VNA de {d:%d/%m/%Y}')
        os.makedirs(os.path.dirname(f), exist_ok=True); open(f, 'wb').write(b)
    return le_vna(open(f, encoding='latin-1').read(), d)

def atualiza(base, hoje=None, janela=7, log=print):
    """Acrescenta os dias da janela que ainda não estão no histórico (falha de um dia não levanta exceção). Devolve as datas novas."""
    from aplicacoes import historico
    hist = os.path.join(base, 'saida', 'historico'); hoje = pd.Timestamp(hoje or pd.Timestamp.today()).normalize(); novas = []
    for d in pd.bdate_range(end=hoje, periods=janela):
        dia = f'{d:%Y-%m-%d}'
        for arq, baixa in ((ARQ_TAXAS, baixa_taxas), (ARQ_VNA, baixa_vna)):
            path = os.path.join(hist, arq)
            if dia in historico._datas(path): continue
            try:
                t = baixa(base, d)
                if len(t) and set(t.data) == {dia} and historico.acrescenta(path, t) and arq == ARQ_TAXAS: novas.append(dia)
            except Exception: pass      # dia não publicado ou fora da janela pública
    log(f'histórico ANBIMA de títulos públicos: dias novos {novas}; acumulado {len(historico._datas(os.path.join(hist, ARQ_TAXAS)))} dias')
    return novas

def carrega(base, data, log=print, esperas=fontes.ESPERAS):
    """(taxas, VNA) da data-base, ou dos últimos gravados dentro da tolerância."""
    hist = os.path.join(base, 'saida', 'historico'); d = pd.Timestamp(data); dia = f'{d:%Y-%m-%d}'
    def do_historico(exato):
        a, b = os.path.join(hist, ARQ_TAXAS), os.path.join(hist, ARQ_VNA)
        if not (os.path.exists(a) and os.path.exists(b)): return None
        T, V = pd.read_parquet(a), pd.read_parquet(b); ds = sorted(x for x in set(T.data) & set(V.data) if x <= dia)
        if not ds or (exato and ds[-1] != dia): return None
        return (T[T.data == ds[-1]].reset_index(drop=True), V[V.data == ds[-1]].reset_index(drop=True)), pd.Timestamp(ds[-1])
    def chama():
        x = do_historico(True)
        if x is None:
            fontes.tenta(lambda: atualiza(base, d, log=lambda *a: None), esperas, nome='títulos públicos ANBIMA'); x = do_historico(True)
        if x is None: raise fontes.SemDado(f'títulos públicos de {d:%d/%m/%Y} não publicados')
        return x[0]
    return fontes.busca('anbima_titulos', chama, lambda: do_historico(False), data_ref=d, esperas=(), log=log)[0]

# ------------------------------------------------------------------ preço
def fluxos(titulo, data, vencimento):
    """(datas, pagamentos) posteriores à data: NTN-F em R$ (principal 1000); NTN-B em % do VNA; LTN 1000; LFT 100 (% do VNA)."""
    data, venc = pd.Timestamp(data), pd.Timestamp(vencimento)
    if titulo == 'LTN': return [venc], [1000.0]
    if titulo == 'LFT': return [venc], [100.0]
    ds = [venc]
    while ds[-1] - pd.DateOffset(months=6) > data: ds.append(venc - pd.DateOffset(months=6 * len(ds)))
    cupom, principal = (CUPOM_NTNF, 1000.0) if titulo == 'NTN-F' else (CUPOM_NTNB, 100.0)
    return ds, [cupom + (principal if x == venc else 0.0) for x in ds]

def _expoente(data, d): return trunca(int(preco.du(data, d)) / 252, 14)

def pu_oficial(titulo, data, vencimento, taxa, vna=None):
    """PU pelas regras oficiais. taxa em % a.a.; vna: NTN-B e LFT."""
    ds, cf = fluxos(titulo, data, vencimento); i = taxa / 100; t = [_expoente(data, x) for x in ds]
    if titulo == 'LTN': return trunca(cf[0] / (1 + i) ** t[0], 6)
    if titulo == 'NTN-F': return trunca(sum(round(c / (1 + i) ** e, 9) for c, e in zip(cf, t)), 6)
    cot = trunca(sum(round(c / (1 + i) ** e, 10) for c, e in zip(cf, t)), 4) if titulo == 'NTN-B' else trunca(cf[0] / (1 + i) ** t[0], 4)
    return trunca(vna * cot / 100, 6)

def taxa_do_pu(titulo, data, vencimento, pu, vna=None):
    """Taxa (% a.a.) sem truncamentos que reproduz o PU."""
    ds, cf = fluxos(titulo, data, vencimento); t = np.array([_expoente(data, x) for x in ds]); cf = np.array(cf)
    base = 1.0 if titulo in ('LTN', 'NTN-F') else vna / 100
    return 100 * float(brentq(lambda i: base * float(np.sum(cf / (1 + i) ** t)) - pu, -0.3, 2.0, xtol=1e-14))

def preco_ettj(titulo, data, vencimento, curva, vna=None):
    """PU descontando cada fluxo na ETTJ (pré; real para a NTN-B)."""
    ds, cf = fluxos(titulo, data, vencimento); t = np.array([_expoente(data, x) for x in ds])
    f = curva.ipca if titulo == 'NTN-B' else curva.pre
    pv = float(np.sum(np.array(cf) * (1 + np.asarray(f(t), float)) ** -t))
    return pv if titulo in ('LTN', 'NTN-F') else vna * pv / 100

def confere(taxas, vna, curva):
    """Uma linha por título: PU calculado à taxa indicativa (erro em PU e em bps de taxa) e, para LTN, NTN-F e NTN-B, o preço pela ETTJ (erro em taxa)."""
    V = vna.set_index('titulo').vna; linhas = []
    for x in taxas.itertuples():
        v = V.get('NTN-B' if x.titulo == 'NTN-B' else 'LFT') if x.titulo in ('NTN-B', 'LFT') else None
        pu = pu_oficial(x.titulo, x.data, x.vencimento, x.taxa, v); du = int(preco.du(x.data, x.vencimento))
        ds, cf = fluxos(x.titulo, x.data, x.vencimento)
        # erro de taxa: variação do PU dividida pela sensibilidade do preço à taxa
        dur = max(du / 252, 1 / 252); sens = x.pu * dur / (1 + x.taxa / 100) * 1e-4
        r = dict(data=x.data, titulo=x.titulo, vencimento=x.vencimento, du=du, taxa=x.taxa, pu_anbima=x.pu, pu_calculado=pu, erro_pu=pu - x.pu, erro_bp=abs(pu - x.pu) / sens)
        if x.titulo != 'LFT':
            pe = preco_ettj(x.titulo, x.data, x.vencimento, curva, v)
            r.update(pu_ettj=pe, taxa_ettj=taxa_do_pu(x.titulo, x.data, x.vencimento, pe, v)); r['erro_ettj_bp'] = 100 * (r['taxa_ettj'] - x.taxa)
        linhas.append(r)
    return pd.DataFrame(linhas)
