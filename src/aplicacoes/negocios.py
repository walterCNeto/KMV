"""Negócios do mercado secundário de debêntures, CRI e CRA: tabela pública "Negociação consolidada" do Boletim Diário da B3 (uma linha por papel, dia de liquidação e classificação,
com quantidade, preços mínimo/médio/máximo, número de negócios e volume). O acesso público guarda cerca de 18 meses. Acumula em saida/historico/negocios_b3.parquet."""
import json, os, urllib.request
import pandas as pd
import fontes
from aplicacoes import juros

URL = 'https://arquivos.b3.com.br/bdi/table/ConsolidatedRecords/{d}/{d}/{pagina}/{n}?sort=InstrumentCode&order=desc'
ARQUIVO = 'negocios_b3.parquet'
TIPOS = ('DEB', 'CRI', 'CRA')
POR_PAGINA = 1000      # máximo aceito pelo servidor
JANELA = 30            # dias úteis mantidos em dia a cada rodada
COLUNAS = ['data', 'liquidacao', 'papel', 'tipo', 'quantidade', 'pu_min', 'pu_medio', 'pu_max', 'n_negocios', 'volume', 'classe']
CAMPOS = dict(data='TradeDate', liquidacao='SettlementDt', papel='TckrSymb', tipo='InstrumentCode', quantidade='Quantity', pu_min='Minimum', pu_medio='Average', pu_max='Maximum',
              n_negocios='NumberOfTrades', volume='Volume', classe='BusinessClass')

def le(tabela):
    """Linhas de debêntures, CRI e CRA de uma página da tabela."""
    nomes = [c['name'] for c in tabela['columns']]
    d = pd.DataFrame(tabela['values'], columns=nomes)
    d = d[d.InstrumentCode.isin(TIPOS)]
    out = pd.DataFrame({k: d[v] for k, v in CAMPOS.items()})
    for c in ('data', 'liquidacao'): out[c] = out[c].astype(str).str[:10]
    for c in ('quantidade', 'pu_min', 'pu_medio', 'pu_max', 'n_negocios', 'volume'): out[c] = pd.to_numeric(out[c], errors='coerce')
    out['papel'] = out.papel.astype(str).str.strip(); out['classe'] = out.classe.fillna('').astype(str)
    return out[COLUNAS]

def _pagina(data, pagina):
    req = urllib.request.Request(URL.format(d=f'{data:%Y-%m-%d}', pagina=pagina, n=POR_PAGINA), data=b'{}', headers={**juros.AGENTE, 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as r: return json.loads(r.read())['table']

def baixa_dia(data, pagina=_pagina, esperas=()):
    """Todos os negócios de DEB, CRI e CRA do dia. A tabela vem ordenada por tipo de instrumento, do maior para o menor: lê as páginas até passar de 'CRA' (os CCBs, a grande
    maioria das linhas, ficam para trás). Se o servidor não ordenar, lê todas as páginas."""
    data = pd.Timestamp(data); partes = []; p = 1
    while True:
        t = fontes.tenta(lambda: pagina(data, p), esperas, nome='B3 negócios')
        x = le(t)
        if len(x): partes.append(x)
        i = [c['name'] for c in t['columns']].index('InstrumentCode'); tipos = [v[i] for v in t['values']]
        passou = bool(tipos) and tipos == sorted(tipos, reverse=True) and tipos[-1] < min(TIPOS)
        if not tipos or passou or p >= (t.get('pageCount') or 0): break
        p += 1
    if not partes: raise fontes.SemDado(f'sem negócios de {data:%d/%m/%Y}')
    return pd.concat(partes, ignore_index=True)

def _caminho(base): return os.path.join(base, 'saida', 'historico', ARQUIVO)

def datas(base):
    f = _caminho(base)
    return set(pd.read_parquet(f, columns=['data']).data) if os.path.exists(f) else set()

def atualiza(base, hoje=None, janela=JANELA, log=print, baixa=baixa_dia):
    """Acrescenta os dias úteis encerrados da janela que faltam (o dia corrente fica para a rodada seguinte). Falha de um dia só gera aviso."""
    from aplicacoes import historico, preco
    hoje = pd.Timestamp(hoje or pd.Timestamp.today()).normalize(); tem = datas(base); novas, falhas = [], []
    for d in pd.bdate_range(end=hoje - pd.Timedelta(days=1), periods=janela + 5):
        dia = f'{d:%Y-%m-%d}'
        if dia in tem or int(preco.du(d, d + pd.Timedelta(days=1))) == 0: continue
        try:
            t = baixa(d); t = t[t.data == dia]
            if len(t) and historico.acrescenta(_caminho(base), t): novas.append(dia)
        except Exception as e: falhas.append(f'{dia} ({type(e).__name__})')
    if falhas: log('AVISO: B3 sem negócios para: ' + ', '.join(falhas))
    log(f'histórico de negócios B3 (DEB, CRI, CRA): dias novos {len(novas)}; acumulado {len(datas(base))} dias')
    return novas

def carrega(base, data, log=print):
    """Negócios até a data-base (inclusive); em falha, o gravado dentro da tolerância de src/fontes.py (acima dela, FonteDegradada)."""
    d = f'{pd.Timestamp(data):%Y-%m-%d}'
    def ate():
        t = pd.read_parquet(_caminho(base)); t = t[t.data <= d]
        if not len(t): raise fontes.SemDado(f'sem negócios até {d}')
        return t.reset_index(drop=True)
    def chama():
        atualiza(base, pd.Timestamp(data) + pd.Timedelta(days=1), log=log)
        t = ate()
        if fontes.defasagem('b3_negocios', t.data.max(), d) > 0: raise fontes.SemDado(f'a B3 ainda não publicou {d}')
        return t
    def reserva():
        t = ate(); return t, t.data.max()
    return fontes.busca('b3_negocios', chama, reserva, data_ref=d, data_dado=lambda t: t.data.max(), esperas=(), log=log)[0]
