"""Negócios do mercado secundário de debêntures, CRI e CRA: tabela pública "Negociação consolidada" do Boletim Diário da B3 (uma linha por papel, dia de liquidação e classificação,
com quantidade, preços mínimo/médio/máximo, número de negócios e volume). O acesso público guarda cerca de 18 meses. Acumula em saida/historico/negocios_b3.parquet e registra a
conferência de cada dia em negocios_b3_coleta.csv (a API informa só o total de páginas de todos os instrumentos, não o de papéis por tipo: a conferência é a página seguinte à
parada, que não pode ter DEB, CRI nem CRA)."""
import json, os, urllib.request
import pandas as pd
import fontes
from aplicacoes import juros

URL = 'https://arquivos.b3.com.br/bdi/table/ConsolidatedRecords/{d}/{d}/{pagina}/{n}?sort=InstrumentCode&order=desc'
ARQUIVO = 'negocios_b3.parquet'
LOG_COLETA = 'negocios_b3_coleta.csv'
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
    """Todos os negócios de DEB, CRI e CRA do dia. A tabela vem ordenada por tipo de instrumento, do maior para o menor: depois de passar de 'CRA' (os CCBs, a grande maioria
    das linhas, ficam para trás) lê mais uma página para conferir; se ela ainda tiver DEB, CRI ou CRA, a parada estava errada e todas as páginas são lidas. Página vazia antes
    do total informado é erro. attrs['coleta']: a conferência do dia."""
    data = pd.Timestamp(data); partes = []; p = 1; lidas = 0; parou = False; sem_parada = False; sobra = set()
    while True:
        t = fontes.tenta(lambda: pagina(data, p), esperas, nome='B3 negócios')
        x = le(t); paginas = t.get('pageCount') or 0
        i = [c['name'] for c in t['columns']].index('InstrumentCode'); tipos = [v[i] for v in t['values']]
        if not tipos:
            if p <= paginas: raise fontes.SemDado(f'coleta incompleta de {data:%d/%m/%Y}: página {p} de {paginas} vazia')
            break
        lidas = p
        if len(x): partes.append(x)
        if parou:      # página de conferência (e as seguintes, se ela reprovou a parada)
            if not sem_parada and not len(x): break
            sem_parada = True; sobra |= set(x.papel)
        if p >= paginas: break
        if not parou and tipos == sorted(tipos, reverse=True) and tipos[-1] < min(TIPOS): parou = True
        p += 1
    if not partes: raise fontes.SemDado(f'sem negócios de {data:%d/%m/%Y}')
    out = pd.concat(partes, ignore_index=True)
    n = out.groupby('tipo').papel.nunique()
    out.attrs['coleta'] = dict(data=f'{data:%Y-%m-%d}', paginas_lidas=lidas, paginas_api=paginas, linhas=len(out), papeis_deb=int(n.get('DEB', 0)), papeis_cri=int(n.get('CRI', 0)),
                               papeis_cra=int(n.get('CRA', 0)), papeis_apos_parada=len(sobra), status='parada reprovada: lidas todas as páginas' if sobra else 'ok')
    return out

def _caminho(base): return os.path.join(base, 'saida', 'historico', ARQUIVO)

def datas(base):
    f = _caminho(base)
    return set(pd.read_parquet(f, columns=['data']).data) if os.path.exists(f) else set()

def _le_log(base):
    f = os.path.join(base, 'saida', 'historico', LOG_COLETA)
    return pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=['data'])

def atualiza(base, hoje=None, janela=JANELA, log=print, baixa=baixa_dia):
    """Acrescenta os dias úteis encerrados da janela que faltam (o dia corrente fica para a rodada seguinte) e confere os já gravados que ainda não têm conferência: se a nova
    coleta tiver mais papéis, o dia é substituído. Grava o log de coleta. Falha de um dia só gera aviso."""
    from aplicacoes import historico, preco
    hoje = pd.Timestamp(hoje or pd.Timestamp.today()).normalize(); tem = datas(base); feitos = set(_le_log(base).data); novas, falhas, linhas = [], [], []
    for d in pd.bdate_range(end=hoje - pd.Timedelta(days=1), periods=janela + 5):
        dia = f'{d:%Y-%m-%d}'
        if (dia in tem and dia in feitos) or int(preco.du(d, d + pd.Timedelta(days=1))) == 0: continue
        try:
            t = baixa(d); info = dict(t.attrs.get('coleta') or dict(status='ok')); t = t[t.data == dia]
            if not len(t): continue
            coletados = t.papel.nunique(); antes = 0
            if dia in tem:
                velho = pd.read_parquet(_caminho(base)); antes = velho.papel[velho.data == dia].nunique()
                if coletados > antes:
                    velho[velho.data != dia].to_parquet(_caminho(base), index=False); historico.acrescenta(_caminho(base), t); info['status'] = 'dia completado'
                elif coletados < antes: info['status'] = 'coleta com menos papéis que o gravado (mantido o gravado)'
            elif historico.acrescenta(_caminho(base), t): novas.append(dia)
            linhas.append(dict(info, data=dia, papeis_coletados=coletados, papeis_gravados_antes=antes, coletado_em=f'{pd.Timestamp.now():%Y-%m-%d %H:%M}'))
        except Exception as e: falhas.append(f'{dia} ({type(e).__name__})')
    if linhas:
        novo = pd.DataFrame(linhas); velho = _le_log(base)
        L = (pd.concat([velho, novo], ignore_index=True) if len(velho) else novo).drop_duplicates('data', keep='last').sort_values('data')
        os.makedirs(os.path.dirname(_caminho(base)), exist_ok=True)
        L.to_csv(os.path.join(base, 'saida', 'historico', LOG_COLETA), index=False)
        ruins = [f'{x["data"]} ({x["status"]})' for x in linhas if x['status'] != 'ok']
        if ruins: log('AVISO: coleta B3: ' + ', '.join(ruins))
    if falhas: log('AVISO: B3 sem coleta ou conferência para (nova tentativa na próxima rodada): ' + ', '.join(falhas))
    log(f'histórico de negócios B3 (DEB, CRI, CRA): dias novos {len(novas)}; conferidos {len(linhas)}; acumulado {len(datas(base))} dias')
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
