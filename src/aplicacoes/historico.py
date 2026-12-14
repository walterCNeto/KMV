"""Histórico das taxas indicativas de debêntures e da ETTJ da ANBIMA (e, pela rodada diária, das taxas de CRI/CRA e dos negócios da B3), que só ficam cerca de 5 dias úteis no acesso público. Chamado pela rodada diária (run_all.py) depois das
verificações de qualidade: baixa os dias que faltam, confere e acrescenta a saida/historico/anbima_debentures.parquet e anbima_ettj.parquet. Não calibra nada.
Falha de download ou dado reprovado só gera aviso. Uso: python src/aplicacoes/historico.py <pasta do repo>."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aplicacoes import debentures as db, juros
import fontes

JANELA = 7             # dias úteis para trás: cobre a janela pública e rodadas perdidas
MIN_PAPEIS = 100       # papéis com taxa indicativa num arquivo válido
FRACAO_TAXA = 0.5
ARQ_DEB, ARQ_ETTJ = 'anbima_debentures.parquet', 'anbima_ettj.parquet'
PARAMS = ['b1', 'b2', 'b3', 'b4', 'l1', 'l2']

def confere_debentures(t):
    """Motivo da reprovação, ou '' se o arquivo serve."""
    n = int(t.taxa_indicativa.notna().sum())
    if n < MIN_PAPEIS: return f'só {n} papéis com taxa (mínimo {MIN_PAPEIS})'
    if n / len(t) < FRACAO_TAXA: return f'só {n / len(t):.0%} dos papéis com taxa'
    if t.papel.duplicated().any(): return 'papel repetido'
    return ''

def confere_ettj(pre, ipca):
    for nome, p in (('pré', pre), ('IPCA', ipca)):
        v = juros.svensson(p, np.array([0.5, 1.0, 5.0]))
        if not (np.isfinite(v).all() and (v > -0.05).all() and (v < 1).all()): return f'curva {nome} fora da faixa plausível'
    return ''

def acrescenta(path, novo):
    """Junta por data: uma data já gravada não muda nem duplica. Retorna True se algo foi gravado."""
    velho = pd.read_parquet(path) if os.path.exists(path) else None
    if velho is not None: novo = novo[~novo.data.isin(set(velho.data))]
    if not len(novo): return False
    out = novo if velho is None else pd.concat([velho, novo], ignore_index=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'; out.sort_values('data', kind='stable').reset_index(drop=True).to_parquet(tmp, index=False); os.replace(tmp, path)
    return True

def _datas(path): return set(pd.read_parquet(path, columns=['data']).data) if os.path.exists(path) else set()

def completa_debentures(base):
    """Dias gravados antes de o histórico guardar PU, % do PU par e data de repactuação: completa a partir do arquivo em raw/, se ainda existir."""
    path = os.path.join(base, 'saida', 'historico', ARQ_DEB)
    if not os.path.exists(path): return
    D = pd.read_parquet(path); falta = sorted(D.data[D.pu.isna()].unique()) if 'pu' in D else sorted(D.data.unique()); mudou = False
    for dia in falta:
        arq = os.path.join(base, 'raw', 'debentures', f'db{pd.Timestamp(dia):%y%m%d}.txt')
        if not os.path.exists(arq): continue
        t = db.le_anbima(open(arq, encoding='latin-1').read()); D = pd.concat([D[D.data != dia], t.assign(data=dia)], ignore_index=True); mudou = True
    if mudou: D.sort_values('data', kind='stable').reset_index(drop=True).to_parquet(path, index=False)

def baixa_debentures(base, d):
    arq = juros.baixa(db.URL_ANBIMA.format(d=d), os.path.join(base, 'raw', 'debentures', f'db{d:%y%m%d}.txt'), valida=lambda b: b.count(b'@') > 100, timeout=40)
    return db.le_anbima(open(arq, encoding='latin-1').read())

def baixa_ettj(base, d):
    arq = juros.baixa(juros.URL_ANBIMA, os.path.join(base, 'raw', 'curvas', f'ettj_{d:%Y-%m-%d}.csv'), dict(Idioma='PT', Dt_Ref=f'{d:%d/%m/%Y}', saida='csv'), lambda b: b'PREFIXADOS;' in b, timeout=40)
    texto = open(arq, encoding='latin-1').read()
    if not texto.startswith(f'{d:%d/%m/%Y};'): raise ValueError(f'ETTJ de outra data no arquivo de {d:%d/%m/%Y}')
    return juros.le_ettj(texto)

def atualiza(base, hoje=None, janela=JANELA, log=print):
    """Baixa e acrescenta os dias da janela que ainda não estão no histórico. Nunca levanta exceção por falha de um dia. Retorna {'debentures': [...], 'ettj': [...]} com as datas novas."""
    hist = os.path.join(base, 'saida', 'historico'); hoje = pd.Timestamp(hoje or pd.Timestamp.today()).normalize()
    pd_, pe = os.path.join(hist, ARQ_DEB), os.path.join(hist, ARQ_ETTJ); novas = dict(debentures=[], ettj=[]); falhas = []
    completa_debentures(base)
    for d in pd.bdate_range(end=hoje, periods=janela):
        dia = f'{d:%Y-%m-%d}'
        for tipo, path in (('debentures', pd_), ('ettj', pe)):
            try:
                if dia in _datas(path): continue
                if tipo == 'debentures':
                    t = baixa_debentures(base, d); motivo = confere_debentures(t)
                    novo = t.assign(data=dia)[['data'] + list(t.columns)]
                else:
                    pre, ipca = baixa_ettj(base, d); motivo = confere_ettj(pre, ipca)
                    novo = pd.DataFrame([[dia, 'pre', *pre], [dia, 'ipca', *ipca]], columns=['data', 'curva'] + PARAMS)
                if motivo: log(f'AVISO: ANBIMA {tipo} de {dia} reprovado: {motivo}'); continue
                if acrescenta(path, novo): novas[tipo].append(dia)
            except Exception as e:
                falhas.append(f'{tipo} {dia} ({type(e).__name__})')
    if falhas: log('AVISO: ANBIMA sem dado para: ' + ', '.join(falhas) + ' (feriado, ainda não publicado, fora da janela pública ou falha de rede)')
    log(f'histórico ANBIMA: dias novos de debêntures {novas["debentures"]}, de ETTJ {novas["ettj"]}; acumulado {len(_datas(pd_))} e {len(_datas(pe))} dias')
    return novas

def carrega(base):
    """{Timestamp: (taxas, curva)} dos dias que têm os dois no histórico."""
    hist = os.path.join(base, 'saida', 'historico'); pd_, pe = os.path.join(hist, ARQ_DEB), os.path.join(hist, ARQ_ETTJ)
    if not (os.path.exists(pd_) and os.path.exists(pe)): return {}
    D, C = pd.read_parquet(pd_), pd.read_parquet(pe); C = C.set_index(['data', 'curva'])[PARAMS]; out = {}
    for dia, t in D.groupby('data'):
        if (dia, 'pre') in C.index and (dia, 'ipca') in C.index:
            out[pd.Timestamp(dia)] = (t.drop(columns='data').reset_index(drop=True), juros.curva_de_params(tuple(C.loc[(dia, 'pre')]), tuple(C.loc[(dia, 'ipca')]), pd.Timestamp(dia)))
    return out

def registra_fontes(base, hoje=None):
    """Status das fontes ANBIMA na rodada diária, pela data mais recente acumulada."""
    from aplicacoes import cri_cra
    from aplicacoes import negocios, titulos
    for fonte, arq in (('anbima_titulos', titulos.ARQ_TAXAS), ('anbima_debentures', ARQ_DEB), ('anbima_ettj', ARQ_ETTJ), ('anbima_cri_cra', cri_cra.HISTORICO), ('b3_negocios', negocios.ARQUIVO)):
        d = _datas(os.path.join(base, 'saida', 'historico', arq))
        if not d: fontes.registra(fonte, 'falha', mensagem='nenhum dia gravado', base=base); continue
        lag = fontes.defasagem(fonte, max(d), hoje); ok = lag <= 1
        status = 'ok' if ok else 'contingência' if lag <= fontes.TOLERANCIA[fonte][0] else 'falha'
        fontes.registra(fonte, status, max(d), hoje, '' if ok else 'sem arquivo novo da ANBIMA', base=base)

if __name__ == '__main__':
    from aplicacoes import cri_cra, negocios, titulos
    atualiza(sys.argv[1]); titulos.atualiza(sys.argv[1]); cri_cra.atualiza(sys.argv[1], esperas=fontes.ESPERAS); negocios.atualiza(sys.argv[1]); registra_fontes(sys.argv[1])
