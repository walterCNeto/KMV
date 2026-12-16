"""Companhias com ações listadas em uma data, a partir das FCA da CVM (valor mobiliário: ações ON/PN e units negociadas em Bolsa, com início e fim de negociação).
Serve para limitar o painel histórico às companhias que tinham ações negociáveis na data do balanço."""
import io, os, zipfile
import pandas as pd
import cvm_zip

TIPOS = ('Ações Ordinárias', 'Ações Preferenciais', 'Units')
URL = 'https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/FCA/DADOS/fca_cia_aberta_{ano}.zip'

def le_fca(raw, ano_ini, ano_fim, recente_desde):
    """Valores mobiliários em Bolsa (ações e units) das FCA de ano_ini a ano_fim (cnpj, ticker, referencia, inicio, fim). O zip de um ano antigo só é baixado se faltar."""
    F = []
    for ano in range(ano_ini, ano_fim + 1):
        try: zp, _ = cvm_zip.obtem_zip(URL.format(ano=ano), os.path.join(raw, 'zips', f'fca_cia_aberta_{ano}.zip'), recente=ano >= recente_desde)
        except Exception as e: print(f'AVISO: FCA {ano} não baixada ({e!r:.80})'); continue
        z = zipfile.ZipFile(zp); nome = next(n for n in z.namelist() if n.endswith(f'valor_mobiliario_{ano}.csv'))
        v = pd.read_csv(z.open(nome), sep=';', encoding='latin1', dtype=str)
        F.append(v[(v.Mercado == 'Bolsa') & v.Valor_Mobiliario.isin(TIPOS)].rename(columns={'CNPJ_Companhia': 'cnpj', 'Codigo_Negociacao': 'ticker', 'Data_Referencia': 'referencia',
                                                                                          'Data_Inicio_Negociacao': 'inicio', 'Data_Fim_Negociacao': 'fim'})[['cnpj', 'ticker', 'referencia', 'inicio', 'fim']])
    return pd.concat(F, ignore_index=True) if F else pd.DataFrame(columns=['cnpj', 'ticker', 'referencia', 'inicio', 'fim'])

def intervalos(F):
    """Intervalo de negociação por (cnpj, ticker): do primeiro início ao fim declarado na FCA mais recente em que aparece; sem fim declarado, vale até 1 ano depois da
    última FCA em que o papel aparece (papel que sai da FCA deixa de contar)."""
    F = F.copy()
    for c in ('referencia', 'inicio', 'fim'): F[c] = pd.to_datetime(F[c], errors='coerce')
    F['ticker'] = F.ticker.fillna('?')
    ult = F.sort_values(['referencia', 'fim'], kind='mergesort', na_position='last').drop_duplicates(['cnpj', 'ticker'], keep='last').set_index(['cnpj', 'ticker'])      # empate na mesma FCA: vence o registro em aberto, depois o fim mais tardio
    ini = F.groupby(['cnpj', 'ticker']).inicio.min()
    out = pd.DataFrame({'inicio': ini, 'fim': ult.fim.where(ult.fim.notna(), ult.referencia + pd.Timedelta(days=365))}).reset_index()
    out['inicio'] = out.inicio.fillna(pd.Timestamp('1900-01-01'))
    return out

def listada_em(cnpjs, datas, I, cancelamento=None):
    """Série booleana: a companhia tinha ação negociável na data (algum papel com inicio ≤ data ≤ fim) e não estava cancelada (cancelamento: Series cnpj -> data)."""
    X = pd.DataFrame({'cnpj': list(cnpjs), 'data': pd.to_datetime(list(datas))}); X['i'] = range(len(X))
    m = X.merge(I, on='cnpj'); m = m[(m.inicio <= m.data) & (m.data <= m.fim)]
    ok = pd.Series(False, index=range(len(X))); ok[m.i.unique()] = True
    if cancelamento is not None:
        canc = pd.to_datetime(X.cnpj.map(cancelamento), errors='coerce'); ok &= (canc.isna() | (canc >= X.data)).values
    return ok.values
