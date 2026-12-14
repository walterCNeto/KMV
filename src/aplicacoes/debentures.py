"""Debêntures: taxas indicativas do mercado secundário (ANBIMA, arquivo diário db<AAMMDD>.txt) e características do SND (debentures.com.br: CNPJ do emissor, espécie, Lei 12.431,
spread de emissão). Cache em raw/debentures/. Converte a taxa indicativa em spread de crédito efetivo anual (base 252) sobre a curva livre de risco do mesmo indexador na duration."""
import io, os, re
import numpy as np, pandas as pd
from aplicacoes import juros

URL_ANBIMA = 'https://www.anbima.com.br/informacoes/merc-sec-debentures/arqs/db{d:%y%m%d}.txt'
URL_SND = 'https://www.debentures.com.br/exploreosnd/consultaadados/emissoesdedebentures/caracteristicas_e.asp?tip_deb=publicas&op_exc=Nada'
OVERRIDE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'emissores_override.csv')
ESPECIES = {'quirografária': 'quirografaria', 'real': 'garantia_real', 'flutuante': 'flutuante', 'subordinada': 'subordinada'}

def numero(x):
    """'1.234,56%' -> 1234.56; vazio, '--' e 'N/D' -> nan."""
    m = re.search(r'-?\d[\d\.]*(,\d+)?', str(x))
    return float(m.group(0).replace('.', '').replace(',', '.')) if m else float('nan')

def indexador(texto):
    """Indexador do papel a partir da coluna 'Índice/Correção' da ANBIMA: 'DI+', '%DI', 'IPCA+', 'PRE' ou 'outro'."""
    t = str(texto).upper().strip()
    if re.match(r'^DI\s*\+', t): return 'DI+'
    if re.search(r'%\s*(DO\s+)?DI\b', t): return '%DI'
    if re.match(r'^IPCA\s*\+', t): return 'IPCA+'
    if t.startswith('PREFIX'): return 'PRE'
    return 'outro'

def spread_credito(idx, taxa, T, curva):
    """Spread efetivo anual (decimal) sobre a curva do indexador no prazo T (anos). taxa: indicativa em % (spread no DI+, percentual no %DI, taxa real no IPCA+, nominal no PRE)."""
    x = taxa / 100.0
    if not np.isfinite(x) or not np.isfinite(T) or T <= 0: return float('nan')
    if idx == 'DI+': return x
    if idx == '%DI':
        i = float(curva.pre(T)); d = (1 + i) ** (1 / 252) - 1
        return (1 + d * x) ** 252 / (1 + i) - 1
    if idx == 'IPCA+': return float('nan') if curva.ipca is None else (1 + x) / (1 + float(curva.ipca(T))) - 1
    if idx == 'PRE': return (1 + x) / (1 + float(curva.pre(T))) - 1
    return float('nan')

def le_anbima(texto):
    linhas = texto.splitlines(); h = next(i for i, l in enumerate(linhas) if l.count('@') > 5)
    d = pd.read_csv(io.StringIO('\n'.join(linhas[h:])), sep='@', dtype=str, quoting=3)
    d = d.iloc[:, [0, 1, 2, 3, 6, 12]]; d.columns = ['papel', 'nome', 'vencimento', 'indice', 'taxa', 'duration']
    d = d.dropna(subset=['papel', 'indice']).copy(); d['papel'] = d.papel.str.strip()
    d['indexador'] = d.indice.map(indexador); d['taxa_indicativa'] = d.taxa.map(numero); d['duration_anos'] = d.duration.map(numero) / 252.0
    d['nome'] = d.nome.str.replace(r'\s*\(\*+\)', '', regex=True).str.strip()
    return d[['papel', 'nome', 'vencimento', 'indice', 'indexador', 'taxa_indicativa', 'duration_anos']].reset_index(drop=True)

def le_snd(texto):
    linhas = texto.splitlines(); h = next(i for i, l in enumerate(linhas) if l.startswith('Codigo do Ativo'))
    d = pd.read_csv(io.StringIO('\n'.join(linhas[h:])), sep='\t', dtype=str, quoting=3, index_col=False, on_bad_lines='skip')
    d.columns = [c.strip() for c in d.columns]
    d = d.apply(lambda s: s.str.strip())
    out = pd.DataFrame(dict(papel=d['Codigo do Ativo'], emissor=d['Empresa'], cnpj_emissor=d['CNPJ'].fillna('').str.replace(r'\D', '', regex=True), situacao=d['Situacao'],
                            especie=d['Garantia/Especie'].str.lower().map(ESPECIES), incentivada=d['Deb. Incent. (Lei 12.431)'].str.upper().eq('S'),
                            spread_emissao=d['Juros Criterio Novo - Taxa'].map(numero)))
    col = lambda c: d[c] if c in d else pd.Series('', index=d.index)
    out['amortizacao'] = np.where(col('Tipo de Amortizacao').fillna('-').isin(['-', '']), 'bullet', 'amortiza')
    out['resgate_antecipado'] = col('Resgate Antecipado').fillna('').str.upper().eq('S')
    out['cnpj_emissor'] = [c.zfill(14) if c else '' for c in out.cnpj_emissor]
    out = out.assign(_o=(out.situacao != 'Registrado').astype(int)).sort_values('_o', kind='stable').drop_duplicates('papel')
    return out.drop(columns='_o').reset_index(drop=True)

def baixa_dados(base, data, log=print):
    """(taxas, características do SND, fonte). Sem a ANBIMA não há taxa de mercado: usa o spread de emissão do SND, com flag (indexador 'emissão')."""
    cache = os.path.join(base, 'raw', 'debentures'); d = pd.Timestamp(data)
    snd = le_snd(open(juros.baixa(URL_SND, os.path.join(cache, f'snd_{d:%Y-%m-%d}.txt'), valida=lambda b: b'Codigo do Ativo' in b, timeout=600), encoding='latin-1').read())
    try:
        arq = juros.baixa(URL_ANBIMA.format(d=d), os.path.join(cache, f'db{d:%y%m%d}.txt'), valida=lambda b: b.count(b'@') > 100)
        return le_anbima(open(arq, encoding='latin-1').read()), snd, f'ANBIMA mercado secundário de {d:%d/%m/%Y} + SND'
    except Exception as e:
        log(f'AVISO: ANBIMA debêntures indisponível ({e!r:.100}); usando spread de emissão do SND')
        v = snd[(snd.situacao == 'Registrado') & snd.spread_emissao.notna()]
        T = pd.DataFrame(dict(papel=v.papel, nome=v.emissor, vencimento='', indice='emissão', indexador='emissão', taxa_indicativa=v.spread_emissao, duration_anos=np.nan))
        return T, snd, 'SND (spread de emissão; sem mercado secundário)'

def monta(taxas, snd, curva, E, override=OVERRIDE):
    """Uma linha por papel com taxa: características, spread de mercado e o emissor do KMV (E: cnpj) casado pela raiz de 8 dígitos do CNPJ. override: CSV (papel, cnpj) que corrige o
    CNPJ do SND; None desliga."""
    cols = [c for c in ('papel', 'emissor', 'cnpj_emissor', 'especie', 'incentivada', 'amortizacao', 'resgate_antecipado') if c in snd]
    d = taxas.merge(snd[cols], on='papel', how='left')
    if override:
        o = pd.read_csv(override, dtype=str).set_index('papel').cnpj
        d['cnpj_emissor'] = d.papel.map(o).fillna(d.cnpj_emissor)
    d['emissor'] = d.emissor.fillna(d.nome); d['incentivada'] = d.incentivada.fillna(False).astype(bool)
    d['spread_mercado'] = [spread_credito(i, t, T, curva) for i, t, T in zip(d.indexador, d.taxa_indicativa, d.duration_anos)]
    raiz = lambda s: s.fillna('').str.replace(r'\D', '', regex=True).str[:8]
    extra = [c for c in ('suporte', 'ticker_ctl') if c in E]      # suporte de grupo (curvas.efetivos)
    k = E.assign(raiz=raiz(E.cnpj)).drop_duplicates('raiz')[['raiz', 'cnpj', 'ticker', 'empresa', 'setor', 'grau', 'em_default'] + extra].rename(columns={'cnpj': 'cnpj_kmv'})
    d['raiz'] = raiz(d.cnpj_emissor)
    d = d.merge(k[k.raiz.str.len() == 8], on='raiz', how='left').drop(columns=['raiz', 'nome'])
    d['em_default'] = d.em_default.fillna(False).astype(bool)
    return d
