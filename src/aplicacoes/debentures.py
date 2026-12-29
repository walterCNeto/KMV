"""Debêntures: taxas indicativas do mercado secundário (ANBIMA, arquivo diário db<AAMMDD>.txt) e características do SND (debentures.com.br: CNPJ do emissor, espécie, Lei 12.431,
spread de emissão). Cache em raw/debentures/. Converte a taxa indicativa em spread de crédito efetivo anual (base 252) sobre a curva livre de risco do mesmo indexador na duration."""
import glob, io, os, re
import numpy as np, pandas as pd
import cnpj, fontes
from aplicacoes import juros

URL_ANBIMA = 'https://www.anbima.com.br/informacoes/merc-sec-debentures/arqs/db{d:%y%m%d}.txt'
URL_SND = 'https://www.debentures.com.br/exploreosnd/consultaadados/emissoesdedebentures/caracteristicas_e.asp?tip_deb=publicas&op_exc=Nada'
URL_AGENDA = 'https://www.debentures.com.br/exploreosnd/consultaadados/eventosfinanceiros/agenda_e.asp?op_exc=Nada&emissor=&ativo=&evento=&dt_ini={ini:%d/%m/%Y}&dt_fim=31/12/2070'
URL_PAGOS = 'https://www.debentures.com.br/exploreosnd/consultaadados/eventosfinanceiros/pudeeventos_e.asp?op_exc=Nada&emissor=&ativo=&dt_ini={ini:%d/%m/%Y}&dt_fim={fim:%d/%m/%Y}&Submit.x=1'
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

def taxa_de_spread(idx, s, T, curva):
    """Inverso de spread_credito: taxa na convenção da indicativa, em %, que dá o spread efetivo s (decimal) no prazo T."""
    if not np.isfinite(s) or not np.isfinite(T) or T <= 0: return float('nan')
    if idx == 'DI+': return 100 * s
    if idx == '%DI':
        i = float(curva.pre(T)); d = (1 + i) ** (1 / 252) - 1
        return 100 * (((1 + i) * (1 + s)) ** (1 / 252) - 1) / d
    if idx == 'IPCA+': return float('nan') if curva.ipca is None else 100 * ((1 + float(curva.ipca(T))) * (1 + s) - 1)
    if idx == 'PRE': return 100 * ((1 + float(curva.pre(T))) * (1 + s) - 1)
    return float('nan')

def le_anbima(texto):
    linhas = texto.splitlines(); h = next(i for i, l in enumerate(linhas) if l.count('@') > 5)
    d = pd.read_csv(io.StringIO('\n'.join(linhas[h:])), sep='@', dtype=str, quoting=3)
    d = d.iloc[:, [0, 1, 2, 3, 6, 12, 10, 11]]; d.columns = ['papel', 'nome', 'vencimento', 'indice', 'taxa', 'duration', 'pu_', 'par_']
    d['pu'] = d.pu_.map(numero); d['pct_par'] = d.par_.map(numero)
    d = d.dropna(subset=['papel', 'indice']).copy(); d['papel'] = d.papel.str.strip()
    d['indexador'] = d.indice.map(indexador); d['taxa_indicativa'] = d.taxa.map(numero); d['duration_anos'] = d.duration.map(numero) / 252.0
    d['nome'] = d.nome.str.replace(r'\s*\(\*+\)', '', regex=True).str.strip()
    return d[['papel', 'nome', 'vencimento', 'indice', 'indexador', 'taxa_indicativa', 'duration_anos', 'pu', 'pct_par']].reset_index(drop=True)

def le_snd(texto):
    linhas = texto.splitlines(); h = next(i for i, l in enumerate(linhas) if l.startswith('Codigo do Ativo'))
    d = pd.read_csv(io.StringIO('\n'.join(linhas[h:])), sep='\t', dtype=str, quoting=3, index_col=False, on_bad_lines='skip')
    d.columns = [c.strip() for c in d.columns]
    d = d.apply(lambda s: s.str.strip())
    out = pd.DataFrame(dict(papel=d['Codigo do Ativo'], emissor=d['Empresa'], cnpj_emissor=cnpj.limpa_serie(d['CNPJ']), situacao=d['Situacao'],
                            especie=d['Garantia/Especie'].str.lower().map(ESPECIES), incentivada=d['Deb. Incent. (Lei 12.431)'].str.upper().eq('S'),
                            spread_emissao=d['Juros Criterio Novo - Taxa'].map(numero)))
    col = lambda c: d[c] if c in d else pd.Series('', index=d.index)
    out['amortizacao'] = np.where(col('Tipo de Amortizacao').fillna('-').isin(['-', '']), 'bullet', 'amortiza')
    out['resgate_antecipado'] = col('Resgate Antecipado').fillna('').str.upper().eq('S')
    out['premio_resgate'] = col('Premio Criterio Novo - Taxa').map(numero)      # % sobre o PU par; nan ou 0 = sem prêmio
    # campos do fluxo de caixa (preco.py); ausentes em arquivos reduzidos
    data_ = lambda c: pd.to_datetime(col(c).where(col(c).astype(str).str.len() == 10), format='%d/%m/%Y', errors='coerce')
    vn = d.loc[:, [c for c in d.columns if c.startswith('Valor Nominal Atual')]]
    out['vne'] = col('Valor Nominal na Emissao').map(numero); out['vna'] = vn.iloc[:, 0].map(numero) if vn.shape[1] else np.nan
    out['data_vna'] = data_('Data Ult. VNA'); out['inicio_rentabilidade'] = data_('Data do Inicio da Rentabilidade'); out['data_vencimento'] = data_('Data de Vencimento')
    out['data_emissao'] = data_('Data de Emissao'); out['indice_snd'] = col('indice').fillna('')
    pct = col('Percentual Multiplicador/Rentabilidade').fillna('').astype(str).str.replace(r'^(\d+)\.(\d+)$', r'\1,\2', regex=True)      # alguns vêm com ponto decimal
    out['percentual_indice'] = pct.map(numero); out['juros_taxa'] = col('Juros Criterio Novo - Taxa').map(numero)
    out['juros_cada'] = col('Juros Criterio Novo - Cada').map(numero); out['juros_unidade'] = col('Juros Criterio Novo - Unidade').fillna('')
    out['juros_carencia'] = data_('Juros Criterio Novo - Carencia')
    out['juros_antigo'] = col('Juros Criterio Antigo do SND').fillna('').astype(str).str.extract(r'^\s*(\d+(?:[\.,]\d+)?)\s*%\s*a\.?a', expand=False).str.replace(',', '.').astype(float)      # '2.5% a.a 252 dias'
    out['qtd_emitida'] = col('Quantidade Emitida').map(numero); out['qtd_mercado'] = col('Quantidade em Mercado').map(lambda x: numero(str(x).lstrip('0') or '0'))
    out['volume_emissao'] = out.qtd_emitida * out.vne
    out['cnpj_emissor'] = [c.zfill(14) if c else '' for c in out.cnpj_emissor]
    out = out.assign(_o=(out.situacao != 'Registrado').astype(int)).sort_values('_o', kind='stable').drop_duplicates('papel')
    return out.drop(columns='_o').reset_index(drop=True)

def le_agenda(texto):
    """Agenda de eventos financeiros do SND (todos os papéis): data, papel, evento, tipo (base da amortização) e taxa/percentual."""
    linhas = texto.splitlines(); h = next(i for i, l in enumerate(linhas) if l.startswith('Data do Evento'))
    d = pd.read_csv(io.StringIO('\n'.join(linhas[h:])), sep='\t', dtype=str, quoting=3, index_col=False, on_bad_lines='skip')
    d.columns = [c.strip() for c in d.columns]
    return pd.DataFrame(dict(papel=d['Ativo'].str.strip(), data=pd.to_datetime(d['Data do Evento'], format='%d/%m/%Y', errors='coerce'), evento=d['Evento'].str.strip(),
                             tipo=d['Tipo'].fillna('').str.strip(), valor=d['Taxa/Percentual'].map(numero))).dropna(subset=['data'])

def _ultimo_arquivo(cache, prefixo, data):
    """(caminho, data) do arquivo <prefixo>_AAAA-MM-DD.txt mais recente até a data."""
    fs = sorted((m.group(1), f) for f in glob.glob(os.path.join(cache, f'{prefixo}_*.txt')) if (m := re.search(r'(\d{4}-\d{2}-\d{2})\.txt$', f)) and m.group(1) <= f'{data:%Y-%m-%d}')
    return (fs[-1][1], pd.Timestamp(fs[-1][0])) if fs else None

def _snd(cache, nome, url, data, valida, leitor, esperas, log):
    def chama(): return leitor(open(juros.baixa(url, os.path.join(cache, f'{nome}_{data:%Y-%m-%d}.txt'), valida=valida, timeout=600), encoding='latin-1').read())
    def reserva():
        u = _ultimo_arquivo(cache, nome, data)
        return None if u is None else (leitor(open(u[0], encoding='latin-1').read()), u[1])
    return fontes.busca('snd', chama, reserva, data_ref=data, esperas=esperas, log=log)[0]

MANUAL_SND = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'snd_manual.csv')      # papel, campo, valor, responsavel, data, justificativa: campo do cadastro do SND errado ou em branco
CAMPOS_MANUAL = ['papel', 'campo', 'valor', 'responsavel', 'data', 'justificativa']

def aplica_manual_snd(snd, data, path=MANUAL_SND):
    """Cadastro do SND com as correções manuais registradas até a data-base. Linha incompleta ou campo inexistente é erro: correção sem trilha não entra."""
    if not os.path.exists(path): return snd
    x = pd.read_csv(path, dtype=str).dropna(how='all')
    if not len(x): return snd
    ruins = x[CAMPOS_MANUAL].isna().any(axis=1) | ~x.campo.isin(snd.columns)
    if ruins.any(): raise ValueError(f'snd_manual.csv: linhas incompletas ou com campo inexistente: {", ".join(x.papel[ruins].fillna("?"))}')
    snd = snd.copy()
    for r in x[pd.to_datetime(x.data) <= pd.Timestamp(data)].itertuples():
        snd.loc[snd.papel == r.papel, r.campo] = float(r.valor) if pd.api.types.is_numeric_dtype(snd[r.campo]) else r.valor
    return snd

def baixa_dados(base, data, log=print, esperas=fontes.ESPERAS):
    """(taxas, características do SND, fonte) da data-base. Em falha usa o último dado gravado dentro da tolerância (src/fontes.py); acima dela, FonteDegradada."""
    cache = os.path.join(base, 'raw', 'debentures'); d = pd.Timestamp(data)
    snd = _snd(cache, 'snd', URL_SND, d, lambda b: b'Codigo do Ativo' in b, le_snd, esperas, log)
    def chama():
        arq = juros.baixa(URL_ANBIMA.format(d=d), os.path.join(cache, f'db{d:%y%m%d}.txt'), valida=lambda b: b.count(b'@') > 100, timeout=60)
        return le_anbima(open(arq, encoding='latin-1').read())
    def reserva():
        f = os.path.join(base, 'saida', 'historico', 'anbima_debentures.parquet')
        if not os.path.exists(f): return None
        H = pd.read_parquet(f); H = H[H.data <= f'{d:%Y-%m-%d}']
        if not len(H): return None
        return H[H.data == H.data.max()].drop(columns='data').reset_index(drop=True), pd.Timestamp(H.data.max())
    taxas, reg = fontes.busca('anbima_debentures', chama, reserva, data_ref=d, esperas=esperas, log=log)
    return taxas, aplica_manual_snd(snd, d), f'ANBIMA mercado secundário de {pd.Timestamp(reg["data_dado"]):%d/%m/%Y} + SND'

def baixa_agenda(base, data, log=print, esperas=fontes.ESPERAS):
    """Eventos futuros (a partir do dia seguinte à data-base) de todos os papéis do SND."""
    d = pd.Timestamp(data)
    return _snd(os.path.join(base, 'raw', 'debentures'), 'agenda', URL_AGENDA.format(ini=d + pd.Timedelta(days=1)), d, lambda b: b'Data do Evento' in b and len(b) > 100_000, le_agenda, esperas, log)

def le_pagos(texto):
    """'PU de Eventos' do SND: pagamentos já ocorridos (data, papel, evento, valor pago por unidade, liquidado)."""
    linhas = texto.splitlines(); h = next(i for i, l in enumerate(linhas) if l.startswith('Data\t'))
    d = pd.read_csv(io.StringIO('\n'.join(linhas[h:])), sep='\t', dtype=str, quoting=3, index_col=False, on_bad_lines='skip')
    d.columns = [' '.join(c.split()) for c in d.columns]
    out = pd.DataFrame(dict(data=pd.to_datetime(d['Data'], format='%d/%m/%Y', errors='coerce'), papel=d['Ativo'].str.strip(), evento=d['Tipo de Evento'].str.strip(),
                            valor=d['PU de Evento'].map(numero), liquidado=~d['Liquidação'].fillna('').str.upper().str.startswith('NÃO'),
                            ativo=d['Situação'].fillna('').str.strip() != 'Excluído'))
    return out[out.ativo].drop(columns='ativo').dropna(subset=['data']).reset_index(drop=True)

def baixa_pagos(base, ini, data, log=print, esperas=fontes.ESPERAS):
    """Eventos pagos de ini até a data-base (a agenda do SND só traz os futuros)."""
    d, ini = pd.Timestamp(data), pd.Timestamp(ini)
    return _snd(os.path.join(base, 'raw', 'debentures'), f'pagos{ini:%y%m%d}', URL_PAGOS.format(ini=ini, fim=d), d, lambda b: b'PU   de Evento' in b or b'PU de Evento' in b, le_pagos, esperas, log)

def agenda_com_pagos(agenda, pagos, snd):
    """Agenda futura + os juros, amortizações e incorporações já pagos, no formato da agenda. A fração amortizada é o valor pago sobre o saldo antes dele
    (VNA atual do SND mais as amortizações desde então)."""
    nomes = {'JUROS': 'Juros', 'AMORTIZAÇÃO': 'Amortização', 'AMORTIZACAO EXTRAORDINARIA': 'Amortização', 'INCORPORACAO DE JUROS': 'Incorporação de juros'}
    p = pagos.assign(evento=pagos.evento.str.upper().map(nomes)).dropna(subset=['evento'])
    p = p.groupby(['papel', 'data', 'evento'], as_index=False).valor.sum().sort_values(['papel', 'data'])
    am = p[p.evento == 'Amortização']
    depois = am[::-1].groupby('papel').valor.cumsum()[::-1]      # amortizações da própria data em diante
    vna = snd.drop_duplicates('papel').set_index('papel').vna
    frac = 100 * am.valor / (am.papel.map(vna) + depois)
    p = p.assign(valor=np.where(p.evento == 'Amortização', frac.reindex(p.index), 0.0), tipo='')
    p = p[np.isfinite(p.valor)]
    ja = set(zip(agenda.papel, agenda.data))
    p = p[[(a, b) not in ja for a, b in zip(p.papel, p.data)]]
    return pd.concat([agenda, p[[c for c in agenda.columns]]], ignore_index=True) if len(p) else agenda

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
    raiz = lambda s: s.map(cnpj.raiz, na_action='ignore').fillna('')
    extra = [c for c in ('suporte', 'ticker_ctl') if c in E]      # suporte de grupo (curvas.efetivos)
    k = E.assign(raiz=raiz(E.cnpj)).drop_duplicates('raiz')[['raiz', 'cnpj', 'ticker', 'empresa', 'setor', 'grau', 'em_default'] + extra].rename(columns={'cnpj': 'cnpj_kmv'})
    d['raiz'] = raiz(d.cnpj_emissor)
    d = d.merge(k[k.raiz.str.len() == 8], on='raiz', how='left').drop(columns=['raiz', 'nome'])
    d['em_default'] = d.em_default.fillna(False).astype(bool)
    return d
