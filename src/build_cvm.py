"""Monta base CVM: tickers, setor, balanço (PC, PNC) e ações em circulação."""
import sys, pandas as pd, numpy as np
RAW = sys.argv[1]; OUT = sys.argv[2]; ANO = int(sys.argv[3]) if len(sys.argv) > 3 else 2026
rd = lambda p: pd.read_csv(f"{RAW}/{p}", sep=';', encoding='latin1', dtype=str)

# --- tickers (FCA 2026, fallback FCA 2025 para CNPJ ausente)
def vm(year):
    v = rd(f"fca_cia_aberta_{year}/fca_cia_aberta_valor_mobiliario_{year}.csv")
    v = v[(v.Mercado == 'Bolsa') & v.Valor_Mobiliario.isin(['Ações Ordinárias', 'Ações Preferenciais', 'Units'])
          & v.Data_Fim_Negociacao.isna() & v.Codigo_Negociacao.notna()]
    v = v.sort_values('Versao', key=lambda s: s.astype(int)).drop_duplicates(['CNPJ_Companhia', 'Codigo_Negociacao'], keep='last')
    return v
v = vm(ANO)
try:
    v25 = vm(ANO - 1); v = pd.concat([v, v25[~v25.CNPJ_Companhia.isin(v.CNPJ_Companhia)]])
except FileNotFoundError:
    pass
v['ticker'] = v.Codigo_Negociacao.str.strip().str.upper()
v['classe'] = np.select([v.Valor_Mobiliario.eq('Units'), v.Valor_Mobiliario.eq('Ações Ordinárias')], ['UNIT', 'ON'], 'PN')
tk = v[['CNPJ_Companhia', 'Nome_Empresarial', 'ticker', 'classe', 'Segmento']].rename(columns={'CNPJ_Companhia': 'cnpj'})
tk = tk[tk.ticker.str.match(r'^[A-Z0-9]{4}\d{1,2}$')].drop_duplicates('ticker')

# --- cadastro
cad = rd('cad_cia_aberta.csv')
cad = cad.sort_values('DT_REG').drop_duplicates('CNPJ_CIA', keep='last')
cad = cad[['CNPJ_CIA', 'DENOM_SOCIAL', 'DENOM_COMERC', 'SETOR_ATIV', 'SIT', 'SIT_EMISSOR']].rename(columns={'CNPJ_CIA': 'cnpj'})

# --- balanços
def bpp(doc, year, tipo):
    f = rd(f"{doc}_cia_aberta_{year}/{doc}_cia_aberta_BPP_{tipo}_{year}.csv")
    f = f[f.ORDEM_EXERC == 'ÚLTIMO']
    f['VERSAO'] = f.VERSAO.astype(int)
    f = f[f.VERSAO == f.groupby(['CNPJ_CIA', 'DT_REFER']).VERSAO.transform('max')]
    f = f[f.CD_CONTA.isin(['2.01', '2.02'])]
    f['v'] = f.VL_CONTA.astype(float) * np.where(f.ESCALA_MOEDA == 'MIL', 1e3, 1.0)
    p = f.pivot_table(index=['CNPJ_CIA', 'DT_REFER'], columns='CD_CONTA', values='v', aggfunc='sum').reset_index()
    p['fonte'] = f"{doc.upper()} {'consolidado' if tipo == 'con' else 'individual'}"
    p['doc'] = doc; p['ano'] = year
    return p
cands = []
for doc, year in [('itr', ANO), ('dfp', ANO - 1)]:
    for pri, tipo in [(0, 'con'), (1, 'ind')]:
        b = bpp(doc, year, tipo); b['pri_tipo'] = pri; cands.append(b)
B = pd.concat(cands).rename(columns={'CNPJ_CIA': 'cnpj', '2.01': 'PC', '2.02': 'PNC', 'DT_REFER': 'dt_bal'})
# mais recente; empate -> consolidado
B = B.sort_values(['cnpj', 'dt_bal', 'pri_tipo'], ascending=[True, False, True]).drop_duplicates('cnpj')

# --- composição de capital do mesmo documento/data
def cc(doc, year):
    f = rd(f"{doc}_cia_aberta_{year}/{doc}_cia_aberta_composicao_capital_{year}.csv")
    f['VERSAO'] = f.VERSAO.astype(int)
    f = f.sort_values('VERSAO').drop_duplicates(['CNPJ_CIA', 'DT_REFER'], keep='last')
    for c in ['QT_ACAO_ORDIN_CAP_INTEGR', 'QT_ACAO_PREF_CAP_INTEGR', 'QT_ACAO_ORDIN_TESOURO', 'QT_ACAO_PREF_TESOURO']:
        f[c] = pd.to_numeric(f[c], errors='coerce').fillna(0)
    f['qt_on'] = f.QT_ACAO_ORDIN_CAP_INTEGR - f.QT_ACAO_ORDIN_TESOURO
    f['qt_pn'] = f.QT_ACAO_PREF_CAP_INTEGR - f.QT_ACAO_PREF_TESOURO
    f['doc'] = doc
    return f[['CNPJ_CIA', 'DT_REFER', 'doc', 'qt_on', 'qt_pn']].rename(columns={'CNPJ_CIA': 'cnpj', 'DT_REFER': 'dt_bal'})
C = pd.concat([cc('itr', ANO), cc('dfp', ANO - 1)])
B = B.merge(C, on=['cnpj', 'dt_bal', 'doc'], how='left')
# fallback: composição mais recente disponível
Cl = C.sort_values('dt_bal').drop_duplicates('cnpj', keep='last').set_index('cnpj')
m = B.qt_on.isna()
B.loc[m, 'qt_on'] = B.loc[m, 'cnpj'].map(Cl.qt_on); B.loc[m, 'qt_pn'] = B.loc[m, 'cnpj'].map(Cl.qt_pn)

emp = tk.groupby('cnpj').agg(nome_fca=('Nome_Empresarial', 'first'), tickers=('ticker', lambda s: ','.join(sorted(s)))).reset_index()
emp = emp.merge(cad, on='cnpj', how='left').merge(B[['cnpj', 'dt_bal', 'fonte', 'PC', 'PNC', 'qt_on', 'qt_pn']], on='cnpj', how='left')
tk.to_csv(f"{OUT}/tickers.csv", index=False); emp.to_csv(f"{OUT}/empresas.csv", index=False)
print(len(tk), 'tickers;', len(emp), 'empresas;', emp.dt_bal.value_counts().head(6).to_dict(), '; sem balanço', emp.dt_bal.isna().sum())
print(emp.fonte.value_counts().to_dict())
