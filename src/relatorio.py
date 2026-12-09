"""Planilha final + resumo. Uso: python relatorio.py <work> <saida> <cdi_%> <data_cdi>"""
import sys, os, numpy as np, pandas as pd
W, OUT, CDI, DCDI = sys.argv[1:5]
R = pd.read_csv(os.path.join(W, 'resultado.csv'), dtype={'cnpj': str})
MI = 1e6
for c in ['E', 'DP', 'V', 'PC', 'PNC']: R[c + '_mi'] = R[c] / MI

# casos conhecidos de RJ/estresse: lista única em src/conhecidos.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conhecidos
ovr = conhecidos.overrides()
R['raiz'] = R.ticker.fillna(R.tickers_fca.fillna('').str.split(',').str[0]).str[:4]
R['override'] = R.raiz.map(ovr.groupby('raiz').observacao.first()).fillna('')
R['caso_conhecido'] = conhecidos.caso_conhecido(R, R.loc[R.status == 'analisada', 'data_preco'].max())  # default em 24 meses até a data-base

COLS = {'empresa': 'Empresa', 'razao_social': 'Razão social', 'cnpj': 'CNPJ', 'setor': 'Setor (CVM)', 'ticker': 'Ticker (σ_E)',
        'data_preco': 'Data do preço', 'data_balanco': 'Data do balanço', 'fonte_balanco': 'Fonte do balanço',
        'E_mi': 'E (R$ mi)', 'sigma_E': 'σ_E', 'PC_mi': 'PC (R$ mi)', 'PNC_mi': 'PNC (R$ mi)', 'DP_mi': 'DP (R$ mi)',
        'V_mi': 'V (R$ mi)', 'sigma_V': 'σ_V', 'alavancagem_DP_V': 'DP/V', 'DD': 'DD', 'PD_RN': 'PD_RN',
        'beta_V': 'β_V', 'mu_CAPM': 'μ CAPM', 'm_CAPM': 'm CAPM', 'DD_RW': 'DD_RW', 'PD_RW': 'PD_RW', 'pct_pregoes': '% pregões negociados',
        'metodo': 'Método', 'flags': 'Flags', 'situacao_emissor': 'Situação do emissor (CVM)'}
A = R[R.status == 'analisada'].sort_values('PD_RN', ascending=False)[list(COLS)].rename(columns=COLS)
X = R[R.status == 'excluída'][['empresa', 'cnpj', 'setor', 'tickers_fca', 'motivo_exclusao', 'flags', 'situacao_cvm', 'situacao_emissor']] \
    .rename(columns={'empresa': 'Empresa', 'cnpj': 'CNPJ', 'setor': 'Setor (CVM)', 'tickers_fca': 'Tickers', 'motivo_exclusao': 'Motivo',
                     'flags': 'Flags', 'situacao_cvm': 'Situação CVM', 'situacao_emissor': 'Situação do emissor'})
an = R[R.status == 'analisada']
mot = R[R.status == 'excluída'].motivo_exclusao.value_counts().rename_axis('Motivo').reset_index(name='Empresas')
fl = an['flags'].fillna('').str.split('; ').explode().loc[lambda s: s != ''].value_counts().rename_axis('Flag').reset_index(name='Empresas')
setor = an.groupby('setor').agg(Empresas=('cnpj', 'size'), PD_RN_mediana=('PD_RN', 'median'), PD_RN_media=('PD_RN', 'mean'),
                                PD_RW_mediana=('PD_RW', 'median')).sort_values('Empresas', ascending=False).reset_index().rename(columns={'setor': 'Setor (CVM)'})
top = A.head(30)[['Empresa', 'Ticker (σ_E)', 'Setor (CVM)', 'DP/V', 'σ_V', 'DD', 'PD_RN', 'PD_RW', 'Flags', 'Situação do emissor (CVM)']]
san = R[R.caso_conhecido].assign(rank_PD=lambda d: d.PD_RN.rank(ascending=False)).sort_values('PD_RN', ascending=False)
san['percentil_PD_RN'] = san.PD_RN.map(lambda p: (an.PD_RN <= p).mean() if pd.notna(p) else np.nan)
san = san[['empresa', 'raiz', 'status', 'motivo_exclusao', 'situacao_emissor', 'override', 'DD', 'PD_RN', 'PD_RW', 'percentil_PD_RN', 'flags']] \
    .rename(columns={'empresa': 'Empresa', 'raiz': 'Raiz', 'status': 'Status', 'motivo_exclusao': 'Motivo exclusão', 'situacao_emissor': 'Situação do emissor',
                     'percentil_PD_RN': 'Percentil PD_RN', 'flags': 'Flags', 'override': 'Override manual'})
grp = an.assign(g=np.where(an.caso_conhecido, 'RJ/estresse conhecido', 'demais')).groupby('g').agg(
    Empresas=('cnpj', 'size'), PD_RN_mediana=('PD_RN', 'median'), DD_mediana=('DD', 'median')).reset_index().rename(columns={'g': 'Grupo'})
# aba "Eventos de crédito": documentos classificados (src/eventos_credito.py) com DD/PD atual da empresa
_ev = os.path.join(OUT, 'historico', 'eventos_credito.csv')
EV = pd.read_csv(_ev, dtype=str) if os.path.exists(_ev) else pd.DataFrame(columns=['cnpj', 'nome', 'data_entrega', 'categorias', 'assunto', 'link', 'terceiro', 'situacao', 'revisao'])
EV['situacao'] = EV.situacao.fillna('').replace({'default': 'default', 'continuacao': 'continuação'}); EV.loc[EV.terceiro == 'True', 'situacao'] = 'terceiro'
_pd = R.drop_duplicates('cnpj').set_index('cnpj')
for c_, n_ in (('DD', 'DD'), ('PD_RN', 'PD_RN'), ('PD_RW', 'PD_RW'), ('status', 'Status')): EV[n_] = EV.cnpj.map(_pd[c_])
EV = EV.sort_values('data_entrega', ascending=False)[['data_entrega', 'nome', 'cnpj', 'categorias', 'situacao', 'assunto', 'DD', 'PD_RN', 'PD_RW', 'Status', 'link']] \
    .rename(columns={'data_entrega': 'Data de entrega', 'nome': 'Empresa', 'cnpj': 'CNPJ', 'categorias': 'Tipos', 'situacao': 'Situação (default / continuação / terceiro)', 'assunto': 'Assunto', 'link': 'Link'})
PREMIO = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05
bv = an.beta_V.dropna()
par = pd.DataFrame({'Parâmetro': ['Data de execução', 'Último pregão', 'CDI (SGS 4389) % a.a.', 'Data CDI', 'r contínuo', 'Horizonte T', 'DP', 'μ real-world',
                                  'Prêmio de risco (CAPM)', 'β_V mediana', 'β_V percentil 5', 'β_V percentil 95', 'Janela', 'Analisadas', 'Excluídas'],
                    'Valor': [pd.Timestamp.today().date().isoformat(), an.data_preco.max(), float(CDI), DCDI, np.log(1 + float(CDI) / 100), 1,
                              'PC + 0,5 × PNC', 'CAPM: μ = CDI + β_V × prêmio (β_V truncado em [0; 3]); m = ln(1 + μ)', PREMIO, bv.median(), bv.quantile(0.05), bv.quantile(0.95),
                              '260 pregões até D-1', len(an), (R.status == 'excluída').sum()]})

# PD_RN "antes": resultado de referência (commit 0467f3b) em saida/historico/ref_*.csv, se existir
import glob
refs = sorted(glob.glob(os.path.join(OUT, 'historico', 'ref_*.csv')))
antes = pd.read_csv(refs[-1], dtype={'cnpj': str}).set_index('cnpj').PD_RN if refs else pd.Series(dtype=float)
TR0 = pd.read_csv(os.path.join(W, 'tratamento.csv'), dtype={'cnpj': str}) if os.path.exists(os.path.join(W, 'tratamento.csv')) else pd.DataFrame()
if len(TR0):
    TR0['PD_antes'] = TR0.cnpj.map(antes); TR0['PD_depois'] = TR0.cnpj.map(an.set_index('cnpj').PD_RN)
    for c in ('n_pass1', 'n_pass2', 'n_close_baixo'):
        if c not in TR0: TR0[c] = np.nan
    TRAT = TR0.sort_values('PD_depois', ascending=False)[['empresa', 'ticker', 'tipo', 'datas', 'n_pass1', 'n_pass2', 'n_close_baixo', 'delta_qtd', 'truncou_janela',
                                                           'janela_iter', 'sigma_E_bruta', 'sigma_E', 'PD_antes', 'PD_depois']]         .rename(columns={'empresa': 'Empresa', 'ticker': 'Ticker (σ_E)', 'tipo': 'Tipo', 'datas': 'Datas', 'n_pass1': 'Removidos passada 1 (mediana 11)',
                         'n_pass2': 'Removidos passada 2 (baixo volume, mediana 21)', 'n_close_baixo': 'Removidos close ≤ 0,01', 'delta_qtd': 'Δqtd',
                         'truncou_janela': 'Truncou janela', 'janela_iter': 'Pregões na janela da iteração', 'sigma_E_bruta': 'σ_E bruta', 'sigma_E': 'σ_E usada',
                         'PD_antes': 'PD_RN antes', 'PD_depois': 'PD_RN depois'})
else:
    TRAT = pd.DataFrame(columns=['Empresa'])

# abas de escores contábeis: escores_<data>.csv e matrizes_<data>.csv (src/escores.py, src/matrizes.py) em saida/historico; sem eles, as abas saem vazias
_ult = an.data_preco.max(); _H = os.path.join(OUT, 'historico')
_fe, _fm = os.path.join(_H, f'escores_{_ult}.csv'), os.path.join(_H, f'matrizes_{_ult}.csv')
if os.path.exists(_fe):
    ESC = pd.read_csv(_fe, dtype={'cnpj': str})
    _cad = pd.read_csv(os.path.join(os.path.dirname(W), 'raw', 'cad_cia_aberta.csv'), sep=';', encoding='latin1', dtype=str).drop_duplicates('CNPJ_CIA', keep='last').set_index('CNPJ_CIA').DENOM_SOCIAL
    _r = R.drop_duplicates('cnpj').set_index('cnpj')
    ESC.insert(1, 'empresa', ESC.cnpj.map(_r.empresa).fillna(ESC.cnpj.map(_cad)))
    for c_ in ('DD', 'PD_RN', 'PD_RW'): ESC[c_] = ESC.cnpj.map(an.set_index('cnpj')[c_])
    ESC = ESC.sort_values(['financeira', 'PD_RN'], ascending=[True, False], na_position='last')
else: ESC = pd.DataFrame(columns=['cnpj'])
MZ = pd.read_csv(_fm) if os.path.exists(_fm) else pd.DataFrame(columns=['escore'])

path = os.path.join(OUT, f"KMV_B3_{an.data_preco.max()}.xlsx")
with pd.ExcelWriter(path, engine='openpyxl') as xw:
    for nome, df in [('Resultado', A), ('Excluídas', X), ('Top 30 PD', top), ('Setores', setor), ('Exclusões e flags', mot),
                     ('Consistência RJ-estresse', san), ('Eventos de crédito', EV), ('Escores contábeis', ESC), ('Matrizes de PD por escore', MZ), ('Tratamento de preços', TRAT), ('Parâmetros', par)]:
        df.to_excel(xw, sheet_name=nome, index=False)
        if nome == 'Exclusões e flags': fl.to_excel(xw, sheet_name=nome, index=False, startcol=3)
        if nome == 'Consistência RJ-estresse': grp.to_excel(xw, sheet_name=nome, index=False, startrow=len(df) + 3)
        ws = xw.sheets[nome]; ws.freeze_panes = 'A2'
        if nome in ('Eventos de crédito', 'Escores contábeis', 'Matrizes de PD por escore'): ws.auto_filter.ref = ws.dimensions
        for col in ws.columns:
            w = max(len(str(c.value)) if c.value is not None else 0 for c in col[:60]); ws.column_dimensions[col[0].column_letter].width = min(max(w + 2, 10), 45)
            for c in col[1:]:
                if isinstance(c.value, float): c.number_format = '#,##0.000'
print('planilha:', path)
print('\nAnalisadas', len(an), '| Excluídas', (R.status == 'excluída').sum()); print(mot.to_string(index=False)); print(fl.to_string(index=False))
print('\nSetores'); print(setor.round(3).to_string(index=False))
print('\nTop 30'); print(top[['Empresa', 'Ticker (σ_E)', 'DD', 'PD_RN', 'PD_RW', 'Flags']].round(3).to_string(index=False))
print('\nTratamento de preço'); print(TRAT.round(3).to_string(index=False)); print('\nConsistência'); print(san.round(3).to_string(index=False)); print(grp.round(3).to_string(index=False))
