"""Planilha final + resumo. Uso: python relatorio.py <work> <saida> <cdi_%> <data_cdi>"""
import sys, os, numpy as np, pandas as pd
W, OUT, CDI, DCDI = sys.argv[1:5]
R = pd.read_csv(os.path.join(W, 'resultado.csv'), dtype={'cnpj': str})
MI = 1e6
for c in ['E', 'DP', 'V', 'PC', 'PNC']: R[c + '_mi'] = R[c] / MI

# casos conhecidos de RJ/estresse para checagem (ajuste a lista se quiser)
CONHECIDOS = ['AZUL', 'GOLL', 'AMER', 'OIBR', 'LIGT', 'AMBP', 'AGXY', 'SEQL', 'AERI', 'IFCM', 'RCSL', 'TEKA', 'OSXB',
              'CVCB', 'CASH', 'RAIZ', 'BHIA', 'GFSA', 'TCSA', 'RPMG', 'SGPS', 'CTNM', 'HBTS', 'MRFG']
OVR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'overrides.csv')
ovr = pd.read_csv(OVR, dtype=str).dropna(subset=['raiz']) if os.path.exists(OVR) else pd.DataFrame(columns=['raiz', 'flag', 'observacao'])
CONHECIDOS = sorted(set(CONHECIDOS) | set(ovr.raiz))  # overrides manuais contam como caso conhecido
R['raiz'] = R.ticker.fillna(R.tickers_fca.fillna('').str.split(',').str[0]).str[:4]
R['override'] = R.raiz.map(ovr.groupby('raiz').observacao.first()).fillna('')
R['caso_conhecido'] = R.raiz.isin(CONHECIDOS) | R['flags'].fillna('').str.contains('RJ/falência')

COLS = {'empresa': 'Empresa', 'razao_social': 'Razão social', 'cnpj': 'CNPJ', 'setor': 'Setor (CVM)', 'ticker': 'Ticker (σ_E)',
        'data_preco': 'Data do preço', 'data_balanco': 'Data do balanço', 'fonte_balanco': 'Fonte do balanço',
        'E_mi': 'E (R$ mi)', 'sigma_E': 'σ_E', 'PC_mi': 'PC (R$ mi)', 'PNC_mi': 'PNC (R$ mi)', 'DP_mi': 'DP (R$ mi)',
        'V_mi': 'V (R$ mi)', 'sigma_V': 'σ_V', 'alavancagem_DP_V': 'DP/V', 'DD': 'DD', 'PD_RN': 'PD_RN',
        'mu_truncado': 'μ_V truncado', 'DD_RW': 'DD_RW', 'PD_RW': 'PD_RW', 'pct_pregoes': '% pregões negociados',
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
par = pd.DataFrame({'Parâmetro': ['Data de execução', 'Último pregão', 'CDI (SGS 4389) % a.a.', 'Data CDI', 'r contínuo', 'Horizonte T',
                                  'DP', 'μ real-world', 'Janela', 'Analisadas', 'Excluídas', '% analisadas com μ no piso (μ<r)', '% analisadas com μ no teto (μ>r+15%)'],
                    'Valor': [pd.Timestamp.today().date().isoformat(), an.data_preco.max(), float(CDI), DCDI, np.log(1 + float(CDI) / 100), 1,
                              'PC + 0,5 × PNC', 'drift de ln V + σ_V²/2, truncado em [r, r+15%]', '260 pregões até D-1', len(an), (R.status == 'excluída').sum(), 100 * an.mu_no_piso.mean(), 100 * an.mu_no_teto.mean()]})

sj = an[an.salto_preco.fillna(False).astype(bool)].sort_values('PD_RN', ascending=False)
SALTOS = sj[['empresa', 'ticker', 'data_ultimo_salto', 'maior_log_retorno', 'sigma_E_classica', 'sigma_E_robusta', 'PD_RN_sem_tratamento', 'PD_RN', 'metodo']]     .rename(columns={'empresa': 'Empresa', 'ticker': 'Ticker (σ_E)', 'data_ultimo_salto': 'Data do último salto', 'maior_log_retorno': 'Maior log-retorno',
                     'sigma_E_classica': 'σ_E clássica', 'sigma_E_robusta': 'σ_E robusta', 'PD_RN_sem_tratamento': 'PD_RN antes', 'PD_RN': 'PD_RN depois', 'metodo': 'Método'})

path = os.path.join(OUT, f"KMV_B3_{an.data_preco.max()}.xlsx")
with pd.ExcelWriter(path, engine='openpyxl') as xw:
    for nome, df in [('Resultado', A), ('Excluídas', X), ('Top 30 PD', top), ('Setores', setor), ('Exclusões e flags', mot),
                     ('Sanidade RJ-estresse', san), ('Saltos de preço', SALTOS), ('Parâmetros', par)]:
        df.to_excel(xw, sheet_name=nome, index=False)
        if nome == 'Exclusões e flags': fl.to_excel(xw, sheet_name=nome, index=False, startcol=3)
        if nome == 'Sanidade RJ-estresse': grp.to_excel(xw, sheet_name=nome, index=False, startrow=len(df) + 3)
        ws = xw.sheets[nome]; ws.freeze_panes = 'A2'
        for col in ws.columns:
            w = max(len(str(c.value)) if c.value is not None else 0 for c in col[:60]); ws.column_dimensions[col[0].column_letter].width = min(max(w + 2, 10), 45)
            for c in col[1:]:
                if isinstance(c.value, float): c.number_format = '#,##0.000'
print('planilha:', path)
print('\nAnalisadas', len(an), '| Excluídas', (R.status == 'excluída').sum()); print(mot.to_string(index=False)); print(fl.to_string(index=False))
print('% mu no piso', round(100 * an.mu_no_piso.mean(), 3), '| % mu no teto', round(100 * an.mu_no_teto.mean(), 3))
print('\nSetores'); print(setor.round(3).to_string(index=False))
print('\nTop 30'); print(top[['Empresa', 'Ticker (σ_E)', 'DD', 'PD_RN', 'PD_RW', 'Flags']].round(3).to_string(index=False))
print('\nSaltos de preço'); print(SALTOS.round(3).to_string(index=False)); print('\nSanidade'); print(san.round(3).to_string(index=False)); print(grp.round(3).to_string(index=False))
