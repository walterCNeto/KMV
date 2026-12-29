"""Planilha final + resumo. Uso: python relatorio.py <work> <saida> <cdi_%> <data_cdi>"""
import sys, os, numpy as np, pandas as pd
W, OUT, CDI, DCDI = sys.argv[1:5]
R = pd.read_csv(os.path.join(W, 'resultado.csv'), dtype={'cnpj': str})
for _c in ('EDF', 'EDF_DD_Z'):
    if _c not in R: R[_c] = np.nan   # sem calibragem DD→EDF (src/edf.py)
if 'edf_flag' not in R: R['edf_flag'] = ''
if 'edf_dd_baixo' not in R: R['edf_dd_baixo'] = ''
MI = 1e6
for c in ['E', 'DP', 'V', 'PC', 'PNC']: R[c + '_mi'] = R[c] / MI

# casos conhecidos de RJ/estresse: lista única em src/conhecidos.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conhecidos, versao_edf
ovr = conhecidos.overrides()
R['raiz'] = R.ticker.fillna(R.tickers_fca.fillna('').str.split(',').str[0]).str[:4]
R['override'] = R.raiz.map(ovr.groupby('raiz').observacao.first()).fillna('')
R['caso_conhecido'] = conhecidos.caso_conhecido(R, R.loc[R.status == 'analisada', 'data_preco'].max())  # default em 24 meses até a data-base

COLS = {'empresa': 'Empresa', 'razao_social': 'Razão social', 'cnpj': 'CNPJ', 'setor': 'Setor (CVM)', 'ticker': 'Ticker (σ_E)',
        'data_preco': 'Data do preço', 'data_balanco': 'Data do balanço', 'fonte_balanco': 'Fonte do balanço',
        'E_mi': 'E (R$ mi)', 'sigma_E': 'σ_E', 'PC_mi': 'PC (R$ mi)', 'PNC_mi': 'PNC (R$ mi)', 'DP_mi': 'DP (R$ mi)',
        'V_mi': 'V (R$ mi)', 'sigma_V': 'σ_V', 'alavancagem_DP_V': 'DP/V', 'DD': 'DD', 'PD_RN': 'PD_RN',
        'beta_V': 'β_V', 'mu_CAPM': 'μ CAPM', 'm_CAPM': 'm CAPM', 'DD_RW': 'DD_RW', 'PD_RW': 'PD_RW', 'EDF': 'EDF', 'EDF_DD_Z': 'EDF_DD_Z', 'edf_flag': 'Flag EDF', 'edf_dd_baixo': 'Flag EDF DD<1', 'pct_pregoes': '% pregões negociados',
        'metodo': 'Método', 'flags': 'Flags', 'situacao_emissor': 'Situação do emissor (CVM)'}
A = R[R.status == 'analisada'].sort_values('PD_RN', ascending=False)[list(COLS)].rename(columns=COLS)
X = R[R.status != 'analisada'][['empresa', 'cnpj', 'setor', 'tickers_fca', 'motivo_exclusao', 'flags', 'situacao_cvm', 'situacao_emissor']] \
    .rename(columns={'empresa': 'Empresa', 'cnpj': 'CNPJ', 'setor': 'Setor (CVM)', 'tickers_fca': 'Tickers', 'motivo_exclusao': 'Motivo',
                     'flags': 'Flags', 'situacao_cvm': 'Situação CVM', 'situacao_emissor': 'Situação do emissor'})
an = R[R.status == 'analisada']
mot = R[R.status != 'analisada'].motivo_exclusao.value_counts().rename_axis('Motivo').reset_index(name='Empresas')
fl = an['flags'].fillna('').str.split('; ').explode().loc[lambda s: s != ''].value_counts().rename_axis('Flag').reset_index(name='Empresas')
setor = an.groupby('setor').agg(Empresas=('cnpj', 'size'), PD_RN_mediana=('PD_RN', 'median'), PD_RN_media=('PD_RN', 'mean'),
                                PD_RW_mediana=('PD_RW', 'median')).sort_values('Empresas', ascending=False).reset_index().rename(columns={'setor': 'Setor (CVM)'})
top = A.head(30)[['Empresa', 'Ticker (σ_E)', 'Setor (CVM)', 'DP/V', 'σ_V', 'DD', 'PD_RN', 'PD_RW', 'EDF', 'Flags', 'Situação do emissor (CVM)']]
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
                              {'atual': 'PC + 0,5 × PNC', 'v2': 'PC + 0,5 × PNC, sem os passivos operacionais (EDF v2)', 'v2b': 'PC + 0,5 × PNC; sem estresse, sem fornecedores e adiantamentos de clientes (EDF v2b)'}[versao_edf.de(R)], 'CAPM: μ = CDI + β_V × prêmio (β_V truncado em [0; 3]); m = ln(1 + μ)', PREMIO, bv.median(), bv.quantile(0.05), bv.quantile(0.95),
                              '260 pregões até D-1', len(an), (R.status != 'analisada').sum()]})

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

# aba "Calibragem EDF": calibragem DD→EDF (src/edf.py; painel trimestral) e Q/P por faixa de PD_RN; sem a calibragem, a aba sai vazia
_cj = os.path.join(_H, 'edf_calibragem.json'); CAL = []   # blocos (título, DataFrame)
if os.path.exists(_cj):
    import json
    _c = json.load(open(_cj, encoding='utf-8')); _o = _c['fora_do_tempo']
    CAL.append(('Parâmetros da calibragem', pd.DataFrame({'Item': ['Data da estimação', 'Período do painel', 'Observações (companhia × trimestre com KMV e rótulo)', 'Defaults em 12 meses', 'Companhias com default (nº efetivo)', 'Companhias na amostra',
                                                                      'EDF mínima (EDF_PISO)', 'DD winsorizado em', 'DD observado (mín.; máx.)', 'Erro-padrão'],
                                                          'Valor': [_c['data_estimacao'], f"{_c['periodo'][0]} a {_c['periodo'][1]}", _c['n'], _c['defaults'], _c['companhias_default'], _c['companhias'], _c['edf_piso'],
                                                                    f"[{_c['dd_winsor'][0]:g}; {_c['dd_winsor'][1]:g}]", f"[{_c['dd_observado'][0]:.2f}; {_c['dd_observado'][1]:.2f}]", 'agrupado por companhia']})))
    CAL.append(('Coeficientes (modelo A: logit(EDF) = a + b·DD; modelo B: + c·Z″-EM)', pd.DataFrame([dict(Modelo=k, Termo=t, Coeficiente=c, **{'Erro-padrão (agrupado)': e, 'z': z_, 'p-valor': pv, 'n': _c['modelos'][k]['n'], 'Defaults': _c['modelos'][k]['defaults'],
                                                                                                                                                         'AUC': _c['modelos'][k]['auc'], 'Brier': _c['modelos'][k]['brier']})
                                                                                                      for k in 'AB' for t, c, e, z_, pv in zip(_c['modelos'][k]['termos'], _c['modelos'][k]['coef'], _c['modelos'][k]['erro_padrao'], _c['modelos'][k]['z'], _c['modelos'][k]['p_valor'])])))
    CAL.append((f"Validação fora do tempo (treino com rótulo fechado até {_o['corte']}: {_o['n_treino']} obs., {_o['defaults_treino']} defaults; teste depois: {_o['n_teste']} obs., {_o['defaults_teste']} defaults)",
                pd.DataFrame([dict(Modelo=n, n=nn, Defaults=dd_, AUC=m['auc'], Brier=m['brier'], **{'EDF média': m['edf_media'], 'Taxa média observada': m['taxa_media']})
                              for n, nn, dd_, m in (('A (amostra do teste)', _o['n_teste'], _o['defaults_teste'], _o['A']), ('A (amostra do B)', _o['B_amostra']['n'], _o['B_amostra']['defaults'], _o['A_na_amostra_B']),
                                                    ('B (DD e Z″-EM)', _o['B_amostra']['n'], _o['B_amostra']['defaults'], _o['B']))])))
    _t = lambda f: pd.read_csv(os.path.join(_H, f))
    for tit, f in (('Curva de calibragem: taxa observada por faixa de DD (Wilson 95%), EDF do modelo A e isotônica', 'edf_calibragem_curva.csv'), ('Decis da EDF (modelo A) no teste fora do tempo', 'edf_calibragem_decis_A.csv'),
                   ('Decis da EDF (modelo B) no teste fora do tempo', 'edf_calibragem_decis_B.csv'), ('Q/P por faixa de PD_RN no painel (P = taxa observada; Q = PD_RN média)', 'kmv_painel_faixas.csv')):
        if os.path.exists(os.path.join(_H, f)): CAL.append((tit, _t(f)))
_fd = os.path.join(_H, f'divergencias_{_ult}.csv')
DIV = pd.read_csv(_fd, dtype={'cnpj': str}) if os.path.exists(_fd) else pd.DataFrame(columns=['tipo'])
CAL_DF = pd.DataFrame({'Calibragem DD→EDF': ['Sem calibragem: rode python run_painel.py']}) if not CAL else None

path = os.path.join(OUT, f"KMV_B3_{an.data_preco.max()}.xlsx")
import fontes  # aba Fontes: status de cada fonte externa na rodada (src/fontes.py)
FONTES = fontes.tabela().rename(columns={'fonte': 'Fonte', 'status': 'Status', 'data_dado': 'Data do dado usado', 'defasagem': 'Defasagem', 'unidade': 'Unidade (du = dias úteis; dc = corridos)',
                                         'tolerancia': 'Tolerância', 'criticidade': 'Criticidade', 'mensagem': 'Motivo / observação', 'registrado_em': 'Registrado em'})
with pd.ExcelWriter(path, engine='openpyxl') as xw:
    for nome, df in [('Resultado', A), ('Excluídas', X), ('Top 30 PD', top), ('Setores', setor), ('Exclusões e flags', mot),
                     ('Consistência RJ-estresse', san), ('Eventos de crédito', EV), ('Escores contábeis', ESC), ('Matrizes de PD por escore', MZ), ('Calibragem EDF', CAL_DF if CAL_DF is not None else pd.DataFrame()), ('Divergências', DIV), ('Tratamento de preços', TRAT), ('Fontes', FONTES), ('Parâmetros', par)]:
        df.to_excel(xw, sheet_name=nome, index=False)
        if nome == 'Exclusões e flags': fl.to_excel(xw, sheet_name=nome, index=False, startcol=3)
        if nome == 'Consistência RJ-estresse': grp.to_excel(xw, sheet_name=nome, index=False, startrow=len(df) + 3)
        if nome == 'Calibragem EDF' and CAL_DF is None:
            lin = 0
            for tit, d_ in CAL:
                pd.DataFrame({tit: []}).to_excel(xw, sheet_name=nome, index=False, startrow=lin); d_.to_excel(xw, sheet_name=nome, index=False, startrow=lin + 1); lin += len(d_) + 4
        ws = xw.sheets[nome]; ws.freeze_panes = 'A2'
        if nome in ('Eventos de crédito', 'Escores contábeis', 'Matrizes de PD por escore'): ws.auto_filter.ref = ws.dimensions
        for col in ws.columns:
            w = max(len(str(c.value)) if c.value is not None else 0 for c in col[:60]); ws.column_dimensions[col[0].column_letter].width = min(max(w + 2, 10), 45)
            for c in col[1:]:
                if isinstance(c.value, float): c.number_format = '#,##0.000'
        if nome == 'Divergências' and len(DIV):
            for col in ws.columns:
                if col[0].value in ('PD_RN', 'EDF'):
                    for c in col[1:]: c.number_format = '0.00%'
        if nome in ('Resultado', 'Top 30 PD'):
            for col in ws.columns:
                if col[0].value in ('EDF', 'EDF_DD_Z'):
                    for c in col[1:]: c.number_format = '0.00%'
print('planilha:', path)
print('\nAnalisadas', len(an), '| Excluídas', (R.status != 'analisada').sum()); print(mot.to_string(index=False)); print(fl.to_string(index=False))
print('\nSetores'); print(setor.round(3).to_string(index=False))
print('\nTop 30'); print(top[['Empresa', 'Ticker (σ_E)', 'DD', 'PD_RN', 'PD_RW', 'Flags']].round(3).to_string(index=False))
print('\nTratamento de preço'); print(TRAT.round(3).to_string(index=False)); print('\nConsistência'); print(san.round(3).to_string(index=False)); print(grp.round(3).to_string(index=False))
