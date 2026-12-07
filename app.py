"""App Streamlit de acompanhamento do Merton/KMV (B3). Lê somente saida/historico/. Uso: streamlit run app.py"""
import glob, io, json, os, re, subprocess, sys, types, datetime
import numpy as np, pandas as pd, plotly.graph_objects as go, plotly.express as px, streamlit as st
from scipy.stats import norm, rankdata

BASE = os.path.dirname(os.path.abspath(__file__))
HIST = os.path.join(BASE, 'saida', 'historico')
st.set_page_config(page_title='KMV B3', layout='wide')

sys.path.insert(0, os.path.join(BASE, 'src'))
import conhecidos  # lista única de casos conhecidos (src/conhecidos.py)
sys.path.insert(0, os.path.join(BASE, 'artigo'))
import matplotlib.pyplot as plt
import figs  # figuras do artigo (artigo/figs.py): fichas de Merton
PDF_ARTIGO = os.path.join(BASE, 'saida', 'artigo', 'KMV_B3_artigo.pdf')
C_ESC, C_AZ, C_VM, C_CZ, C_RD = '#44546a', '#2f5d8a', '#9a3b3b', '#7f8c8d', '#b8860b'
f3 = lambda x: '—' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:,.3f}'

# ---------------------------------------------------------------- dados
@st.cache_data
def rodadas():
    return sorted(re.search(r'resultado_(\d{4}-\d{2}-\d{2})\.csv$', p).group(1) for p in glob.glob(os.path.join(HIST, 'resultado_*.csv'))
                  if re.search(r'resultado_(\d{4}-\d{2}-\d{2})\.csv$', p) and not os.path.basename(p).startswith('ref_'))

def base_flag(f): return re.sub(r'\s*\(.*\)\s*$', '', f).strip()

@st.cache_data
def carrega(data):
    R = pd.read_csv(os.path.join(HIST, f'resultado_{data}.csv'), dtype={'cnpj': str})
    R['flags'] = R['flags'].fillna('')
    R['lista_flags'] = R['flags'].map(lambda s: sorted({base_flag(x) for x in s.split('; ') if x}))
    R['raiz'] = R.ticker.fillna(R.tickers_fca.fillna('').str.split(',').str[0]).str[:4]
    R['caso_conhecido'] = conhecidos.caso_conhecido(R)
    R['ilíquido'] = R['flags'].str.contains('ilíquido')
    R['qtd_yahoo'] = R['flags'].str.contains('qtd substituída pelo Yahoo|evento pós-ITR registrado no Yahoo|evento registrado no Yahoo e não refletido|qtd manual')
    if 'fator_qtd_yahoo' not in R: R['fator_qtd_yahoo'] = np.nan
    for c in ('E', 'DP', 'V', 'PC', 'PNC'): R[c + '_mi'] = R[c] / 1e6
    R['rotulo'] = R.empresa.fillna('') + ' (' + R.ticker.fillna(R.tickers_fca.fillna('').str.split(',').str[0]) + ')'
    return R

@st.cache_data
def carrega_todas():
    return pd.concat([carrega(d).assign(rodada=d) for d in rodadas()], ignore_index=True)

@st.cache_data
def carrega_opc(nome, data):
    p = os.path.join(HIST, f'{nome}_{data}')
    if not os.path.exists(p): return None
    return pd.read_parquet(p) if p.endswith('.parquet') else (json.load(open(p)) if p.endswith('.json') else pd.read_csv(p, dtype={'cnpj': str}))

@st.cache_data
def ref_pd():
    refs = sorted(glob.glob(os.path.join(HIST, 'ref_*.csv')))
    return pd.read_csv(refs[-1], dtype={'cnpj': str}).set_index('cnpj').PD_RN if refs else pd.Series(dtype=float)

def auc(score, y):
    ok = np.isfinite(score); s, y = np.asarray(score)[ok], np.asarray(y)[ok]
    n1 = int(y.sum()); n0 = len(y) - n1
    return np.nan if n1 == 0 or n0 == 0 else (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

# ---------------------------------------------------------------- barra lateral
datas = rodadas()
st.title('Merton / KMV — companhias abertas da B3')
sb = st.sidebar
sb.header('Filtros')
if os.path.isdir(os.path.join(BASE, 'raw')):  # execução local
    if sb.button('Rodar pipeline agora'):
        with st.expander('Log do pipeline', expanded=True):
            box = st.empty(); linhas = []
            p = subprocess.Popen([sys.executable, os.path.join(BASE, 'run_all.py')], cwd=BASE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding='utf-8', errors='replace', env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
            for ln in p.stdout:
                linhas.append(ln.rstrip()); box.code('\n'.join(linhas[-200:]))
            p.wait(); st.cache_data.clear()
            st.success('Pipeline concluído.' if p.returncode == 0 else f'Pipeline terminou com erro (código {p.returncode}).')
        datas = rodadas()
else:
    sb.caption(f"Dados atualizados pela rodada agendada local; última rodada: {datas[-1] if datas else '—'}")

if not datas:
    st.info('Ainda não há histórico em saida/historico/. Rode o pipeline (`python run_all.py` ou o botão "Rodar pipeline agora") para gerar a primeira rodada.')
    st.stop()

data = sb.selectbox('Data da rodada', datas[::-1], index=0, key='data')
comp = sb.selectbox('Data de comparação (opcional)', ['(nenhuma)'] + [d for d in datas[::-1] if d != data], key='comp')
R = carrega(data); RC = carrega(comp) if comp != '(nenhuma)' else None
busca = sb.text_input('Buscar (nome, ticker ou CNPJ)', key='busca')
setores = sb.multiselect('Setor', sorted(R.setor.dropna().unique()), key='setor')
status = sb.multiselect('Status', ['analisada', 'excluída'], default=['analisada'], key='status')
todas_flags = sorted({f for l in R.lista_flags for f in l})
flags_sel = sb.multiselect('Flags', todas_flags, key='flags')
modo_flag = sb.radio('Modo das flags', ['contém alguma', 'não contém'], key='modo_flag')
metodos = sb.multiselect('Método', ['iterativo', '2 eq.', 'ingênua'], key='metodo')
exc_iliq = sb.checkbox('Excluir ilíquidos', key='exc_iliq')
so_rj = sb.checkbox('Só RJ/reestruturação', key='so_rj')
qtd_y = sb.radio('Qtd substituída pelo Yahoo', ['todas', 'só substituídas', 'sem substituição'], key='qtd_yahoo')
metrica = sb.radio('Métrica principal', ['PD_RN', 'PD_RW'], key='metrica')
DDc = 'DD' if metrica == 'PD_RN' else 'DD_RW'
usa_log = sb.checkbox('Escala log no slider de PD', key='pd_log')
if usa_log:
    lo, hi = sb.slider('PD (log10)', -6.0, 0.0, (-6.0, 0.0), 0.1, key='pd_slider_log'); pmin, pmax = (0.0 if lo <= -6.0 else 10 ** lo), 10 ** hi
else:
    pmin, pmax = sb.slider('PD', 0.0, 1.0, (0.0, 1.0), 0.001, key='pd_slider')

def filtra(D):
    m = D.status.isin(status) if status else pd.Series(True, index=D.index)
    if busca:
        b = busca.strip().lower()
        m &= (D.empresa.fillna('').str.lower().str.contains(b, regex=False) | D.tickers_fca.fillna('').str.lower().str.contains(b, regex=False)
              | D.ticker.fillna('').str.lower().str.contains(b, regex=False) | D.cnpj.str.contains(re.sub(r'\D', '', b) or '@@', regex=False)
              | D.cnpj.str.lower().str.contains(b, regex=False))
    if setores: m &= D.setor.isin(setores)
    if flags_sel:
        tem = D.lista_flags.map(lambda l: any(f in l for f in flags_sel)); m &= tem if modo_flag == 'contém alguma' else ~tem
    if metodos: m &= D.metodo.isin(metodos)
    if exc_iliq: m &= ~D['ilíquido']
    if so_rj: m &= D.caso_conhecido
    if qtd_y == 'só substituídas': m &= D.qtd_yahoo
    elif qtd_y == 'sem substituição': m &= ~D.qtd_yahoo
    p = D[metrica]; m &= p.isna() | ((p >= pmin) & (p <= pmax))
    return D[m]

F = filtra(R); A = R[R.status == 'analisada']; FA = F[F.status == 'analisada']
params = carrega_opc('params', data + '.json') or {}
tabs = st.tabs(['Visão geral', 'Tabela', 'Empresa', 'Ranking', 'Sanidade', 'Tratamento de preços e exclusões', 'Artigo'])

# ---------------------------------------------------------------- 1. visão geral
with tabs[0]:
    c = st.columns(6)
    c[0].metric('Analisadas', f'{len(FA)}'); c[1].metric('Excluídas', f'{int((F.status == "excluída").sum())}')
    c[2].metric(f'{metrica} mediana', f3(FA[metrica].median())); c[3].metric('% ilíquidos', f3(100 * FA['ilíquido'].mean() if len(FA) else np.nan))
    c[4].metric('CDI a.a. % / r contínuo', f"{f3(params.get('cdi_pct'))} / {f3(params.get('r_continuo'))}" if params else '—')
    c[5].metric('Prêmio CAPM', f3(params.get('premio')) if params else '—')
    if 'tickers_falha_download' in params:
        st.caption(f"Download do Yahoo: **{params['tickers_falha_download']}** tickers sem preço após as tentativas; **{params.get('tickers_recuperados_historico', 0)}** recuperados pelo histórico "
                   f"(flag «preço do histórico (falha no download)»)" + (f": {', '.join(params['lista_recuperados_historico'])}" if params.get('lista_recuperados_historico') else '') + '.')
    if FA.empty: st.warning('Nenhuma empresa analisada com os filtros atuais.')
    else:
        g1, g2 = st.columns(2)
        g1.plotly_chart(px.histogram(FA, x=DDc, nbins=40, color_discrete_sequence=[C_AZ], title=f'Distribuição de {DDc}').update_layout(bargap=0.05), use_container_width=True)
        ordem = FA.groupby('setor')[metrica].median().sort_values().index.tolist()
        g2.plotly_chart(px.box(FA, x='setor', y=metrica, category_orders={'setor': ordem}, color_discrete_sequence=[C_ESC], title=f'{metrica} por setor (ordenado pela mediana)')
                        .update_xaxes(tickangle=45), use_container_width=True)
        fig = px.scatter(FA, x='alavancagem_DP_V', y='sigma_V', color=metrica, color_continuous_scale='RdBu_r', range_color=(0, 1), hover_name='rotulo',
                         hover_data={'metodo': True, 'DD': ':.3f', 'PD_RN': ':.3f', 'PD_RW': ':.3f', 'alavancagem_DP_V': ':.3f', 'sigma_V': ':.3f'}, title='DP/V × σ_V')
        st.plotly_chart(fig.update_layout(xaxis_title='DP/V', yaxis_title='σ_V'), use_container_width=True)
        st.warning('Atenção: os métodos (iterativo, 2 eq., ingênua) dão σ_V diferentes para a mesma empresa; compare σ_V e PD dentro do mesmo método com cautela.')

# ---------------------------------------------------------------- 2. tabela
with tabs[1]:
    T = F.copy()
    if RC is not None:
        T['PD_comparação'] = T.cnpj.map(RC.set_index('cnpj')[metrica]); T[f'Δ{metrica}'] = T[metrica] - T['PD_comparação']
    cols = ['empresa', 'ticker', 'setor', 'status', 'E_mi', 'sigma_E', 'DP_mi', 'V_mi', 'sigma_V', 'alavancagem_DP_V', 'beta_V', 'DD', 'PD_RN', 'DD_RW', 'PD_RW', 'metodo', 'qtd_yahoo', 'fator_qtd_yahoo', 'flags'] \
        + (['PD_comparação', f'Δ{metrica}'] if RC is not None else [])
    T = T[[c for c in cols if c in T]].sort_values(metrica, ascending=False)
    num = {c: st.column_config.NumberColumn(format='%.3f') for c in T.columns if T[c].dtype.kind == 'f'}
    num.update({'E_mi': st.column_config.NumberColumn('E (R$ mi)', format='%.3f'), 'DP_mi': st.column_config.NumberColumn('DP (R$ mi)', format='%.3f'),
                'V_mi': st.column_config.NumberColumn('V (R$ mi)', format='%.3f')})
    num.update({'qtd_yahoo': st.column_config.CheckboxColumn('Qtd substituída (Yahoo)'), 'fator_qtd_yahoo': st.column_config.NumberColumn('Fator qtd Yahoo/CVM', format='%.3f')})
    st.dataframe(T, column_config=num, use_container_width=True, hide_index=True, height=520)
    d1, d2 = st.columns(2)
    d1.download_button('Baixar CSV', T.to_csv(index=False, float_format='%.3f').encode('utf-8'), f'kmv_{data}.csv', 'text/csv', key='dl_csv')
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine='openpyxl') as xw: T.round(3).to_excel(xw, index=False, sheet_name='Recorte')
    d2.download_button('Baixar XLSX', bio.getvalue(), f'kmv_{data}.xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', key='dl_xlsx')

# ---------------------------------------------------------------- 3. empresa
with tabs[2]:
    if A.empty: st.info('Sem empresas analisadas nesta rodada.')
    else:
        opts = A.sort_values('empresa').rotulo.tolist()
        sel = st.selectbox('Empresa', opts, index=0, key='empresa_sel')
        row = A[A.rotulo == sel].iloc[0]
        c = st.columns(6)
        c[0].metric('E (R$ mi)', f3(row.E_mi)); c[1].metric('σ_E', f3(row.sigma_E)); c[2].metric('DP (R$ mi)', f3(row.DP_mi)); c[3].metric('V (R$ mi)', f3(row.V_mi))
        c[4].metric('σ_V', f3(row.sigma_V)); c[5].metric('β_V', f3(row.beta_V))
        c = st.columns(6)
        c[0].metric('DD', f3(row.DD)); c[1].metric('PD_RN', f3(row.PD_RN)); c[2].metric('PD_RW', f3(row.PD_RW)); c[3].metric('Data do balanço', str(row.data_balanco))
        c[4].metric('Fonte', str(row.fonte_balanco)); c[5].metric('Método', str(row.metodo))
        st.caption('Flags: ' + (row['flags'] if row['flags'] else '—'))
        if row.qtd_yahoo:
            st.warning(f"Quantidade de ações substituída pela do Yahoo (grupamento/escala pós-ITR): fator {f3(row.fator_qtd_yahoo)}; E antes da correção ≈ R$ {f3(row.E_mi / row.fator_qtd_yahoo)} mi, depois R$ {f3(row.E_mi)} mi. Ler com cautela.")
        st.table(pd.DataFrame({'Item': ['PC', 'PNC', 'DP = PC + 0,5·PNC'], 'R$ mi': [f3(row.PC_mi), f3(row.PNC_mi), f3(row.DP_mi)]}))
        # preço do ticker de σ_E com pregões descartados
        pr = carrega_opc('precos', data + '.parquet')
        if pr is not None: pr = pr.assign(date=pd.to_datetime(pr.date))
        if pr is not None:
            p = pr[pr.ticker == row.ticker].sort_values('date'); p['date'] = pd.to_datetime(p.date)
            rem = {pd.Timestamp(x.split(':')[1]) for x in str(row.get('datas_removidas', '')).split('; ') if x.startswith(f'{row.ticker}:')} if isinstance(row.get('datas_removidas'), str) else set()
            ok = p[(p.volume > 0) & ~p.date.isin(rem)]; bad = p[p.date.isin(rem)]
            fp = go.Figure(); fp.add_scatter(x=ok.date, y=ok.close, name='close (pregões válidos)', line=dict(color=C_ESC))
            if len(bad): fp.add_scatter(x=bad.date, y=bad.close, mode='markers', name='descartados', marker=dict(color=C_VM, size=9, symbol='x'))
            st.plotly_chart(fp.update_layout(title=f'Preço de {row.ticker} (σ_E) — escala log', yaxis_type='log', legend=dict(orientation='h', y=-0.25)), use_container_width=True)
        # evolução entre as rodadas
        H = carrega_todas(); H = H[(H.cnpj == row.cnpj) & (H.status == 'analisada')]
        fe = go.Figure(); fe.add_scatter(x=H.rodada, y=H.DD, mode='lines+markers', name='DD', line=dict(color=C_AZ))
        fe.add_scatter(x=H.rodada, y=H.PD_RN, mode='lines+markers', name='PD_RN', yaxis='y2', line=dict(color=C_VM))
        st.plotly_chart(fe.update_layout(title='Evolução entre as rodadas', yaxis2=dict(overlaying='y', side='right', range=[0, 1], title='PD'), yaxis_title='DD',
                                         xaxis=dict(type='category'), legend=dict(orientation='h', y=-0.25)), use_container_width=True)
        modo = st.radio('Drift da projeção', ['μ = r (risco-neutro)', 'μ = m_CAPM (real-world)'], index=1, key='drift', horizontal=True)
        S = carrega_opc('series', data + '.parquet')
        if S is not None and pr is not None:
            fig, rec = figs.ficha_fig(types.SimpleNamespace(**row.to_dict()), S, pr, data, params.get('r_continuo', np.log(1.1365)), 'RW' if modo.startswith('μ = m') else 'RN')
            st.pyplot(fig); plt.close(fig)
            st.caption('Ficha no padrão do artigo (cinza): trajetória de V_t, difusão ±1/±2σ, densidade de V_T deitada no horizonte, área abaixo do DP (PD), seta do DD e payoff com a mesma densidade.'
                       + (' Trajetória de V_t reconstruída a partir do preço (sem série completa do método iterativo).' if rec else ''))
        else: st.info('Sem séries/preços nesta rodada para desenhar a ficha.')

# ---------------------------------------------------------------- 4. ranking
with tabs[3]:
    n = st.slider('Top N', 5, 100, 20, key='topn')
    st.subheader(f'Maiores {metrica}')
    st.dataframe(FA.sort_values(metrica, ascending=False).head(n)[['empresa', 'ticker', 'setor', 'sigma_V', 'alavancagem_DP_V', DDc, metrica, 'metodo']],
                 column_config={c: st.column_config.NumberColumn(format='%.3f') for c in ['sigma_V', 'alavancagem_DP_V', DDc, metrica]}, hide_index=True, use_container_width=True)
    if RC is None: st.info('Escolha uma data de comparação na barra lateral para ver as maiores pioras e melhoras.')
    else:
        V2 = FA.assign(antes=FA.cnpj.map(RC.set_index('cnpj')[metrica])); V2['variação'] = V2[metrica] - V2.antes; V2 = V2.dropna(subset=['variação'])
        cc = {c: st.column_config.NumberColumn(format='%.3f') for c in ['antes', metrica, 'variação']}
        a, b = st.columns(2)
        a.subheader('Maiores pioras'); a.dataframe(V2.sort_values('variação', ascending=False).head(n)[['empresa', 'ticker', 'antes', metrica, 'variação']], column_config=cc, hide_index=True)
        b.subheader('Maiores melhoras'); b.dataframe(V2.sort_values('variação').head(n)[['empresa', 'ticker', 'antes', metrica, 'variação']], column_config=cc, hide_index=True)

# ---------------------------------------------------------------- 5. sanidade
with tabs[4]:
    y = A.caso_conhecido.astype(int).values
    g = A.assign(grupo=np.where(A.caso_conhecido, 'RJ/estresse conhecido', 'demais'))
    resumo = g.groupby('grupo').agg(Empresas=('cnpj', 'size'), PD_RN_mediana=('PD_RN', 'median'), PD_RW_mediana=('PD_RW', 'median'), DD_mediana=('DD', 'median'), DD_RW_mediana=('DD_RW', 'median')).reset_index()
    st.dataframe(resumo, column_config={c: st.column_config.NumberColumn(format='%.3f') for c in resumo.columns if c not in ('grupo', 'Empresas')}, hide_index=True)
    c = st.columns(2); c[0].metric('AUC PD_RN', f3(auc(A.PD_RN.values, y))); c[1].metric('AUC PD_RW', f3(auc(A.PD_RW.values, y)))
    fh = px.histogram(g, x=metrica, color='grupo', barmode='overlay', opacity=0.6, nbins=40, color_discrete_map={'RJ/estresse conhecido': C_VM, 'demais': C_AZ}, title=f'{metrica}: conhecidos × demais')
    st.plotly_chart(fh, use_container_width=True)
    K = R[R.caso_conhecido].copy(); K['percentil'] = K[metrica].map(lambda p: (A[metrica] <= p).mean() if pd.notna(p) else np.nan)
    st.subheader('Casos conhecidos')
    st.dataframe(K.sort_values(metrica, ascending=False)[['empresa', 'ticker', 'status', 'motivo_exclusao', 'DD', 'PD_RN', 'PD_RW', 'percentil', 'flags']],
                 column_config={c: st.column_config.NumberColumn(format='%.3f') for c in ['DD', 'PD_RN', 'PD_RW', 'percentil']}, hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- 6. tratamento e exclusões
with tabs[5]:
    TR = carrega_opc('tratamento', data + '.csv')
    st.subheader('Quantidade de ações: divergências sem resolução')
    SR = R[(R.status == 'analisada') & R['flags'].fillna('').str.contains('qtd divergente sem resolução')].copy()
    for c_ in ('razao_yahoo_cvm', 'pvpa_cvm', 'pvpa_yahoo'):
        if c_ not in SR: SR[c_] = np.nan
    if SR.empty: st.info('Nenhuma divergência de quantidade sem resolução nesta rodada.')
    else:
        st.dataframe(SR[['empresa', 'ticker', 'razao_yahoo_cvm', 'pvpa_cvm', 'pvpa_yahoo', 'PD_RN']].rename(columns={'razao_yahoo_cvm': 'Razão Yahoo/CVM', 'pvpa_cvm': 'P/VPA (CVM)', 'pvpa_yahoo': 'P/VPA (Yahoo)'}),
                     column_config={c: st.column_config.NumberColumn(format='%.3f') for c in ['Razão Yahoo/CVM', 'P/VPA (CVM)', 'P/VPA (Yahoo)', 'PD_RN']}, hide_index=True, use_container_width=True)
        st.caption('Conferir no RI da companhia e preencher `src/qtd_manual.csv` (ticker, qtd_on, qtd_pn, data_ref, fonte, observacao). A linha tem prioridade sobre qualquer decisão e a quantidade vale para a janela inteira (já após todos os splits).')
    st.subheader('Tratamento de preços')
    if TR is None or TR.empty: st.info('Sem tratamentos nesta rodada.')
    else:
        TR = TR.copy(); TR['PD_RN antes (ref)'] = TR.cnpj.map(ref_pd()); TR['PD_RN depois'] = TR.cnpj.map(R.set_index('cnpj').PD_RN)
        st.dataframe(TR.drop(columns=[c for c in ('cnpj', 'datas_pass1', 'datas_pass2', 'datas_close_baixo') if c in TR]),
                     column_config={c: st.column_config.NumberColumn(format='%.3f') for c in TR.columns if TR[c].dtype.kind == 'f'}, hide_index=True, use_container_width=True)
    st.subheader('Exclusões')
    X = R[R.status == 'excluída']
    st.dataframe(X.motivo_exclusao.value_counts().rename_axis('Motivo').reset_index(name='Empresas'), hide_index=True)
    st.dataframe(X[['empresa', 'cnpj', 'setor', 'tickers_fca', 'motivo_exclusao', 'flags', 'situacao_cvm', 'situacao_emissor']], hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- 7. artigo
with tabs[6]:
    st.subheader('Artigo (PDF)')
    if os.path.exists(PDF_ARTIGO):
        gerado = datetime.datetime.fromtimestamp(os.path.getmtime(PDF_ARTIGO)).strftime('%d/%m/%Y %H:%M')
        st.write(f'PDF gerado em **{gerado}** · rodada mais recente do histórico: **{datas[-1]}**')
        with open(PDF_ARTIGO, 'rb') as fh:
            st.download_button('Baixar PDF do artigo', fh.read(), 'KMV_B3_artigo.pdf', 'application/pdf', key='dl_artigo')
        Rl = carrega(datas[-1]); Al = Rl[Rl.status == 'analisada']; yl = Al.caso_conhecido.astype(int).values
        c = st.columns(3); c[0].metric('Amostra (analisadas)', f'{len(Al)}'); c[1].metric('AUC PD_RN', f3(auc(Al.PD_RN.values, yl))); c[2].metric('PD_RN mediana', f3(Al.PD_RN.median()))
    else:
        st.info('O PDF do artigo ainda não foi gerado. Rode `python run_all.py --artigo` (ou `python artigo/gerar_artigo.py`); é preciso ter o MiKTeX instalado (https://miktex.org). '
                'O agendamento (`run_kmv.bat`) gera o PDF às sextas-feiras.')
