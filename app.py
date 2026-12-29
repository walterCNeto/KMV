"""App Streamlit de acompanhamento do Merton/KMV (B3). Lê somente saida/historico/. Uso: streamlit run app.py"""
import glob, hashlib, html, io, json, os, re, subprocess, sys, types, datetime, unicodedata
import numpy as np, pandas as pd, plotly.graph_objects as go, plotly.express as px, streamlit as st
from scipy.stats import norm, rankdata

BASE = os.path.dirname(os.path.abspath(__file__))
HIST = os.path.join(BASE, 'saida', 'historico')
st.set_page_config(page_title='Risco de Crédito — Mercado', layout='wide')

sys.path.insert(0, os.path.join(BASE, 'src'))
import qualidade  # rodada degradada (src/qualidade.py)
import cnpj as mod_cnpj  # CNPJ numérico e alfanumérico (src/cnpj.py)
import conhecidos  # lista única de casos conhecidos (src/conhecidos.py)
import formato as fmt  # formatação pt-BR só para exibição (src/formato.py); CSV/XLSX seguem com valores crus
import edf as edf_mod  # calibragem DD→EDF e divergências (src/edf.py)
import exporta_analitico  # XLSX de resultados analíticos (src/exporta_analitico.py)
import fontes  # contingência das fontes externas (src/fontes.py)
import recalibragem, recalibragem_app  # recalibragem periódica com aprovação (src/recalibragem.py)
import matrizes as mz  # zonas e faixas das matrizes de PD por escore (src/matrizes.py)
from provisao import layout as prov_layout, pd as prov_pd, ecl as prov_ecl, simulada as prov_sim  # provisão corporate (src/provisao/)
from alertas import layout as al_layout, sinais as al_sinais, simulada as al_sim, xlsx as al_xlsx, metodo as al_metodo, relatorio_pdf as al_pdf  # sinais de alerta (src/alertas/)
from aplicacoes import aderencia, consistencia as cons, curvas as cv, historico, juros, marcacao as marc_mod, marcacao_rodada as marc_rod, pd_implicita  # marcação a mercado (aplicações)
sys.path.insert(0, os.path.join(BASE, 'relatorio'))
import matplotlib.pyplot as plt
import figs  # figuras do relatório (relatorio/figs.py): fichas de Merton
PDF_RELATORIO = os.path.join(BASE, 'saida', 'relatorio', 'KMV_B3_relatorio.pdf')
C_ESC, C_AZ, C_VM, C_CZ, C_RD = '#44546a', '#2f5d8a', '#9a3b3b', '#7f8c8d', '#b8860b'

st.markdown('''<style>
.kmv-card{border:1px solid rgba(128,128,128,.35);border-radius:8px;padding:.55rem .8rem;margin-bottom:.6rem;min-height:4.4rem}
.kmv-l{font-size:.82rem;opacity:.7;line-height:1.2}
.kmv-v{font-size:1.45rem;font-weight:600;line-height:1.3;overflow-wrap:anywhere}
</style>''', unsafe_allow_html=True)

def cartao(col, rotulo, valor, exato=''):
    """Cartão de indicador em HTML: o valor sai inteiro (st.metric trunca com «…»); o valor exato fica no tooltip."""
    e = lambda t: html.escape(str(t)).replace('$', '&#36;')   # '$' em HTML/markdown viraria LaTeX
    col.markdown(f'<div class="kmv-card" title="{e(exato or valor)}"><div class="kmv-l">{e(rotulo)}</div><div class="kmv-v">{e(str(valor))}</div></div>', unsafe_allow_html=True)

def cartoes(itens, por_linha=4):
    """itens: (rótulo, valor formatado, valor exato). No máximo `por_linha` cartões por linha."""
    for i in range(0, len(itens), por_linha):
        cols = st.columns(por_linha)
        for c_, it in zip(cols, itens[i:i + por_linha]): cartao(c_, *it)

def _largura(n): return 'small' if n <= 9 else 'medium' if n <= 24 else 'large'

def sem_acento(t):
    """Texto para busca: sem acentos (NFKD) e em minúsculas."""
    return ''.join(c for c in unicodedata.normalize('NFKD', str(t)) if not unicodedata.combining(c)).lower()

def contem(col, b):
    """Máscara: o texto da coluna, sem acento, contém `b` (já normalizado). Vale para coluna vazia ou toda nula."""
    return col.fillna('').map(sem_acento).astype(str).str.contains(b, regex=False).astype(bool)

def num(x):
    """Coluna numérica vinda de map/merge/CSV: no pandas 3, map sobre série vazia devolve str e a aritmética quebra."""
    return pd.to_numeric(x, errors='coerce')

def vazio(df, motivo):
    """True (com st.info do motivo) quando não há linhas: quem chama pula gráficos e tabelas."""
    if len(df): return False
    st.info(motivo.replace('$', '&#36;')); return True

OPCIONAIS = {'fator_qtd_yahoo', 'razao_yahoo_cvm', 'pvpa_cvm', 'pvpa_yahoo'}

def mostra(df, rotulos=None, **kw):
    """st.dataframe com Styler.format pt-BR (exibição formatada, ordenação numérica) e cabeçalhos com unidade; larguras que não cortam números."""
    rot = {**fmt.ROTULOS, **(rotulos or {})}; fm, cfg = {}, {}
    for c in df.columns:
        t = fmt.tipo_coluna(c); f = fmt.FUNCOES[t] if t else (fmt.auto if df[c].dtype.kind == 'f' else None); nome = rot.get(c, c)
        if f is not None:
            fm[nome] = f; n = max([len(nome) + 3] + [len(f(v)) for v in df[c].dropna().unique()[:5000]] + [0]); cfg[nome] = st.column_config.Column(nome, width=_largura(n))
        elif df[c].dtype == bool: cfg[nome] = st.column_config.CheckboxColumn(nome)
    d2 = df.rename(columns={c: rot[c] for c in df.columns if c in rot})
    for c in df.columns:  # colunas numéricas opcionais: texto com '–' no NaN (a ordenação passa a ser textual)
        if c in OPCIONAIS:
            nome = rot.get(c, c); d2[nome] = d2[nome].map(fmt.num); fm.pop(nome, None)
    for c in ('empresa', 'setor'):  # largura fixa; texto completo no tooltip do cabeçalho e ao selecionar a célula
        if c in df.columns: nome = rot.get(c, c); cfg[nome] = st.column_config.TextColumn(nome, width=220, help=f'{nome}: largura fixa; selecione a célula para ver o texto completo')
    kw.setdefault('hide_index', True); kw.setdefault('width', 'stretch')
    st.dataframe(d2.style.format(fm, na_rep='–'), column_config=cfg, **kw)

def graf(fig, **kw):
    """Plotly pt-BR: separadores ',.' (decimal vírgula, milhar ponto). Legenda sempre vertical, colada à direita do gráfico e alinhada ao topo: não encavala com o eixo x nem se afasta em gráficos altos."""
    fig.update_layout(legend=dict(orientation='v', yanchor='top', y=1, xanchor='left', x=1.01, font=dict(size=11), title_font=dict(size=11)))
    st.plotly_chart(fig.update_layout(separators=',.'), width='stretch', **kw)

PCT2 = dict(tickformat='.2%', hoverformat='.2%')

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
    for c_ in ('EDF', 'EDF_DD_Z'):
        if c_ not in R: R[c_] = np.nan   # rodadas anteriores à calibragem DD→EDF
    if 'edf_flag' not in R: R['edf_flag'] = ''
    R['edf_flag'] = R['edf_flag'].astype(object).fillna('')
    if 'edf_dd_baixo' not in R: R['edf_dd_baixo'] = ''
    R['edf_dd_baixo'] = R['edf_dd_baixo'].astype(object).fillna('')
    R['lista_flags'] = R['flags'].map(lambda s: sorted({base_flag(x) for x in s.split('; ') if x}))
    R['raiz'] = R.ticker.fillna(R.tickers_fca.fillna('').str.split(',').str[0]).str[:4]
    R['caso_conhecido'] = conhecidos.caso_conhecido(R, data)  # inclui default nos 24 meses até a data da rodada
    R['ilíquido'] = R['flags'].str.contains('ilíquido')
    for c_ in ('preco_defasado', 'edf_congelada'): R[c_] = R[c_].eq(True) if c_ in R else False      # rodadas anteriores: sem as colunas
    if 'edf_ultima' not in R: R['edf_ultima'] = np.nan
    for c_ in ('data_edf_ultima', 'data_ultimo_negocio'): R[c_] = R[c_].astype(object).fillna('') if c_ in R else ''
    R['qtd_yahoo'] = R['flags'].str.contains('qtd substituída pelo Yahoo|evento pós-ITR registrado no Yahoo|evento registrado no Yahoo e não refletido|qtd manual')
    if 'fator_qtd_yahoo' not in R: R['fator_qtd_yahoo'] = np.nan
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

NOMES_ESCORES = {'altman_z': 'Altman Z (1968)', 'altman_zl': 'Altman Z′', 'altman_zll': 'Altman Z″', 'altman_zem': 'Altman Z″-EM', 'springate': 'Springate',
                 'zmijewski': 'Zmijewski (P)', 'kanitz': 'Kanitz', 'z_estab': 'Z de estabilidade (financeiras)'}

@st.cache_data
def carrega_arquivo(prefixo, data):
    """escores_<data>.csv / matrizes_<data>.csv; sem o da data, o mais recente que existir (None se não houver). Retorna (DataFrame, data do arquivo)."""
    fs = sorted(glob.glob(os.path.join(HIST, f'{prefixo}_????-??-??.csv')))
    alvo = os.path.join(HIST, f'{prefixo}_{data}.csv'); f = alvo if os.path.exists(alvo) else (fs[-1] if fs else None)
    if f is None: return None, None
    return pd.read_csv(f, dtype={'cnpj': str, 'linha': str, 'coluna': str}, keep_default_na=False, na_values=['']), re.search(r'(\d{4}-\d{2}-\d{2})', f).group(1)

def auc(score, y):
    ok = np.isfinite(score); s, y = np.asarray(score)[ok], np.asarray(y)[ok]
    n1 = int(y.sum()); n0 = len(y) - n1
    return np.nan if n1 == 0 or n0 == 0 else (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

@st.cache_data
def carrega_marcacao(dm):
    """Insumos da calculadora na data-base: papéis, fluxos, negócios em spread, curvas de crédito, calibragem e parâmetros da ETTJ gravada (a curva em si não vai para o cache)."""
    le = lambda n: pd.read_parquet(os.path.join(HIST, f'{n}_{dm}.parquet'))
    Q = pd.read_parquet(os.path.join(HIST, 'anbima_ettj.parquet')); Q = Q[Q.data == dm].set_index('curva')[historico.PARAMS]
    ettj = (tuple(Q.loc['pre']), tuple(Q.loc['ipca']))
    C_ = json.load(open(os.path.join(BASE, 'src', 'aplicacoes', 'calibragem_spread.json'), encoding='utf-8'))
    P = le('marcacao_insumos')
    for c_ in ('evento', 'raiz', 'flags'): P[c_] = P[c_].fillna('')
    CS = le('marcacao_curva') if os.path.exists(os.path.join(HIST, f'marcacao_curva_{dm}.parquet')) else None
    return P, le('marcacao_fluxos'), le('marcacao_negocios'), le('curvas_credito'), C_, ettj, CS

def calculadora_marcacao():
    """Calculadora da aba Instrumentos. Em função: os nomes daqui (P, F, m...) não podem sobrescrever os globais das outras abas."""
    # ------------------------------------------------------------ calculadora de marcação (aplicacoes/marcacao.py)
    st.markdown('---')
    st.subheader('Calculadora de marcação a mercado')
    bases = sorted((re.search(r'(\d{4}-\d{2}-\d{2})', f).group(1) for f in glob.glob(os.path.join(HIST, 'marcacao_insumos_????-??-??.parquet'))), reverse=True)
    if not bases: st.info('Ainda não há insumos de marcação. Rode `python run_aplicacoes.py`.')
    else:
        c_ = st.columns(4)
        dm = c_[0].selectbox('Data-base', bases, key='mc_data')
        n_dias = int(c_[1].number_input('Janela de negócios n (dias úteis)', 1, 20, marc_mod.N_DIAS, key='mc_n'))
        filtro = float(c_[2].number_input('Consistência dos negócios: piso d (bps)', 10.0, 1000.0, marc_mod.FILTRO_BP, 10.0, key='mc_filtro'))
        minimo = int(c_[3].number_input('Mínimo de negócios', 1, 100, marc_mod.MIN_NEGOCIOS, key='mc_min'))
        P, FX, NG, S_, C_, ettj, CS_ = carrega_marcacao(dm)
        curva = juros.flat_forward(juros.curva_de_params(*ettj, dm))
        T_ = marc_mod.carrega_tolerancias(); U = P[marc_rod.universo_mask(P)]
        modo = st.radio('Papel', ['cadastrado', 'sem cadastro (informar)'], horizontal=True, key='mc_modo')
        alvo = F = neg = None
        if modo == 'cadastrado':
            sem_cad = P.falta_cadastro.fillna(False).astype(bool) if 'falta_cadastro' in P else pd.Series(False, index=P.index)      # universo B3 sem cadastro completo: informativo
            ver_b3 = st.checkbox(f'Incluir o universo B3 sem cadastro completo ({int(sem_cad.sum())} papéis, informativo: ficam sem marcação)', key='mc_b3')
            Pl = P if ver_b3 else P[~sem_cad]
            nomes_mc = dict(zip(Pl.papel, Pl.emissor.fillna('')))
            k = st.selectbox('Escolher papel', sorted(nomes_mc), format_func=lambda v, n_=nomes_mc: f'{v} · {n_[v]}', key='mc_papel')
            alvo = P[P.papel == k].iloc[0].to_dict(); F = FX[FX.papel == k]; neg = NG[NG.papel == k]
        else:
            dev = P[P.raiz != ''].drop_duplicates('raiz').sort_values('emissor')
            rotulo_mc = dict(zip(dev.raiz, dev.emissor.astype(str)))
            c_ = st.columns(4)
            rz = c_[0].selectbox('Devedor / emissor', list(rotulo_mc), format_func=lambda v, r_=rotulo_mc: r_[v], key='mc_dev')
            idx = c_[1].selectbox('Indexador', list(marc_mod.IDX), key='mc_idx')
            venc = c_[2].date_input('Vencimento', datetime.date.fromisoformat(dm) + datetime.timedelta(days=5 * 365), min_value=datetime.date.fromisoformat(dm) + datetime.timedelta(days=30),
                                    max_value=datetime.date(2070, 12, 31), format='DD/MM/YYYY', key='mc_venc')
            dur = float(c_[3].number_input('Duration (anos)', 0.1, 40.0, 3.0, 0.1, key='mc_dur'))
            c_ = st.columns(4)
            taxa_em = float(c_[0].number_input('Taxa de emissão (% a.a.; no %DI, o percentual)', 0.0, 300.0, 100.0 if idx == '%DI' else 2.0 if idx == 'DI+' else 6.0, key=f'mc_taxa_{idx}'))
            vna = float(c_[1].number_input('VNA (saldo atualizado)', 0.01, 1e9, 1000.0, key='mc_vna'))
            pulv = c_[2].checkbox('Lastro pulverizado (amortiza, com CPR)', key='mc_pulv')
            cpr = float(c_[2].number_input('CPR (% a.a.)', 0.0, 60.0, 100 * marc_mod.CPR, key='mc_cpr')) / 100
            isento = c_[3].checkbox('Isento (Lei 12.431, CRI/CRA)', value=True, key='mc_isento')
            o = P[P.raiz == rz].iloc[0]
            F = marc_mod.cronograma(vna, dm, venc, idx, curva, c=0.0 if idx == '%DI' else taxa_em / 100, p=taxa_em / 100 if idx == '%DI' else 1.0, cpr=cpr if pulv else 0.0, amortiza=pulv, meses=1 if pulv else 6)
            lgd_q = cv.carrega_lgd()['quirografaria']
            lnE = float(np.log(o.valor_mercado)) if pd.notna(o.valor_mercado) and o.valor_mercado > 0 else None
            sm = marc_mod.spread_modelo_emissor(S_, o.cnpj_kmv, idx, dur, isento, C_, lgd_q, lnE)
            alvo = marc_mod.alvo_sem_cadastro(P, U, rz, idx, isento, dur, sm, vna, lgd_q); alvo['taxa_emissao'] = taxa_em; neg = NG.iloc[:0]
        if F is None or not len(F): st.warning('Papel sem fluxo de caixa: ' + str(alvo.get('flags') or 'sem cadastro'))
        else:
            f_pr = os.path.join(HIST, f'premio_isencao_{dm}.csv'); PR_ = pd.read_csv(f_pr) if os.path.exists(f_pr) else None      # prêmio de isenção da rodada
            f_par = os.path.join(HIST, f'marcacao_parametros_{dm}.json'); par_run = json.load(open(f_par, encoding='utf-8')) if os.path.exists(f_par) else {}      # parâmetros da rodada
            par_mc = dict(n=n_dias, filtro_bp=filtro, min_negocios=minimo, curva_spread=CS_, premios=PR_, **{k: par_run[k] for k in ('tratamento_default', 'ordem_fontes') if k in par_run})
            m = marc_mod.marca(alvo, F, curva, neg, T_, dm, **par_mc)
            nv = lambda v, d=3: '–' if v is None or not np.isfinite(v) else fmt.num(v, d)
            cartoes([('Taxa em % do DI', nv(m['taxa_pct_di']) + ('%' if np.isfinite(m['taxa_pct_di']) else ''), ''), (f'Taxa na forma do papel ({alvo["indexador"]})', nv(m['taxa_pct']), ''),
                     ('PU', nv(m['pu']), ''), ('% do PU par', nv(m['pct_par']), '')])
            if not m['degrau']: st.info(m['metodo'][0].upper() + m['metodo'][1:] + '.')
            if m['aviso']: st.warning(m['aviso'])
            cartoes([('Critério / método', m['metodo'], f'nível CPC 46: {m["nivel_cpc46"] or "–"}'), ('Faixa de incerteza (p90)', f'±{nv(m["p90_bps"], 1)} bps · ±{nv(m["faixa_pu"])} PU', f'PU {nv(m["pu_min"])} a {nv(m["pu_max"])}'),
                     ('Spread equivalente (bps)', nv(m['spread_bps'], 1), ''), ('Diferença contra o modelo', f'{nv(m["dif_modelo_pu"])} PU · {nv(m["dif_modelo_bps"], 1)} bps', f'preço de modelo {nv(m["pu_modelo"])}')])
            pesos_ = '' if not np.isfinite(m['peso_comparaveis']) else f' Pesos: comparáveis {nv(m["peso_comparaveis"])}, modelo {nv(m["peso_modelo"])}.'
            f_ds = os.path.join(HIST, f'debentures_spread_{dm}.csv')
            porte_ = None
            if C_.get('porte'):
                v_ = P[P.cnpj_kmv.notna() & (P.valor_mercado > 0)]; porte_ = dict(gamma=C_['porte']['gamma'], media=C_['porte']['media_lnE'], lnE=dict(zip(v_.cnpj_kmv, np.log(v_.valor_mercado.astype(float)))))
            x_ = pd.DataFrame([dict(alvo, incentivada=alvo['classe'] == 'isento', **{k_: m[k_] for k_ in ('degrau', 'spread_bps', 'n_negocios', 'dias_com_negocio', 'volume_janela')})])
            sp_ = pd_implicita.por_papel(x_, C_, porte_, PR_, pd_implicita.intervalos_l(pd.read_csv(f_ds), porte_) if os.path.exists(f_ds) else None,
                                         (par_run.get('alpha_qp', C_['alpha']), par_run.get('beta_qp', C_['beta'])), pd_implicita.subsidiarias(HIST, dm)).iloc[0]
            if np.isfinite(sp_.pd_12m):
                pc_ = lambda v: fmt.num(100 * v, 3) + '%'
                cartoes([('PD implícita no spread (12 meses)', pc_(sp_.pd_12m), f'faixa {pc_(sp_.pd_p_inf)} a {pc_(sp_.pd_p_sup)} · grau {pd_implicita.rotulo_grau(sp_.pd_12m)}'),
                         ('Flags', sp_.pd_flags or 'nenhuma', f'spread de crédito {nv(sp_.spread_credito_bps, 3)} bps'),
                         ('Convertida por α,β (informativa)', pc_(sp_.pd_p_alfabeta), 'não usada no S4')], 3)
                st.caption('PD neutra ao risco, 1 − exp(−(spread − ℓ)/LGD): teto da PD real. Não altera PU, spread, critério nem nível CPC 46.')
            st.caption(f'Negócios usados na janela: {m["n_negocios"]}. Comparáveis: {m["n_comparaveis"]}. Outros papéis do emissor: {m["n_emissor"]}. Dispersão: {nv(m["dispersao_bps"], 1)} bps.{pesos_}')
            st.markdown('**Calculadora: taxa ou PU informado**')
            c_ = st.columns(3); tipo_ = c_[0].radio('Informar', ['taxa', 'PU'], horizontal=True, key='mc_tipo')
            ini_ = m['taxa_pct'] if tipo_ == 'taxa' else m['pu']
            val_ = float(c_[1].number_input(f'{"Taxa na forma do papel (" + alvo["indexador"] + ", %)" if tipo_ == "taxa" else "PU"}', 0.0, 1e9, float(ini_) if np.isfinite(ini_) else 1.0, 0.01,
                                            key=f'mc_val_{tipo_}_{dm}_{alvo["papel"]}', format='%.4f'))
            ci = marc_mod.calcula_informado(alvo, F, curva, neg, T_, dm, val_, 'taxa' if tipo_ == 'taxa' else 'pu', **par_mc)
            cartoes([('PU' if tipo_ == 'taxa' else f'Taxa ({alvo["indexador"]}, %)', nv(ci['pu'] if tipo_ == 'taxa' else ci['taxa_pct'], 4), f'% do PU par: {nv(ci["pct_par"])}'),
                     ('Spread equivalente (bps)', nv(ci['spread_bps'], 1), f'critério: {nv(ci["spread_criterio_bps"], 1)} bps · diferença {nv(ci["dif_criterio_bps"], 1)} bps'),
                     ('Emissão implícita', nv(ci['emissao_implicita'], 3), f'cadastro {nv(ci["emissao_cadastro"], 3)} · ' + ('DIVERGENTE' if ci['flag_emissao'] else 'compatível' if np.isfinite(ci['dif_emissao_pp']) else 'sem cadastro')),
                     ('Curva do emissor na duration', f'{nv(ci["curva_emissor_bps"], 1)} bps', f'taxa equivalente {nv(ci["curva_emissor_taxa_pct"], 3)}%'),
                     ('Desvio da curva do emissor', f'{nv(ci["desvio_emissor_bps"], 1)} bps', 'ACIMA DO P90 do critério 3' if ci['flag_desvio_emissor'] else f'p90 do critério 3: {nv(ci["p90_emissor_bps"], 1)} bps'),
                     ('Critério resultante da calculadora', ci['metodo'], f'nível CPC 46: {ci["nivel_cpc46"] if ci["nivel_cpc46"] else "–"}')], por_linha=3)
            e_, c2_ = marc_mod.conjunto_comparaveis(U, alvo)
            fig = go.Figure()
            for nome, x, cor in (('comparáveis (filtro de qualidade)', c2_, C_CZ), ('mesmo emissor', e_, C_AZ)):
                fig.add_scatter(x=x.duration, y=x.spread_ind, mode='markers', name=nome, text=x.papel, marker=dict(color=cor, size=8))
            if len(neg):
                w = neg[neg.data >= f'{marc_mod.inicio_janela(dm, n_dias):%Y-%m-%d}']
                fig.add_scatter(x=[alvo['duration']] * len(w), y=w.spread_bps, mode='markers', name='negócios do papel na janela', marker=dict(color=C_RD, symbol='x', size=7))
            if isinstance(alvo.get('raiz'), str) and alvo['raiz']:
                cnpj_k = P.cnpj_kmv[(P.raiz == alvo['raiz']) & P.cnpj_kmv.notna()]
                if len(cnpj_k):
                    o = P[P.cnpj_kmv == cnpj_k.iloc[0]].valor_mercado.iloc[0]; lnE = float(np.log(o)) if pd.notna(o) and o > 0 else None
                    g = np.linspace(0.25, max(float(alvo['duration']) * 1.8, 5.0), 40)
                    fig.add_scatter(x=g, y=[marc_mod.spread_modelo_emissor(S_, cnpj_k.iloc[0], alvo['indexador'], t_, alvo['classe'] == 'isento', C_, alvo['lgd'], lnE) for t_ in g], mode='lines',
                                    name='modelo do emissor', line=dict(color=C_VM))
            if np.isfinite(m['spread_bps']):
                fig.add_scatter(x=[alvo['duration']], y=[m['spread_bps']], mode='markers', name='marcação', marker=dict(color=C_ESC, size=14, symbol='diamond'),
                                error_y=dict(type='constant', value=m['p90_bps'] if np.isfinite(m['p90_bps']) else 0.0))
            graf(fig.update_layout(title='Spread × duration', xaxis_title='duration (anos)', yaxis_title='spread sobre a curva do indexador (bps)', legend=dict(orientation='h', y=-0.25)))
            if len(c2_) or len(e_):
                x = pd.concat([e_.assign(grupo_=' mesmo emissor'), c2_.assign(grupo_=' comparável')])
                st.dataframe(x[['grupo_', 'papel', 'emissor', 'grau', 'duration', 'spread_ind']].rename(columns={'grupo_': 'Uso', 'papel': 'Papel', 'emissor': 'Emissor', 'grau': 'Rating',
                             'duration': 'Duration', 'spread_ind': 'Spread (bps)'}).style.format({'Duration': '{:.3f}', 'Spread (bps)': '{:.3f}'}, decimal=',', thousands='.'), hide_index=True, width='stretch', height=220)
            if len(neg):
                st.dataframe(neg.sort_values('data', ascending=False)[['data', 'quantidade', 'pu_medio', 'n_negocios', 'volume', 'classe', 'spread_bps']].rename(columns={'data': 'Data', 'quantidade': 'Quantidade',
                             'pu_medio': 'PU médio', 'n_negocios': 'Negócios', 'volume': 'Volume (R$)', 'classe': 'Classificação', 'spread_bps': 'Spread (bps)'})
                             .style.format({'PU médio': '{:,.3f}', 'Volume (R$)': '{:,.2f}', 'Spread (bps)': '{:.3f}', 'Quantidade': '{:,.0f}', 'Negócios': '{:.0f}'}, decimal=',', thousands='.', na_rep='–'),
                             hide_index=True, width='stretch', height=220)
            if alvo.get('flags'): st.caption(f'Observações: {alvo["flags"]}')

# ---------------------------------------------------------------- barra lateral
datas = rodadas()
@st.cache_data(show_spinner=False)
def _pdf_relatorio(mtime):
    """Bytes do PDF do relatório, lidos uma vez; o mtime do arquivo invalida o cache quando ele é regerado."""
    with open(PDF_RELATORIO, 'rb') as fh: return fh.read()

@st.cache_data(show_spinner='Gerando a planilha…')
def _xlsx_analitico(data):
    """XLSX de resultados analíticos da rodada `data` (papéis, companhias, leia-me); cacheado pela data da rodada."""
    return exporta_analitico.xlsx_bytes(HIST, data)

c_tit, c_xls, c_pdf = st.columns([3, 1, 1], vertical_alignment='center')
c_tit.title('Risco de Crédito — Visão de Mercado'); c_tit.caption('Merton/KMV · companhias abertas e emissores de dívida da B3')
if datas and os.path.exists(os.path.join(HIST, f'marcacao_{datas[-1]}.csv')):
    try:                                                                  # falha na planilha do topo não pode derrubar o app
        _xl = _xlsx_analitico(datas[-1])
        c_xls.download_button('📊 Baixar resultados analíticos (XLSX)', _xl, f'KMV_B3_resultados_{datas[-1]}.xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                              use_container_width=True, key='dl_xlsx_topo', help='Papéis marcados e companhias analisadas da rodada mais recente, com valores crus')
        c_xls.caption('Rodada de ' + datetime.datetime.strptime(datas[-1], '%Y-%m-%d').strftime('%d/%m/%Y') + ' (atualizado a cada rodada)')
    except Exception as e_xl:
        c_xls.warning(f'Planilha de resultados indisponível nesta rodada ({type(e_xl).__name__}: {e_xl}).')
if os.path.exists(PDF_RELATORIO):
    _mt = os.path.getmtime(PDF_RELATORIO)
    c_pdf.download_button('📄 Baixar o relatório semanal (PDF)', _pdf_relatorio(_mt), 'KMV_B3_relatorio.pdf', 'application/pdf', type='primary', use_container_width=True, key='dl_relatorio_topo',
                          help='Relatório semanal: risco de crédito (PD), pricing e marcação a mercado, qualidade e controles')
    c_pdf.caption('Relatório de ' + datetime.datetime.fromtimestamp(_mt).strftime('%d/%m/%Y') + ' (atualizado às sextas)')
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
_fontes = carrega_opc('fontes', data + '.csv')
if _fontes is not None and len(fontes.fora_do_normal(_fontes)):      # faixa de defasagem: fonte, data do dado, defasagem e motivo
    st.warning('**Fontes em contingência nesta rodada**\n\n' + '\n'.join(f'- {a}' for a in fontes.avisos(_fontes)).replace('$', '&#36;'))
busca = sb.text_input('Buscar (nome, ticker ou CNPJ)', key='busca')
setores = sb.multiselect('Setor', sorted(R.setor.dropna().unique()), key='setor')
status = sb.multiselect('Status', ['analisada', 'sem cotação', 'excluída'], default=['analisada', 'sem cotação'], key='status')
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
    b = sem_acento(busca.strip())
    if b:
        razao = contem(D.razao_social, b) if 'razao_social' in D else False      # "petróleo" está na razão social da Petrobras, não no nome de pregão
        m &= (razao | contem(D.empresa, b) | contem(D.tickers_fca, b) | contem(D.ticker, b) | contem(D.cnpj, b)
              | D.cnpj.fillna('').astype(str).str.contains(mod_cnpj.busca(b) or '@@', regex=False))
    if setores: m &= D.setor.isin(setores)
    if flags_sel:
        tem = D.lista_flags.map(lambda l: any(f in l for f in flags_sel)).astype(bool); m &= tem if modo_flag == 'contém alguma' else ~tem
    if metodos: m &= D.metodo.isin(metodos)
    if exc_iliq: m &= ~D['ilíquido']
    if so_rj: m &= D.caso_conhecido
    if qtd_y == 'só substituídas': m &= D.qtd_yahoo
    elif qtd_y == 'sem substituição': m &= ~D.qtd_yahoo
    p = D[metrica]; m &= p.isna() | ((p >= pmin) & (p <= pmax))
    return D[m]

F = filtra(R); A = R[R.status == 'analisada']; FA = F[F.status == 'analisada']

def _motivo_filtro(o_que='empresa'):
    f = [f'busca «{busca.strip()}»'] if busca.strip() else []
    f += [f'{n} {", ".join(v)}' for n, v in (('setor', setores), ('flags', flags_sel), ('método', metodos), ('status', status)) if v]
    f += [n for n, v in (('sem ilíquidos', exc_iliq), ('só RJ/reestruturação', so_rj), (f'quantidade: {qtd_y}', qtd_y != 'todas'), ('faixa de PD', pmin > 0 or pmax < 1)) if v]
    return f'Nenhuma {o_que} com os filtros atuais ({"; ".join(f)}). Ajuste os filtros na barra lateral.'
params = carrega_opc('params', data + '.json') or {}
tabs = st.tabs(['Visão geral', 'Tabela', 'Empresa', 'Ranking', 'Consistência', 'Tratamento de preços e exclusões', 'Eventos de crédito', 'Escores e matrizes', 'Curvas de crédito', 'Instrumentos', 'Consistência de preços', 'Provisão (4.966)', 'Sinais de alerta'])

# ---------------------------------------------------------------- 1. visão geral
with tabs[0]:
    _falha = qualidade.le_falha(HIST)  # rodada degradada abortada pelo run_all.py (src/qualidade.py)
    if _falha and _falha[0].date() > datetime.date.fromisoformat(datas[-1]):
        st.caption(f'⚠ Última atualização falhou em {_falha[0]:%d/%m} (rodada degradada, nada foi gravado); dados de {datetime.date.fromisoformat(datas[-1]):%d/%m}.')
    med = FA[metrica].median(); il = FA['ilíquido'].mean() if len(FA) else np.nan
    med_e = FA['EDF'].median()
    with st.expander('Possíveis usos no banco', expanded=True):
        usos = [
            ('1. Provisão (Res. CMN 4.966)', 'PD de mercado como desafiante, sinal de SICR e eventos formais; layout para a carteira do banco.'),
            ('2. Monitoramento e alerta precoce', 'Piora da EDF, eventos IPE/SND e choque sistêmico antes do atraso.'),
            ('3. Concessão, limites e rating', 'Referência externa diária para rating interno e revisão de limites.'),
            ('4. Precificação e RAROC', 'Spread por espécie de garantia e prêmio de liquidez.'),
            ('5. Marcação a mercado', 'Debêntures, CRI e CRA com critérios de precificação, níveis CPC 46, controles e PLA.'),
            ('6. Validação e capital', 'Benchmark de PD interna, backtest com eventos reais, insumo de estresse.'),
        ]
        for linha in (usos[:3], usos[3:]):
            for col, (titulo, texto) in zip(st.columns(3), linha):
                col.markdown(f'**{titulo}**  \n{texto}')
        st.markdown('*Cobertura direta: companhias abertas não financeiras com ações líquidas; demais PJ via PD interna do banco no layout da provisão.*')
    if not vazio(F, _motivo_filtro()):
        cartoes([('Analisadas',f'{len(FA)}', ''), ('Excluídas', f'{int((F.status == "excluída").sum())}', ''), ('EDF congelada', f'{int(F.edf_congelada.sum())}', ''),
                 (f'{metrica} mediana', fmt.pct(med), fmt.exato(med, 'pct')), ('EDF mediana', fmt.pct(med_e), fmt.exato(med_e, 'pct')), ('% ilíquidos', fmt.pct(il), fmt.exato(il, 'pct')),
                 ('CDI a.a.', fmt.pct(params['cdi_pct'] / 100) if params else '–', fmt.exato(params['cdi_pct'] / 100, 'pct') if params else ''),
                 ('r contínuo', fmt.pct(params.get('r_continuo')), fmt.exato(params.get('r_continuo'), 'pct')),
                 ('Prêmio CAPM', fmt.pct(params.get('premio')), fmt.exato(params.get('premio'), 'pct'))])
    if 'tickers_falha_download' in params:      # fonte de preços da rodada; o Yahoo só aparece como contingência se entrou no lugar do COTAHIST
        fp = _fontes[_fontes.fonte.astype(str).str.startswith('precos_')] if _fontes is not None else []
        fonte_px, status_px = (fp.fonte.iloc[0][len('precos_'):], fp.status.iloc[0]) if len(fp) else ('yahoo', 'ok')      # sem registro: rodada anterior ao COTAHIST
        n_sem, n_rec = params['tickers_falha_download'], params.get('tickers_recuperados_historico', 0)
        rec = (f"; **{n_rec}** recuperados pelo histórico (flag «preço do histórico (falha no download)»)"
               + (f": {', '.join(params['lista_recuperados_historico'])}" if params.get('lista_recuperados_historico') else '')) if n_rec else ''
        if fonte_px == 'cotahist' and status_px == 'contingência':
            st.caption(f'Download do Yahoo, contingência do COTAHIST nesta rodada: **{n_sem}** tickers sem preço após as tentativas{rec}.')
        else:
            nome_px = 'COTAHIST (B3)' if fonte_px == 'cotahist' else 'Yahoo (fonte principal nessa data)'
            st.caption(f'Fonte de preços da rodada: {nome_px}: **{n_sem}** tickers sem preço nela{rec}.')
    if F.empty: pass      # motivo já mostrado acima
    elif not vazio(FA, _motivo_filtro('empresa analisada')):
        g1, g2 = st.columns(2)
        with g1: graf(px.histogram(FA, x=DDc, nbins=40, color_discrete_sequence=[C_AZ], title=f'Distribuição de {DDc}', labels={DDc: DDc, 'count': 'Empresas'})
                       .update_layout(bargap=0.05, yaxis_title='Empresas').update_xaxes(tickformat='.2f', hoverformat='.2f'))
        ordem = FA.groupby('setor')[metrica].median().sort_values().index.tolist()
        with g2: graf(px.box(FA, x='setor', y=metrica, category_orders={'setor': ordem}, color_discrete_sequence=[C_ESC], title=f'{metrica} por setor (ordenado pela mediana)')
                       .update_xaxes(tickangle=45).update_yaxes(title=f'{metrica} (%)', **PCT2))
        fig = px.scatter(FA, x='alavancagem_DP_V', y='sigma_V', color=metrica, color_continuous_scale='RdBu_r', range_color=(0, 1), hover_name='rotulo',
                         hover_data={'metodo': True, 'DD': ':.2f', 'PD_RN': ':.2%', 'PD_RW': ':.2%', 'alavancagem_DP_V': ':.2f', 'sigma_V': ':.2%'}, title='DP/V × σ_V')
        graf(fig.update_layout(xaxis_title='DP/V', yaxis_title='σ_V (%)', coloraxis_colorbar=dict(title=f'{metrica} (%)', tickformat='.0%')).update_yaxes(**PCT2).update_xaxes(tickformat='.2f', hoverformat='.2f'))
        st.warning('Atenção: os métodos (iterativo, 2 eq., ingênua) dão σ_V diferentes para a mesma empresa; compare σ_V e PD dentro do mesmo método com cautela.')

# ---------------------------------------------------------------- 2. tabela
with tabs[1]:
    T = F.copy()
    if RC is not None:
        T['PD_comparação'] = num(T.cnpj.map(RC.set_index('cnpj')[metrica])); T[f'Δ{metrica}'] = num(T[metrica]) - T['PD_comparação']
    if not vazio(T, _motivo_filtro()):
        cols = ['empresa', 'ticker', 'E', 'DP', 'V', 'sigma_E', 'sigma_V', 'alavancagem_DP_V', 'beta_V', 'DD', 'PD_RN', 'DD_RW', 'PD_RW', 'EDF', 'setor', 'status', 'preco_defasado', 'edf_congelada', 'data_ultimo_negocio', 'edf_ultima', 'data_edf_ultima', 'metodo', 'qtd_yahoo', 'fator_qtd_yahoo'] + (['PD_comparação', f'Δ{metrica}'] if RC is not None else []) + ['flags']
        T = T[[c for c in cols if c in T]].sort_values(metrica, ascending=False)
        mostra(T, height=520)
        st.caption('Valores monetários na tela em R&#36; mi/bi conforme a escala; no CSV/XLSX, E, DP e V vão em R&#36; e as probabilidades como fração (0–1), sem arredondar.')
        d1, d2 = st.columns(2)
        d1.download_button('Baixar CSV', T.to_csv(index=False).encode('utf-8'), f'kmv_{data}.csv', 'text/csv', key='dl_csv')
        bio = io.BytesIO()
        with pd.ExcelWriter(bio, engine='openpyxl') as xw:
            T.to_excel(xw, index=False, sheet_name='Recorte'); ws = xw.sheets['Recorte']
            for j, c in enumerate(T.columns, 1):  # valores crus; só o number_format faz a planilha abrir formatada
                t = fmt.tipo_coluna(c); nf = '0.00%' if t == 'pct' else '#,##0.00' if (t or T[c].dtype.kind == 'f') else None
                if nf:
                    for cel in ws.iter_cols(min_col=j, max_col=j, min_row=2):
                        for x in cel: x.number_format = nf
                ws.column_dimensions[ws.cell(1, j).column_letter].width = max(12, min(45, len(str(c)) + 4))
            ws.freeze_panes = 'A2'
        d2.download_button('Baixar XLSX', bio.getvalue(), f'kmv_{data}.xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', key='dl_xlsx')

# ---------------------------------------------------------------- 3. empresa
with tabs[2]:
    AC = R[(R.status == 'analisada') | R.edf_congelada]; row = None
    if AC.empty: st.info('Sem empresas cobertas nesta rodada.')
    else:
        opts = AC.sort_values('empresa').rotulo.tolist()
        sel = st.selectbox('Empresa', opts, index=0, key='empresa_sel')
        row = AC[AC.rotulo == sel].iloc[0]
        dia = lambda d: datetime.date.fromisoformat(d).strftime('%d/%m/%Y') if d else 'sem registro'
        if row.edf_congelada:
            st.warning(f'**edf_congelada**: sem cotação para o cálculo desta rodada. Último negócio em {dia(row.data_ultimo_negocio)}; a EDF abaixo é a da rodada de {dia(row.data_edf_ultima)}.')
            cartoes([('EDF congelada', fmt.pct(row.edf_ultima), fmt.exato(row.edf_ultima, 'pct')), ('Data da EDF', dia(row.data_edf_ultima), ''), ('Último negócio', dia(row.data_ultimo_negocio), '')])
            st.caption('Flags: ' + (row['flags'] if row['flags'] else '—'))
            row = None
        elif row.preco_defasado: st.warning(f'**preco_defasado**: último negócio em {dia(row.data_ultimo_negocio)}.')
    if row is not None:
        ex = lambda v, t: fmt.exato(v, t)
        cartoes([('E', fmt.brl(row.E), ex(row.E, 'brl')), ('DP', fmt.brl(row.DP), ex(row.DP, 'brl')), ('V', fmt.brl(row.V), ex(row.V, 'brl')), ('DD', fmt.num(row.DD), ex(row.DD, 'num')),
                 ('σ_E', fmt.pct(row.sigma_E), ex(row.sigma_E, 'pct')), ('σ_V', fmt.pct(row.sigma_V), ex(row.sigma_V, 'pct')), ('β_V', fmt.num(row.beta_V), ex(row.beta_V, 'num')),
                 ('PD_RN', fmt.pct(row.PD_RN), ex(row.PD_RN, 'pct')), ('PD_RW', fmt.pct(row.PD_RW), ex(row.PD_RW, 'pct')), ('EDF', fmt.pct(row.EDF), ex(row.EDF, 'pct')),
                 ('Data do balanço', str(row.data_balanco), ''),
                 ('Fonte', str(row.fonte_balanco), ''), ('Método', str(row.metodo), '')])
        _cj = os.path.join(HIST, 'edf_calibragem.json'); _mb = json.load(open(_cj, encoding='utf-8'))['modelos']['B'] if os.path.exists(_cj) else None
        if pd.notna(row.EDF_DD_Z) and _mb: st.caption(f'Informação secundária: EDF com Z″-EM (modelo B) = {fmt.pct(row.EDF_DD_Z)}. Na calibragem o Z″-EM não acrescenta ao DD (coeficiente {fmt.num(_mb["coef"][2], 3)}, erro-padrão {fmt.num(_mb["erro_padrao"][2], 3)}), por isso a EDF de referência é a do modelo A.')
        if row.edf_dd_baixo: st.caption(f'⚠ {row.edf_dd_baixo}: a EDF é um piso para a taxa esperada nessa região (DD < 1).')
        if row.edf_flag: st.caption(f'⚠ EDF: {row.edf_flag} (o DD está fora da faixa observada no painel de calibragem; a EDF é uma extrapolação).')
        _sub = row.get('fund_subsetor')
        st.caption(f"Setor (CVM): {row.setor if pd.notna(row.setor) else '—'} · Subsetor (Fundamentus): {_sub if isinstance(_sub, str) and _sub else '—'}")
        st.caption('Flags: ' + (row['flags'] if row['flags'] else '—'))
        if row.qtd_yahoo:
            st.warning(f"Quantidade de ações substituída pela do Yahoo (grupamento/escala pós-ITR): fator {fmt.num(row.fator_qtd_yahoo)}; E antes da correção ≈ {fmt.brl(row.E / row.fator_qtd_yahoo)}, depois {fmt.brl(row.E)}. Ler com cautela.".replace('$', '&#36;'))
        if row.get('versao_edf') == 'v2b':
            sinal = row.get('sinal_estresse'); sinal = sinal if isinstance(sinal, str) and sinal else ''
            st.table(pd.DataFrame({'Item': ['PC', 'PNC', 'Fornecedores e adiantamentos no PC', 'Fornecedores e adiantamentos no PNC', 'Sinal de estresse',
                                            'DP = PC + 0,5·PNC' + ('' if sinal else ', sem fornecedores e adiantamentos')],
                                   'Valor': [fmt.brl(row.PC), fmt.brl(row.PNC), fmt.brl(row.COM_PC), fmt.brl(row.COM_PNC), sinal or 'nenhum', fmt.brl(row.DP)]}))
        elif row.get('versao_edf') == 'v2': st.table(pd.DataFrame({'Item': ['PC', 'PNC', 'Passivo operacional no PC', 'Passivo operacional no PNC', 'DP = PC + 0,5·PNC, sem os operacionais'],
                                                               'Valor': [fmt.brl(row.PC), fmt.brl(row.PNC), fmt.brl(row.OP_PC), fmt.brl(row.OP_PNC), fmt.brl(row.DP)]}))
        else: st.table(pd.DataFrame({'Item': ['PC', 'PNC', 'DP = PC + 0,5·PNC'], 'Valor': [fmt.brl(row.PC), fmt.brl(row.PNC), fmt.brl(row.DP)]}))
        # escores contábeis da companhia ao lado de DD e PDs (src/escores.py)
        EQ, dq = carrega_arquivo('escores', data); eq = EQ[EQ.cnpj == row.cnpj] if EQ is not None else None
        if eq is not None and len(eq):
            e0 = eq.iloc[0]; st.subheader('Escores contábeis')
            cartoes([('DD', fmt.num(row.DD), ex(row.DD, 'num')), ('PD_RN', fmt.pct(row.PD_RN), ex(row.PD_RN, 'pct')), ('PD_RW', fmt.pct(row.PD_RW), ex(row.PD_RW, 'pct')),
                     ('Balanço do escore', str(e0.data_balanco), '')])
            lin = []
            for k, nome in NOMES_ESCORES.items():
                v = e0[k]; lin.append({'Escore': nome, 'Valor': fmt.esc3(v), 'Zona': e0[f'zona_{k}'] if pd.notna(e0[f'zona_{k}']) else '–',
                                       'Motivo (quando vazio)': '' if pd.notna(v) else str(e0[f'motivo_{k}'] if pd.notna(e0[f'motivo_{k}']) else '')})
            st.table(pd.DataFrame(lin))
            st.caption(f"Balanço de {e0.data_balanco} (recebido em {e0.dt_receb}). Escores de {dq}; zonas e fórmulas no relatório e no README.")
        # preço do ticker de σ_E com pregões descartados
        pr = carrega_opc('precos', data + '.parquet')
        if pr is not None: pr = pr.assign(date=pd.to_datetime(pr.date))
        if pr is not None:
            p = pr[pr.ticker == row.ticker].sort_values('date'); p['date'] = pd.to_datetime(p.date)
            rem = {pd.Timestamp(x.split(':')[1]) for x in str(row.get('datas_removidas', '')).split('; ') if x.startswith(f'{row.ticker}:')} if isinstance(row.get('datas_removidas'), str) else set()
            if not vazio(p, f'Sem preços de {row.ticker} nesta rodada.'):
                ok = p[(p.volume > 0) & ~p.date.isin(rem)]; bad = p[p.date.isin(rem)]
                fp = go.Figure(); fp.add_scatter(x=ok.date, y=ok.close, name='close (pregões válidos)', line=dict(color=C_ESC))
                if len(bad): fp.add_scatter(x=bad.date, y=bad.close, mode='markers', name='descartados', marker=dict(color=C_VM, size=9, symbol='x'))
                tv = [float(f'{v:.2g}') for v in np.geomspace(max(p.close.min(), 0.01), max(p.close.max(), 0.02), 6)]  # poucos rótulos nítidos no eixo log
                fp.update_traces(hovertemplate='%{x|%d/%m/%Y}<br>R$ %{y:,.2f}<extra>%{fullData.name}</extra>')
                graf(fp.update_layout(title=f'Preço de {row.ticker} (σ_E) — escala log', yaxis=dict(type='log', tickvals=tv, ticktext=['R$ ' + fmt.num(v) for v in tv], title='Preço (R$)'), legend=dict(orientation='h', y=-0.25)))
        # evolução entre as rodadas
        H = carrega_todas(); H = H[(H.cnpj == row.cnpj) & (H.status == 'analisada')]
        fe = go.Figure(); fe.add_scatter(x=H.rodada, y=H.DD, mode='lines+markers', name='DD', line=dict(color=C_AZ))
        fe.add_scatter(x=H.rodada, y=H.PD_RN, mode='lines+markers', name='PD_RN', yaxis='y2', line=dict(color=C_VM))
        fe.update_traces(selector=dict(name='DD'), hovertemplate='%{x}<br>DD = %{y:.2f}<extra></extra>')
        fe.update_traces(selector=dict(name='PD_RN'), hovertemplate='%{x}<br>PD_RN = %{y:.2%}<extra></extra>')
        graf(fe.update_layout(title='Evolução entre as rodadas', yaxis2=dict(overlaying='y', side='right', range=[0, 1], title='PD_RN (%)', tickformat='.0%'), yaxis=dict(title='DD', tickformat='.2f'),
                              xaxis=dict(type='category'), legend=dict(orientation='h', y=-0.25)))
        modo = st.radio('Drift da projeção', ['μ = r (risco-neutro)', 'μ = m_CAPM (real-world)'], index=1, key='drift', horizontal=True)
        S = carrega_opc('series', data + '.parquet')
        if S is not None and pr is not None:
            fig, rec = figs.ficha_fig(types.SimpleNamespace(**row.to_dict()), S, pr, data, params.get('r_continuo', np.log(1.1365)), 'RW' if modo.startswith('μ = m') else 'RN', estilo='app')
            st.pyplot(fig); plt.close(fig)
            st.caption('Ficha no padrão do relatório (cinza): trajetória de V_t, difusão ±1/±2σ, densidade de V_T deitada no horizonte, área abaixo do DP (PD), seta do DD e payoff com a mesma densidade.'
                       + (' Trajetória de V_t reconstruída a partir do preço (sem série completa do método iterativo).' if rec else ''))
        else: st.info('Sem séries/preços nesta rodada para desenhar a ficha.')

# ---------------------------------------------------------------- 4. ranking
with tabs[3]:
    n = st.slider('Top N', 5, 100, 20, key='topn')
    st.subheader(f'Maiores {metrica}')
    if not vazio(FA, _motivo_filtro('empresa analisada')):
        mostra(FA.sort_values(metrica, ascending=False).head(n)[['empresa', 'ticker', 'setor', 'sigma_V', 'alavancagem_DP_V', DDc, 'PD_RN', 'PD_RW', 'EDF', 'metodo']])
        if RC is None: st.info('Escolha uma data de comparação na barra lateral para ver as maiores pioras e melhoras.')
        else:
            V2 = FA.assign(antes=num(FA.cnpj.map(RC.set_index('cnpj')[metrica]))); V2['variação'] = num(V2[metrica]) - V2.antes; V2 = V2.dropna(subset=['variação'])
            if not vazio(V2, 'Nenhuma das empresas filtradas tem valor na data de comparação.'):
                a, b = st.columns(2)
                a.subheader('Maiores pioras')
                with a: mostra(V2.sort_values('variação', ascending=False).head(n)[['empresa', 'ticker', 'antes', metrica, 'variação']])
                b.subheader('Maiores melhoras')
                with b: mostra(V2.sort_values('variação').head(n)[['empresa', 'ticker', 'antes', metrica, 'variação']])

# ---------------------------------------------------------------- 5. consistência
with tabs[4]:
    y = A.caso_conhecido.astype(int).values
    g = A.assign(grupo=np.where(A.caso_conhecido, 'RJ/estresse conhecido', 'demais'))
    resumo = g.groupby('grupo').agg(Empresas=('cnpj', 'size'), PD_RN_mediana=('PD_RN', 'median'), PD_RW_mediana=('PD_RW', 'median'), DD_mediana=('DD', 'median'), DD_RW_mediana=('DD_RW', 'median')).reset_index()
    mostra(resumo, rotulos={'grupo': 'Grupo'})
    a1, a2 = auc(A.PD_RN.values, y), auc(A.PD_RW.values, y)
    cartoes([('AUC PD_RN', fmt.num(a1), fmt.exato(a1, 'num')), ('AUC PD_RW', fmt.num(a2), fmt.exato(a2, 'num'))])
    fh = px.histogram(g, x=metrica, color='grupo', barmode='overlay', opacity=0.6, nbins=40, color_discrete_map={'RJ/estresse conhecido': C_VM, 'demais': C_AZ}, title=f'{metrica}: conhecidos × demais')
    graf(fh.update_xaxes(title=f'{metrica} (%)', **PCT2).update_yaxes(title='Empresas'))
    K = R[R.caso_conhecido].copy(); K['percentil'] = num(K[metrica].map(lambda p: (A[metrica] <= p).mean() if pd.notna(p) else np.nan))
    st.subheader('Casos conhecidos')
    if not vazio(K, 'Nenhum caso conhecido nesta rodada.'):
        mostra(K.sort_values(metrica, ascending=False)[['empresa', 'ticker', 'status', 'motivo_exclusao', 'DD', 'PD_RN', 'PD_RW', 'percentil', 'flags']])

    # ------------------------------------------------------------ calibragem DD→EDF (src/edf.py; painel trimestral em saida/historico/kmv_painel.parquet)
    st.subheader('Calibragem DD→EDF')
    CJ = os.path.join(HIST, 'edf_calibragem.json')
    if not os.path.exists(CJ): st.info('Ainda não há calibragem DD→EDF. Rode `python run_painel.py` (ou `python src/edf.py`).')
    else:
        cal = json.load(open(CJ, encoding='utf-8')); mA, mB, oot = cal['modelos']['A'], cal['modelos']['B'], cal['fora_do_tempo']
        st.caption('A PD_RN = N(−DD) supõe retornos gaussianos e subestima a cauda; a EDF mapeia o DD para a frequência de default observada em 12 meses no painel trimestral de companhias listadas '
                   f"({cal['periodo'][0]} a {cal['periodo'][1]}). Modelo A: logit(EDF) = a + b·DD; modelo B soma o Z″-EM. Erro-padrão agrupado por companhia; EDF mínima de {fmt.pct(cal['edf_piso'])}.")
        cartoes([('Observações', f"{cal['n']}", ''), ('Defaults em 12 meses', f"{cal['defaults']}", ''), ('Companhias com default', f"{cal['companhias_default']}", ''),
                 ('AUC modelo A', fmt.num(mA['auc'], 3), fmt.exato(mA['auc'], 'num')), ('Estimada em', cal['data_estimacao'], '')])
        FCV = pd.read_csv(os.path.join(HIST, 'edf_calibragem_curva.csv')); ISO = pd.read_csv(os.path.join(HIST, 'edf_calibragem_isotonica.csv'))
        grade = np.linspace(edf_mod.DD_MIN, edf_mod.DD_MAX, 241)
        pa = edf_mod.prob(mA, pd.DataFrame(dict(DD=grade, zem=np.nan)))
        fc = go.Figure()
        fc.add_scatter(x=FCV.DD_medio, y=FCV.taxa_observada, mode='markers', name='taxa observada (Wilson 95%)', marker=dict(color=C_ESC, size=9),
                       error_y=dict(type='data', symmetric=False, array=(FCV.wilson_sup - FCV.taxa_observada), arrayminus=(FCV.taxa_observada - FCV.wilson_inf), color=C_CZ),
                       customdata=np.column_stack([FCV.faixa_DD, FCV.n, FCV.defaults]), hovertemplate='%{customdata[0]}<br>n = %{customdata[1]}, defaults = %{customdata[2]}<br>DD médio %{x:.2f}<br>taxa %{y:.2%}<extra></extra>')
        fc.add_scatter(x=grade, y=pa, mode='lines', name='EDF (modelo A)', line=dict(color=C_AZ, width=3), hovertemplate='DD %{x:.2f}<br>EDF %{y:.2%}<extra></extra>')
        fc.add_scatter(x=ISO.DD, y=np.maximum(ISO.taxa_isotonica, edf_mod.EDF_PISO), mode='lines', name='isotônica (conferência)', line=dict(color=C_RD, width=2, shape='hv'), hovertemplate='DD %{x:.2f}<br>%{y:.2%}<extra></extra>')
        fc.add_scatter(x=grade, y=norm.cdf(-grade), mode='lines', name='PD_RN = N(−DD)', line=dict(color=C_VM, width=2, dash='dash'), hovertemplate='DD %{x:.2f}<br>%{y:.2%}<extra></extra>')
        graf(fc.update_layout(title='Calibragem: DD × taxa de default em 12 meses (escala log)', xaxis_title='DD', yaxis=dict(type='log', title='Probabilidade (%)', tickformat='.2%', range=[np.log10(edf_mod.EDF_PISO / 2), 0]),
                              legend=dict(orientation='h', y=-0.25)))
        co = pd.DataFrame([dict(Modelo=k, Termo=t, Coeficiente=c, **{'Erro-padrão (agrupado)': e, 'z': z_, 'p-valor': pv}) for k, m in (('A', mA), ('B', mB)) for t, c, e, z_, pv in zip(m['termos'], m['coef'], m['erro_padrao'], m['z'], m['p_valor'])])
        st.markdown('**Coeficientes** (n do modelo A = %d; do B = %d, só com Z″-EM)' % (mA['n'], mB['n']))
        st.dataframe(co.style.format({'Coeficiente': '{:.4f}', 'Erro-padrão (agrupado)': '{:.4f}', 'z': '{:.2f}', 'p-valor': '{:.4f}'}, decimal=',', na_rep='–'), hide_index=True, width='stretch')
        FQ = pd.read_csv(os.path.join(HIST, 'kmv_painel_faixas.csv'))
        st.markdown('**Q/P por faixa de PD_RN** (P = taxa observada; Q = PD_RN média da faixa; Q/P > 1 = a PD_RN superestima)')
        st.dataframe(pd.DataFrame({'Faixa de PD_RN': FQ.faixa, 'n': FQ.n, 'Defaults': FQ.defaults, 'P (taxa observada)': FQ.taxa_P.map(fmt.pct), 'Wilson 95%': [f'{fmt.pct(a)} a {fmt.pct(b)}' for a, b in zip(FQ.wilson_inf, FQ.wilson_sup)],
                                   'Q (PD_RN média)': FQ.PD_RN_media_Q.map(fmt.pct), 'Q/P': FQ.razao_Q_sobre_P.map(fmt.num)}), hide_index=True, width='stretch')
        st.markdown(f"**Validação fora do tempo**: estima com o rótulo fechado até {oot['corte']} ({oot['n_treino']} observações, {oot['defaults_treino']} defaults) e testa depois ({oot['n_teste']} observações, {oot['defaults_teste']} defaults).")
        st.caption(f"Brier skill score do modelo A contra a taxa do treino: {fmt.num(oot['A']['bss'], 4)} (o Brier puro quase não se afasta da referência com eventos raros). Calibragem na média (EDF média / taxa média): {fmt.num(oot['A']['calibragem_na_media'], 2)}. "
                   f"Alternativa não aplicada (TTC): deslocar o intercepto em {fmt.num(oot['ttc']['delta_intercepto'], 3)} levaria a EDF média do teste de {fmt.pct(oot['A']['edf_media'])} a {fmt.pct(oot['ttc']['edf_media_teste'])}.")
        st.caption('Região de DD < 1: o modelo A subestima a taxa observada (a EDF recebe a marca edf_dd_baixo).')
        ot = pd.DataFrame([dict(Modelo='A (amostra do teste)', n=oot['n_teste'], Defaults=oot['defaults_teste'], **{k: oot['A'][k] for k in ('auc', 'brier', 'edf_media', 'taxa_media')}),
                           dict(Modelo='A (amostra do B)', n=oot['B_amostra']['n'], Defaults=oot['B_amostra']['defaults'], **{k: oot['A_na_amostra_B'][k] for k in ('auc', 'brier', 'edf_media', 'taxa_media')}),
                           dict(Modelo='B (DD e Z″-EM)', n=oot['B_amostra']['n'], Defaults=oot['B_amostra']['defaults'], **{k: oot['B'][k] for k in ('auc', 'brier', 'edf_media', 'taxa_media')})])
        ot = ot.rename(columns={'auc': 'AUC', 'brier': 'Brier', 'edf_media': 'EDF média', 'taxa_media': 'Taxa média observada'})
        st.dataframe(ot.style.format({'AUC': '{:.3f}', 'Brier': '{:.4f}', 'EDF média': lambda v: fmt.pct(v), 'Taxa média observada': lambda v: fmt.pct(v)}, decimal=','), hide_index=True, width='stretch')
        dec = pd.read_csv(os.path.join(HIST, 'edf_calibragem_decis_A.csv'))
        st.markdown('**Decis da EDF (modelo A) no teste**')
        st.dataframe(pd.DataFrame({'Decil': dec.decil, 'n': dec.n, 'Defaults': dec.defaults, 'EDF média': dec.EDF_media.map(fmt.pct), 'Taxa observada': dec.taxa_observada.map(fmt.pct),
                                   'Wilson 95%': [f'{fmt.pct(a)} a {fmt.pct(b)}' for a, b in zip(dec.wilson_inf, dec.wilson_sup)]}), hide_index=True, width='stretch')

    # ------------------------------------------------------------ migração por escala mestra (src/migracao.py; cap. 3 de Löffler & Posch)
    st.subheader('Migração por escala de rating')
    MC, MH, MP, MK = (os.path.join(HIST, f) for f in ('migracao_edf_cohort.csv', 'migracao_edf_hazard.csv', 'pd_acumulada_migracao.csv', 'migracao_edf_comparacao.csv'))
    if not all(os.path.exists(f) for f in (MC, MH, MP, MK)): st.info('Ainda não há matrizes de migração. Rode `python src/migracao.py`.')
    else:
        esc_ = pd.read_csv(os.path.join(BASE, 'src', 'escala_mestra.csv'))
        st.caption(f'Escala de {len(esc_)} ratings por EDF (cortes em src/escala_mestra.csv; {esc_.grau.iloc[0]} = menor risco), default absorvente. '
                   'As matrizes e curvas usam a escala atual; os resultados gravados de datas anteriores à mudança de escala mantêm os rótulos antigos (G1 a G9). A EDF só atribui o rating: pontual (do trimestre) ou suavizada (média de 4 trimestres). '
                   'Cohort: contagem anual de origem e destino; hazard: gerador de tempo contínuo e P(1) = exp(Q). Censura à direita: depois do último trimestre listado a companhia sai do cálculo.')
        ver = st.radio('EDF que atribui o rating', ['pontual', 'suavizada'], horizontal=True)
        if ver == 'suavizada': MC, MH = (os.path.join(HIST, f) for f in ('migracao_edf_suav_cohort.csv', 'migracao_edf_suav_hazard.csv'))
        mc, mh = pd.read_csv(MC).set_index('grau'), pd.read_csv(MH).set_index('grau')
        h1, h2 = st.columns(2)
        for col, M, nome in ((h1, mc, 'Cohort'), (h2, mh, 'Hazard (exp. do gerador)')):
            with col:
                fm = px.imshow(M.values, x=list(M.columns), y=list(M.index), color_continuous_scale='Blues', zmin=0, zmax=1, aspect='auto', title=f'Migração anual: {nome}', text_auto='.0%')
                graf(fm.update_xaxes(title='Destino', side='bottom').update_yaxes(title='Origem', autorange='reversed').update_layout(coloraxis_showscale=False))
        mk = pd.read_csv(MK); mk = mk[mk.versao == ver]
        st.markdown('**PD do rating × taxa observada × EDF média**')
        st.caption('PD do rating: taxa observada em 12 meses tornada monotônica (pool de ratings adjacentes), com intervalo de Wilson do grupo; rating sem default recebe máx(Pluto-Tasche a 50%, 0,05%). As colunas 1a são as das matrizes, antes de usar a PD do rating.')
        st.dataframe(pd.DataFrame({'Rating': mk.grau, 'n': mk.n_obs.astype(int), 'Defaults 12m': mk.defaults_12m.astype(int), 'EDF média': mk.edf_media.map(fmt.pct), 'Taxa observada': mk.taxa_observada.map(fmt.pct),
                                   'PD do rating': mk.pd_grau.map(fmt.pct), 'Wilson 95%': [f'{fmt.pct(a)} a {fmt.pct(b)}' for a, b in zip(mk.pd_grau_inf, mk.pd_grau_sup)],
                                   'PD cohort 1a': mk.pd_cohort_1a.map(fmt.pct), 'PD hazard 1a': mk.pd_hazard_1a.map(fmt.pct),
                                   'Diagonal cohort': mk.diag_cohort.map(fmt.pct), 'Diagonal hazard': mk.diag_hazard.map(fmt.pct)}), hide_index=True, width='stretch')
        mat = st.radio('Matriz da curva', ['cohort', 'hazard'], horizontal=True, key='mig_matriz')
        pa_ = pd.read_csv(MP); pa_ = pa_[pa_.versao == ver]; fp = go.Figure()
        for gr in pa_.grau.unique():
            d_ = pa_[pa_.grau == gr]
            fp.add_scatter(x=d_.horizonte, y=d_['pd_' + mat], mode='lines', name=gr, hovertemplate=f'{gr} ({mat})<br>%{{x}} anos: %{{y:.2%}}<extra></extra>')
        graf(fp.update_layout(title=f'PD acumulada por rating ({mat}), com PD de 1 ano = PD do rating', xaxis_title='Horizonte (anos)', yaxis=dict(title='PD acumulada', tickformat='.0%'), legend=dict(orientation='v', x=1.02, y=1, title='Rating')))

    # ------------------------------------------------------------ recalibragem periódica (src/recalibragem.py)
    recalibragem_app.secao(recalibragem.Ambiente(BASE))

# ---------------------------------------------------------------- 6. tratamento e exclusões
with tabs[5]:
    TR = carrega_opc('tratamento', data + '.csv')
    st.subheader('Quantidade de ações: divergências sem resolução')
    SR = R[(R.status == 'analisada') & R['flags'].fillna('').str.contains('qtd divergente sem resolução')].copy()
    for c_ in ('razao_yahoo_cvm', 'pvpa_cvm', 'pvpa_yahoo'):
        if c_ not in SR: SR[c_] = np.nan
    if SR.empty: st.info('Nenhuma divergência de quantidade sem resolução nesta rodada.')
    else:
        mostra(SR[['empresa', 'ticker', 'razao_yahoo_cvm', 'pvpa_cvm', 'pvpa_yahoo', 'PD_RN']])
        st.caption('Conferir no RI da companhia e preencher `src/qtd_manual.csv` (ticker, qtd_on, qtd_pn, data_ref, fonte, observacao). A linha tem prioridade sobre qualquer decisão e a quantidade vale para a janela inteira (já após todos os splits).')
    st.subheader('Tratamento de preços')
    if TR is None or TR.empty: st.info('Sem tratamentos nesta rodada.')
    else:
        TR = TR.copy(); TR['PD_RN antes (ref)'] = num(TR.cnpj.map(ref_pd())); TR['PD_RN depois'] = num(TR.cnpj.map(R.set_index('cnpj').PD_RN))
        mostra(TR.drop(columns=[c for c in ('cnpj', 'datas_pass1', 'datas_pass2', 'datas_close_baixo') if c in TR]), rotulos={'PD_RN antes (ref)': 'PD_RN antes (%)', 'PD_RN depois': 'PD_RN depois (%)'})
    st.subheader('Exclusões')
    X = R[R.status != 'analisada']
    if not vazio(X, 'Nenhuma empresa excluída nesta rodada.'):
        st.dataframe(X.motivo_exclusao.value_counts().rename_axis('Motivo').reset_index(name='Empresas'), hide_index=True)
        st.dataframe(X[['empresa', 'cnpj', 'setor', 'tickers_fca', 'motivo_exclusao', 'edf_congelada', 'flags', 'situacao_cvm', 'situacao_emissor']], hide_index=True, width='stretch')

# ---------------------------------------------------------------- 7. eventos de crédito
@st.cache_data
def carrega_eventos():
    """Documentos classificados (saida/historico/eventos_credito.csv); sem ele, só os defaults de defaults.csv."""
    f = os.path.join(HIST, 'eventos_credito.csv')
    if not os.path.exists(f):
        return conhecidos.defaults().rename(columns={'data_evento': 'data', 'tipo': 'tipos'}).assign(nome='', assunto='', situacao='default')
    E = pd.read_csv(f, dtype=str).rename(columns={'data_entrega': 'data', 'categorias': 'tipos'}); E['data'] = pd.to_datetime(E.data)
    E['situacao'] = E.situacao.fillna('').replace({'continuacao': 'continuação'}); E.loc[E.terceiro == 'True', 'situacao'] = 'terceiro'
    return E

with tabs[6]:
    EV = carrega_eventos()
    if EV.empty: st.info('Sem base de eventos de crédito. Rode `python src/eventos_credito.py` (ou o pipeline).')
    else:
        if not os.path.exists(os.path.join(HIST, 'eventos_credito.csv')):
            st.caption('Base completa de documentos indisponível (saida/historico/eventos_credito.csv); mostrando só os eventos de default.')
        nomes = R.drop_duplicates('cnpj').set_index('cnpj').empresa
        EV = EV.assign(empresa=EV.cnpj.map(nomes).fillna(EV.nome))
        tipos_all = sorted({t for x in EV.tipos for t in x.split('|')})
        c1, c2, c3 = st.columns([2, 2, 2])
        tp = c1.multiselect('Tipo', tipos_all, key='ev_tipo')
        emp = c2.text_input('Empresa (nome ou CNPJ)', key='ev_emp')
        dmin, dmax = EV.data.min().date(), EV.data.max().date()
        per = c3.date_input('Período', (dmin, dmax), min_value=dmin, max_value=dmax, key='ev_per')
        so_def = st.checkbox('Só eventos de default (abertura do episódio; sem continuações nem terceiros)', key='ev_def')
        m = pd.Series(True, index=EV.index)
        if tp: m &= EV.tipos.map(lambda x: any(t in tp for t in x.split('|'))).astype(bool)
        if emp:
            b = sem_acento(emp.strip()); m &= contem(EV.empresa, b) | EV.cnpj.fillna('').astype(str).str.contains(mod_cnpj.busca(emp) or '@@', regex=False)
        if isinstance(per, tuple) and len(per) == 2: m &= (EV.data >= pd.Timestamp(per[0])) & (EV.data <= pd.Timestamp(per[1]))
        if so_def: m &= EV.situacao == 'default'
        V = EV[m].copy()
        cartoes([('Documentos', f'{len(V)}', ''), ('Empresas', f'{V.cnpj.nunique()}', ''), ('Defaults', f'{int((V.situacao == "default").sum())}', '')])
        if not vazio(V, 'Nenhum evento com os filtros atuais (tipo, empresa, período ou «só defaults»).'):
            V1 = V.assign(tipo=V.tipos.str.split('|')).explode('tipo')
            ft = px.scatter(V1, x='data', y='empresa', color='tipo', hover_data={'assunto': True, 'data': '|%d/%m/%Y'}, title='Linha do tempo dos eventos')
            graf(ft.update_traces(marker=dict(size=8)).update_layout(height=max(350, 18 * V1.empresa.nunique() + 150), yaxis_title='', xaxis_title='Data de entrega', legend=dict(orientation='h', y=-0.15)))
            V2 = V1.assign(ano=V1.data.dt.year).groupby(['ano', 'tipo']).size().reset_index(name='documentos')
            graf(px.bar(V2, x='ano', y='documentos', color='tipo', title='Documentos por tipo e ano').update_layout(xaxis=dict(dtick=1), yaxis_title='Documentos'))
            st.subheader('DD e PD atuais das empresas com evento')
            U = V.sort_values('data').groupby('cnpj').agg(empresa=('empresa', 'last'), eventos=('data', 'size'), ultimo_evento=('data', 'max'), tipos=('tipos', lambda x: ', '.join(sorted({t for y in x for t in y.split('|')})))).reset_index()
            for c_ in ('DD', 'PD_RN', 'PD_RW', 'ticker', 'status'): U[c_] = U.cnpj.map(R.drop_duplicates('cnpj').set_index('cnpj')[c_])
            for c_ in ('DD', 'PD_RN', 'PD_RW'): U[c_] = num(U[c_])
            U['ultimo_evento'] = U.ultimo_evento.dt.strftime('%d/%m/%Y')
            mostra(U.sort_values('PD_RN', ascending=False, na_position='last')[['empresa', 'ticker', 'status', 'eventos', 'ultimo_evento', 'tipos', 'DD', 'PD_RN', 'PD_RW']],
                   rotulos={'eventos': 'Documentos', 'ultimo_evento': 'Último evento', 'tipos': 'Tipos'})
            st.subheader('Documentos')
            Vd = V.sort_values('data', ascending=False).assign(data=lambda d: d.data.dt.strftime('%d/%m/%Y'))
            st.dataframe(Vd[[c_ for c_ in ('data', 'empresa', 'tipos', 'situacao', 'assunto', 'link') if c_ in Vd]].rename(columns={'data': 'Data', 'empresa': 'Empresa', 'tipos': 'Tipos', 'situacao': 'Situação', 'assunto': 'Assunto', 'link': 'Link'}),
                         hide_index=True, width='stretch', column_config={'Link': st.column_config.LinkColumn('Link', display_text='abrir')})

# ---------------------------------------------------------------- 8. escores e matrizes
with tabs[7]:
    ESC, d_esc = carrega_arquivo('escores', data); MZ, d_mz = carrega_arquivo('matrizes', data)
    if ESC is None or MZ is None: st.info('Ainda não há escores/matrizes em saida/historico/. Rode o pipeline (`python run_all.py`).')
    else:
        st.caption(f'Escores de {d_esc} e matrizes de {d_mz}. Corte atual = balanço mais recente já recebido (DT_RECEB); taxa observada = default da companhia (base limpa de eventos de crédito) nos 12 meses após o DT_RECEB, '
                   'em balanços de companhias com ações listadas na data.')
        c1, c2, c3 = st.columns(3)
        esc_k = c1.selectbox('Escore', list(NOMES_ESCORES), format_func=NOMES_ESCORES.get, key='esc_escore')
        zonas_k = mz.ORDEM_ZONAS[esc_k]; esc_z = c2.multiselect('Zona', zonas_k, key='esc_zona')
        EM = ESC.merge(R[R.status == 'analisada'][['cnpj', 'DD', 'PD_RN', 'PD_RW']], on='cnpj', how='left')
        esc_s = c3.multiselect('Setor', sorted(EM.setor.dropna().unique()), key='esc_setor')
        T = EM[(EM.financeira == (esc_k == 'z_estab')) & EM[esc_k].notna()].copy()
        if esc_z: T = T[T[f'zona_{esc_k}'].isin(esc_z)]
        if esc_s: T = T[T.setor.isin(esc_s)]
        T = T.rename(columns={f'zona_{esc_k}': 'zona'}).sort_values(esc_k)
        cartoes([('Companhias', f'{len(T)}', ''), ('Com PD do KMV', f'{int(T.PD_RN.notna().sum())}', '')])
        if not vazio(T, 'Nenhuma companhia com o escore, a zona e o setor escolhidos.'):
            mostra(T[[c for c in ('ticker', 'setor', 'data_balanco', esc_k, 'zona', 'DD', 'PD_RN', 'PD_RW') if c in T]], rotulos={'zona': 'Zona', 'data_balanco': 'Data do balanço', esc_k: NOMES_ESCORES[esc_k]}, height=360)
        mzk = MZ[MZ.escore == esc_k]
        dv = st.selectbox('Divergências', ['(nenhuma)', 'Todas', 'Mercado vê risco que o balanço não mostra', 'Balanço em distress que o mercado não vê'], key='esc_diverg',
                      help='Z″-EM seguro ou cinzento com PD_RN > 20%; ou Z″-EM em distress com PD_RN < 1%.')
        if dv != '(nenhuma)':
            DVS = edf_mod.divergencias(EM[EM.financeira == False].merge(R[R.status == 'analisada'][['cnpj', 'empresa', 'EDF', 'EDF_DD_Z', 'flags', 'pct_pregoes', 'ilíquido']], on='cnpj', how='left'))
            if dv != 'Todas': DVS = DVS[DVS.divergencia.str.lower() == dv.lower()]
            DVS = DVS.assign(liquidez=np.where(DVS['ilíquido'].fillna(False).astype(bool), 'ilíquido', 'líquido')).sort_values('PD_RN', ascending=False)
            if not vazio(DVS, 'Nenhuma companhia nessa divergência com os filtros atuais.'):
                st.caption(f'{len(DVS)} companhias na divergência (Z″-EM do balanço de {d_esc}). Em "balanço em distress que o mercado não vê", setor de utilidade pública/energia e balanço atípico (|Z″-EM| > 20) indicam provável viés do escore e não risco ignorado pelo mercado.')
                mostra(DVS[['empresa', 'ticker', 'setor', 'divergencia', 'altman_zem', 'zona_altman_zem', 'DD', 'PD_RN', 'EDF', 'liquidez', 'vies_escore', 'pct_pregoes', 'flags']],
                       rotulos={'divergencia': 'Divergência', 'altman_zem': 'Z″-EM', 'zona_altman_zem': 'Zona do Z″-EM', 'liquidez': 'Liquidez', 'vies_escore': 'Provável viés do escore', 'pct_pregoes': '% pregões', 'flags': 'Flags'}, height=340)
        if esc_k != 'z_estab':
            st.subheader('Concordância: zona do escore × faixa de PD_RN (corte atual)')
            conc = mzk[mzk.tipo_matriz == 'b_concordancia']; faixas = [f for _, _, f in mz.FAIXAS_PD]
            pc = conc[conc.metrica == 'pct_linha'].pivot(index='linha', columns='coluna', values='valor').reindex(index=zonas_k, columns=faixas)
            nn = conc[conc.metrica == 'n'].pivot(index='linha', columns='coluna', values='valor').reindex(index=zonas_k, columns=faixas)
            tot = nn.sum(axis=1)
            fh = go.Figure(go.Heatmap(z=pc.values, x=faixas, y=[f'{z} (n = {int(tot[z])})' for z in zonas_k], colorscale='Greys', zmin=0, zmax=1,
                                      text=[[f'{int(nn.loc[z, f])} ({fmt.pct(pc.loc[z, f])})' for f in faixas] for z in zonas_k], texttemplate='%{text}', hovertemplate='%{y}<br>PD_RN %{x}<br>%{text}<extra></extra>',
                                      colorbar=dict(title='% na linha', tickformat='.0%')))
            graf(fh.update_layout(xaxis_title='Faixa de PD_RN', yaxis_title='Zona do escore', yaxis=dict(autorange='reversed')))
            rho = mzk[(mzk.tipo_matriz == 'b_spearman') & (mzk.metrica == 'rho')]
            if len(rho): st.caption(f'Correlação de Spearman entre o escore e o DD: {fmt.esc3(rho.valor.iloc[0])} (n = {int(mzk[(mzk.tipo_matriz == "b_spearman") & (mzk.metrica == "n")].valor.iloc[0])}).')
        else: st.info('Financeiras não têm PD do KMV: não há matriz de concordância; valem a taxa observada e a AUC do Z de estabilidade.')
        st.subheader('Taxa de default observada por zona (painel histórico) e IC de Wilson a 95%')
        tx = mzk[mzk.tipo_matriz == 'c_painel_taxa'].pivot(index='linha', columns='metrica', values='valor').reindex(zonas_k + ['Total'])
        nb = tx.n_balancos; tab = pd.DataFrame({'Zona': tx.index, 'Balanços': [f"{int(n)}{' †' if n < mz.N_MIN else ''}" for n in nb], 'Defaults em 12 meses': tx.n_defaults.astype(int).values,
                                                  'Taxa observada': [fmt.pct(v) for v in tx.taxa], 'IC 95% (Wilson)': [f'{fmt.pct(a)} a {fmt.pct(b)}' for a, b in zip(tx.wilson_inf, tx.wilson_sup)]})
        PQ = mzk[mzk.tipo_matriz == 'c_comparacao_PQ'].pivot(index='linha', columns='metrica', values='valor').reindex(zonas_k + ['Total']) if (mzk.tipo_matriz == 'c_comparacao_PQ').any() else None
        if PQ is not None: tab['PD_RN média no corte (Q)'] = [fmt.pct(v) for v in PQ.PD_RN_media_Q]
        st.dataframe(tab, hide_index=True, width='stretch'); st.caption('† menos de 10 balanços na faixa. P = taxa observada no painel; Q = PD_RN média das companhias do corte atual na mesma zona.')
        st.subheader('Poder discriminante (AUC)')
        au = MZ[(MZ.tipo_matriz == 'd_auc') & (MZ.metrica == 'auc')].pivot(index='escore', columns='linha', values='valor')
        nd = MZ[(MZ.tipo_matriz == 'd_auc') & (MZ.metrica == 'n_defaults')].pivot(index='escore', columns='linha', values='valor')
        ordem = [k for k in list(NOMES_ESCORES) + ['z_estab_roa_trim', 'PD_RN', 'PD_RW'] if k in au.index]
        at_ = pd.DataFrame({'Escore': [NOMES_ESCORES.get(k, k) for k in ordem], 'AUC painel': [fmt.esc3(au.loc[k].get('painel', np.nan)) for k in ordem],
                            'Defaults (painel)': [fmt.num(nd.loc[k].get('painel', np.nan), 0) for k in ordem], 'AUC corte (grupo de referência)': [fmt.esc3(au.loc[k].get('corte', np.nan)) for k in ordem]})
        st.dataframe(at_, hide_index=True, width='stretch')
        st.download_button('Baixar matrizes (CSV)', MZ.to_csv(index=False).encode('utf-8'), f'matrizes_{d_mz}.csv', 'text/csv', key='dl_matrizes')

# ---------------------------------------------------------------- 9. curvas de crédito (run_aplicacoes.py; sob demanda, fora da rodada diária)
with tabs[8]:
    st.subheader('Curvas de crédito por emissor')
    arqs = sorted(glob.glob(os.path.join(HIST, 'curvas_credito_????-??-??.parquet')))
    if not arqs: st.info('Ainda não há curvas de crédito. Rode `python run_aplicacoes.py`.')
    else:
        dc = arqs[-1][-18:-8]; CC = pd.read_parquet(arqs[-1]); DB = pd.read_csv(os.path.join(HIST, f'debentures_spread_{dc}.csv'), dtype={'cnpj_kmv': str, 'cnpj_emissor': str})
        with open(os.path.join(BASE, 'src', 'aplicacoes', 'calibragem_spread.json'), encoding='utf-8') as fh: CAL = json.load(fh)
        st.caption(f'Data-base {dc}. Curva: {CAL["fonte_curva"]}. Debêntures: {CAL["fonte_debentures"]}. PD implícita de mercado (convenção LGD): N⁻¹(Q) = α + β·N⁻¹(P efetiva), com α = {fmt.num(CAL["alpha"])} e '
                   f'β = {fmt.num(CAL["beta"])}; erro (RMSE do log-spread) {fmt.num(CAL["erro_log"])}, {CAL["n_papeis"]} papéis de {CAL["n_emissores"]} emissores. '
                   'Spread = ℓ (o que o default não explica) + crédito (LGD × hazard Q). Spreads efetivos ao ano, em bps.')
        st.markdown('**Usos.** P do modelo: capital, provisão (Res. CMN 4.966), RAROC e limites. PD implícita de mercado: marcação a mercado e CVA. Sinal por emissor: resíduo médio mercado − modelo (bps) e gap entre a PD implícita e a P do modelo.')
        SN = carrega_opc('sinal_emissor', dc + '.csv')
        if SN is not None:
            st.markdown('**Sinal por emissor** (resíduo médio mercado − modelo; gap = PD implícita de mercado − P do modelo, 1 ano)')
            st.dataframe(pd.DataFrame({'Ticker': SN.ticker, 'Empresa': SN.empresa, 'Rating': SN.grau, 'Papéis': SN.papeis, 'Resíduo médio (bps)': SN.residuo_medio_bps, 'PD P (%)': SN.pd1_p_pct,
                                       'PD implícita (%)': SN.pd1_implicita_pct, 'Gap (p.p.)': SN.gap_pd_pp}).style.format({'Resíduo médio (bps)': '{:+.0f}', 'PD P (%)': '{:.2f}', 'PD implícita (%)': '{:.2f}',
                                       'Gap (p.p.)': '{:+.2f}'}, decimal=',', thousands='.', na_rep=''), hide_index=True, width='stretch', height=280)
        nomes = CC.drop_duplicates('cnpj').sort_values('empresa'); rot_ = {c: f'{e} ({t})' for c, e, t in zip(nomes.cnpj, nomes.empresa, nomes.ticker)}
        com_deb = DB.cnpj_kmv.dropna().value_counts()
        cnpj = st.selectbox('Emissor', list(rot_), index=list(rot_).index(com_deb.index[0]) if len(com_deb) and com_deb.index[0] in rot_ else 0, format_func=rot_.get, key='cc_emissor')
        g = CC[CC.cnpj == cnpj].sort_values('T'); db_ = DB[(DB.cnpj_kmv == cnpj) & DB.spread_mercado_bps.notna()]
        aviso = '; '.join(sorted({x for f in g['flags'] for x in f.split('; ') if x}))
        st.write(f'Rating **{g.grau.iloc[0]}**' + (f' · {aviso}' if aviso else ''))
        if g.suporte.iloc[0] != 'nenhum':
            st.info(f'Este emissor usa suporte de grupo **{g.suporte.iloc[0]}** de {g.ticker_ctl.iloc[0]}: a P efetiva ' +
                    ('é a curva do controlador.' if g.suporte.iloc[0] in ('forte', 'nucleo') else 'é a média, em probit, entre a do emissor e a do controlador (sem KMV próprio: a do controlador piorada em 1 nível de rating).'))
        c1, c2 = st.columns(2)
        with c1:
            f1 = go.Figure()
            for col, nome, estilo in (('cpd_q', 'PD implícita de mercado', 'solid'), ('cpd_p_efetiva', 'P efetiva', 'solid'), ('cpd_p_merton', 'P: Merton (diagnóstico)', 'dash'), ('cpd_q_kappa', 'Q: forma κ', 'dot')):
                f1.add_scatter(x=g['T'], y=g[col], mode='lines+markers', name=nome, line=dict(dash=estilo), hovertemplate=f'{nome}<br>%{{x}} anos: %{{y:.3%}}<extra></extra>')
            graf(f1.update_layout(title='PD acumulada por prazo', xaxis_title='Prazo (anos)', yaxis=dict(tickformat='.1%'), legend=dict(orientation='h', y=-0.25)))
        with c2:
            f2 = go.Figure()
            for esp, nome in (('quirografaria', 'Quirografária'), ('garantia_real', 'Garantia real'), ('flutuante', 'Flutuante'), ('subordinada', 'Subordinada')):
                f2.add_scatter(x=g['T'], y=np.expm1(g[f'spread_{esp}']) * 1e4, mode='lines', name=nome, hovertemplate=f'{nome}<br>%{{x}} anos: %{{y:.0f}} bps<extra></extra>')
            for inc_, nome, simbolo in ((False, 'Debêntures', 'circle'), (True, 'Debêntures incentivadas', 'diamond-open')):
                p_ = db_[db_.incentivada == inc_]
                if len(p_): f2.add_scatter(x=p_.duration_anos, y=p_.spread_mercado_bps, mode='markers', name=nome, marker=dict(symbol=simbolo, size=9), customdata=p_[['papel', 'especie', 'indexador']].values,
                                           hovertemplate='%{customdata[0]} (%{customdata[1]}, %{customdata[2]})<br>duration %{x:.2f}: %{y:.0f} bps<extra></extra>')
            graf(f2.update_layout(title='Parcela de crédito por senioridade e spread de mercado', xaxis_title='Prazo ou duration (anos)', yaxis_title='bps', legend=dict(orientation='h', y=-0.25)))
        st.dataframe(pd.DataFrame({'Prazo (anos)': [fmt.num(t) for t in g['T']], 'PD implícita': g.cpd_q.map(fmt.pct).values, 'CPD P efetiva': g.cpd_p_efetiva.map(fmt.pct).values, 'CPD P própria': g.cpd_p_hibrida.map(fmt.pct).values, 'CPD P migração': g.cpd_p_migracao.map(fmt.pct).values, 'CPD P Merton': g.cpd_p_merton.map(fmt.pct).values,
                                   'Gap Q − P (bps)': g.gap_pq_bps.map(fmt.num).values, 'Hazard P': g.hazard_p.map(fmt.pct).values, 'Hazard Q': g.hazard_q.map(fmt.pct).values}), hide_index=True, width='stretch')
        dd = db_[db_.spread_modelo_bps.notna()].sort_values(['incentivada', 'duration_anos'])
        if len(dd):
            f3 = go.Figure()
            for col, nome in (('l_bps', 'ℓ (não default)'), ('credito_bps', 'Crédito'), ('residuo_bps', 'Resíduo')):
                f3.add_bar(x=dd.papel, y=dd[col], name=nome, hovertemplate=f'{nome}<br>%{{x}}: %{{y:.0f}} bps<extra></extra>')
            f3.add_scatter(x=dd.papel, y=dd.spread_mercado_bps, mode='markers', name='Mercado', marker=dict(symbol='line-ew-open', size=16, line=dict(width=2)), hovertemplate='Mercado<br>%{x}: %{y:.0f} bps<extra></extra>')
            graf(f3.update_layout(title='Decomposição do spread por papel', barmode='relative', yaxis_title='bps', legend=dict(orientation='h', y=-0.3)))
        st.markdown('**Gap de spread por emissor** (spread quirografário com a PD implícita menos com a P; negativo = mercado mais otimista que o modelo)')
        h_ = st.columns(5, vertical_alignment='bottom')
        T0 = h_[0].selectbox('Prazo (anos)', sorted(CC['T'].unique()), index=sorted(CC['T'].unique()).index(3.0), key='gap_t')
        G_ = CC[CC['T'] == T0]
        gs_ = h_[1].multiselect('Setor', sorted(G_.setor.dropna().unique()), key='gap_setor'); gg_ = h_[2].multiselect('Rating do emissor', sorted(G_.grau.unique()), key='gap_grau')
        gsup = h_[3].multiselect('Suporte de grupo', sorted(G_.suporte.unique()), key='gap_suporte'); so_deb = h_[4].checkbox('Só com debênture', value=True, key='gap_deb')
        for col, sel in (('setor', gs_), ('grau', gg_), ('suporte', gsup)):
            if sel: G_ = G_[G_[col].isin(sel)]
        n_ = DB[DB.residuo_bps.notna()].groupby('cnpj_kmv').agg(papeis=('papel', 'size'), residuo=('residuo_bps', 'mean'))
        G_ = G_.join(n_, on='cnpj')
        if so_deb: G_ = G_[G_.papeis.notna()]
        G_ = G_.sort_values('gap_pq_bps')
        if not vazio(G_, 'Nenhum emissor com o prazo, o setor, o rating e o suporte escolhidos.'):
            st.dataframe(pd.DataFrame({'Ticker': G_.ticker, 'Empresa': G_.empresa, 'Rating': G_.grau, 'Suporte': G_.suporte, 'PD P': G_.cpd_p_efetiva.map(fmt.pct), 'PD implícita': G_.cpd_q.map(fmt.pct),
                                       'Gap Q − P (bps)': G_.gap_pq_bps, 'Papéis': G_.papeis, 'Resíduo médio (bps)': G_.residuo})
                         .style.format({'Gap Q − P (bps)': '{:+.0f}', 'Papéis': '{:.0f}', 'Resíduo médio (bps)': '{:+.0f}'}, decimal=',', thousands='.', na_rep=''), hide_index=True, width='stretch')
        st.markdown('**Rico e barato** (resíduo = spread de mercado − spread do modelo; positivo = barato)')
        T_ = DB[DB.residuo_bps.notna()]
        f_ = st.columns(5)
        setor_ = f_[0].multiselect('Setor do emissor', sorted(T_.setor.dropna().unique()), key='cc_setor'); grau_ = f_[1].multiselect('Rating', sorted(T_.grau.dropna().unique()), key='cc_grau')
        esp_ = f_[2].multiselect('Espécie', sorted(T_.especie.dropna().unique()), key='cc_especie'); idx_ = f_[3].multiselect('Indexador', sorted(T_.indexador.dropna().unique()), key='cc_idx')
        inc_ = f_[4].selectbox('Incentivadas', ['excluir', 'somente', 'incluir'], key='cc_inc')
        for col, sel in (('setor', setor_), ('grau', grau_), ('especie', esp_), ('indexador', idx_)):
            if sel: T_ = T_[T_[col].isin(sel)]
        if inc_ != 'incluir': T_ = T_[T_.incentivada == (inc_ == 'somente')]
        T_ = T_.sort_values('residuo_bps', ascending=False)
        if not vazio(T_, 'Nenhum papel com os filtros de rico e barato.'):
            st.dataframe(pd.DataFrame({'Papel': T_.papel, 'Ticker': T_.ticker, 'Rating': T_.grau, 'Espécie': T_.especie, 'Indexador': T_.indexador, 'Duration (anos)': T_.duration_anos,
                                       'Mercado (bps)': T_.spread_mercado_bps, 'ℓ (bps)': T_.l_bps, 'Crédito (bps)': T_.credito_bps, 'Modelo (bps)': T_.spread_modelo_bps, 'Resíduo (bps)': T_.residuo_bps, 'Observação': T_['flags'].fillna('')})
                         .style.format({'Duration (anos)': '{:.2f}', 'Mercado (bps)': '{:.0f}', 'ℓ (bps)': '{:.0f}', 'Crédito (bps)': '{:.0f}', 'Modelo (bps)': '{:.0f}', 'Resíduo (bps)': '{:+.0f}'}, decimal=',', thousands='.'), hide_index=True, width='stretch')

# ---------------------------------------------------------------- 10. instrumentos (carteira consolidada de run_aplicacoes.py)
with tabs[9]:
    st.subheader('Instrumentos: debêntures, CRI/CRA e empréstimos')
    arqs = sorted(glob.glob(os.path.join(HIST, 'instrumentos_????-??-??.parquet')))
    if not arqs: st.info('Ainda não há carteira consolidada. Rode `python run_aplicacoes.py`.')
    else:
        di = arqs[-1][-18:-8]; I = pd.read_parquet(arqs[-1]); FL = pd.read_parquet(os.path.join(HIST, f'fluxos_instrumentos_{di}.parquet'))
        _fi = carrega_opc('fontes', di + '.csv')
        if _fi is not None and len(fontes.fora_do_normal(_fi)):
            st.warning('**Fonte em contingência:** ' + ' · '.join(fontes.avisos(_fi)).replace('$', '&#36;'))
        st.caption(f'Data-base {di}. Valores em R\\$; títulos com posição sintética de R\\$ 1 milhão ao PU par; empréstimos da base sintética. ECL (Res. CMN 4.966) só no banking book.')
        c_ = st.columns(4)
        tp = c_[0].multiselect('Tipo', sorted(I.tipo.unique()), key='in_tipo'); lv = c_[1].multiselect('Livro', sorted(I.livro.unique()), key='in_livro')
        em = c_[2].multiselect('Emissor', sorted(I.emissor.dropna().unique()), key='in_emissor'); gr = c_[3].multiselect('Rating', sorted(I.grau.dropna().unique()), key='in_grau')
        V = I
        for col, sel in (('tipo', tp), ('livro', lv), ('emissor', em), ('grau', gr)):
            if sel: V = V[V[col].isin(sel)]
        if not vazio(V, 'Nenhum instrumento com os filtros de tipo, livro, emissor e rating.'):
            cartoes([('Instrumentos', f'{len(V)}', ''), ('Valor de modelo', fmt.brl(V.valor_modelo.sum()), ''), ('ECL ponderada', fmt.brl(V.ecl.sum()), ''), ('CS01', fmt.brl(V.cs01.sum()), ''), ('JTD', fmt.brl(V.jtd.sum()), '')], por_linha=5)
            cols = {'id': 'Instrumento', 'tipo': 'Tipo', 'livro': 'Livro', 'emissor': 'Emissor', 'grau': 'Rating', 'indexador': 'Indexador', 'duration': 'Duration', 'pu_mercado': 'PU ANBIMA', 'pu_modelo': 'Preço modelo',
                    'valor_modelo': 'Valor modelo', 'pd1_p': 'PD P', 'pd1_implicita': 'PD implícita', 'lgd': 'LGD', 'ead': 'EAD', 'estagio': 'Estágio', 'ecl': 'ECL', 'cs01': 'CS01', 'jtd': 'JTD', 'flags': 'Flags', 'fontes_contingencia': 'Fontes em contingência'}
            fm = {'Duration': '{:.2f}', 'PU ANBIMA': '{:,.2f}', 'Preço modelo': '{:,.2f}', 'Valor modelo': '{:,.0f}', 'PD P': '{:.2%}', 'PD implícita': '{:.2%}', 'LGD': '{:.0%}', 'EAD': '{:,.0f}', 'Estágio': '{:.0f}',
                  'ECL': '{:,.0f}', 'CS01': '{:,.0f}', 'JTD': '{:,.0f}'}
            D_ = V[list(cols)].rename(columns=cols)      # texto pt-BR com '–' onde não há modelo (emissor sem KMV): o st.dataframe mostraria 'None'
            for c_n, f_ in fm.items(): D_[c_n] = D_[c_n].map(lambda v, f_=f_: '–' if pd.isna(v) else f_.format(v).replace(',', '§').replace('.', ',').replace('§', '.'))
            st.dataframe(D_.astype(object).where(D_.notna(), '–'), hide_index=True, width='stretch', height=360)
            st.markdown('**Precificação papel a papel**')
            P = V[V.pu_modelo.notna()]
            if not vazio(P, 'Nenhum instrumento filtrado tem preço de modelo.'):
                sel = st.selectbox('Instrumento', list(P.id), format_func=lambda k: f'{k} · {P.emissor[P.id == k].iloc[0]}', key='in_papel')
                x = P[P.id == sel].iloc[0]
                cartoes([('Preço de modelo', fmt.num(x.pu_modelo), ''), ('PU ANBIMA', fmt.num(x.pu_mercado), ''), ('PU do fluxo na taxa ANBIMA', fmt.num(x.pu_taxa_mercado), ''), ('Preço sem risco', fmt.num(x.pu_livre_risco), '')])
                c1, c2 = st.columns(2)
                with c1:
                    dec = pd.DataFrame({'Parcela': ['ℓ (não crédito)', 'Crédito (PD implícita)', 'Spread de modelo', 'Spread de mercado', 'Resíduo'],
                                        'bps': [x.l_bps, x.credito_bps, x.spread_modelo_bps, x.spread_mercado_bps, x.residuo_bps]})
                    st.dataframe(dec.style.format({'bps': '{:.0f}'}, na_rep='–'), hide_index=True, width='stretch')
                with c2:
                    fx = FL[FL.id == sel]
                    f_ = go.Figure(); f_.add_bar(x=fx.data, y=fx.juros, name='juros'); f_.add_bar(x=fx.data, y=fx.amortizacao, name='amortização')
                    graf(f_.update_layout(title='Fluxo por unidade', barmode='stack', legend=dict(orientation='h', y=-0.25)))
                st.dataframe(FL[FL.id == sel].drop(columns='id').style.format({'data': lambda d: f'{d:%d/%m/%Y}', 't': '{:.3f}', 'saldo_antes': '{:,.2f}', 'juros': '{:,.2f}', 'amortizacao': '{:,.2f}', 'total': '{:,.2f}',
                              'df_modelo': '{:.4f}', 'vp_modelo': '{:,.2f}', 'df_livre_risco': '{:.4f}'}, decimal=',', thousands='.'), hide_index=True, width='stretch', height=240)
            st.markdown('**ECL por estágio e cenário** (banking book, R\\$)')
            B = V[V.ecl.notna()]
            if not vazio(B, 'Nenhum instrumento filtrado está no banking book (sem ECL).'):
                g = B.groupby(['tipo', 'estagio'])[['ead', 'ecl_base', 'ecl_otimista', 'ecl_adverso', 'ecl']].sum().reset_index()
                st.dataframe(g.rename(columns={'tipo': 'Tipo', 'estagio': 'Estágio', 'ead': 'EAD', 'ecl_base': 'Base', 'ecl_otimista': 'Otimista', 'ecl_adverso': 'Adverso', 'ecl': 'Ponderada'})
                             .style.format({c: '{:,.0f}' for c in ('EAD', 'Base', 'Otimista', 'Adverso', 'Ponderada')} | {'Estágio': '{:.0f}'}, decimal=',', thousands='.'), hide_index=True, width='stretch')
    calculadora_marcacao()

# ---------------------------------------------------------------- 11. consistência de preços (mercados líquidos; run_aplicacoes.py)
with tabs[10]:
    st.subheader('Consistência de preços em mercados líquidos')
    arqs = sorted(glob.glob(os.path.join(HIST, 'consistencia_semaforo_????-??-??.csv')))
    if not arqs: st.info('Ainda não há conferência de preços. Rode `python run_aplicacoes.py`.')
    else:
        dp = arqs[-1][-14:-4]; le = lambda n: carrega_opc(n, dp + '.csv')
        st.caption(f'Data-base {dp}. Metas: títulos públicos |erro| ≤ 0,01 bp; debêntures mediana ≤ 1 bp e p90 ≤ 3 bp por indexador; PLA com os limites do FRTB a partir de 60 dias de histórico.')
        icone = {'verde': '🟢', 'amarelo': '🟡', 'vermelho': '🔴', 'em acompanhamento': '⚪'}
        SM = le('consistencia_semaforo')
        st.dataframe(pd.DataFrame({'': SM.semaforo.map(icone), 'Meta': SM.meta, 'Valor': SM.valor.map(lambda v: fmt.num(v, 3))}), hide_index=True, width='stretch')
        num3 = lambda T, cols: T.style.format({c: '{:.3f}' for c in cols if c in T}, decimal=',', thousands='.', na_rep='–')
        st.markdown('**Aderência ao Manual de MVJ** (Safra, seções 6.7.8, 7 e 4.4)')
        AD = aderencia.quadro(HIST, dp)
        st.dataframe(pd.DataFrame({'': AD.status.map({'atende': '🟢', 'parcial': '🟡', 'não atende': '🔴'}), 'Item': AD['item'], 'Status': AD.status, 'Evidência': AD.evidencia}), hide_index=True, width='stretch',
                     column_config={'Evidência': st.column_config.TextColumn(width='large')})
        f_laudo = os.path.join(HIST, 'laudos', f'laudo_{dp}.xlsx')
        if os.path.exists(f_laudo):
            with open(f_laudo, 'rb') as fh: st.download_button('Baixar o laudo diário de marcação (XLSX)', fh.read(), f'laudo_{dp}.xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', key='dl_laudo_mvj')
        st.markdown('**Títulos públicos** (erro por título, na data-base)')
        TP = le('consistencia_titulos'); h = TP[TP.data == dp]
        st.dataframe(num3(h[['titulo', 'vencimento', 'taxa', 'pu_anbima', 'pu_calculado', 'erro_pu', 'erro_bp', 'taxa_ettj', 'erro_ettj_bp']].rename(columns={'titulo': 'Título', 'vencimento': 'Vencimento', 'taxa': 'Taxa ANBIMA',
                          'pu_anbima': 'PU ANBIMA', 'pu_calculado': 'PU calculado', 'erro_pu': 'Erro PU', 'erro_bp': 'Erro (bp)', 'taxa_ettj': 'Taxa pela ETTJ', 'erro_ettj_bp': 'ETTJ − ANBIMA (bp)'}),
                          ['Taxa ANBIMA', 'PU ANBIMA', 'PU calculado', 'Erro PU', 'Erro (bp)', 'Taxa pela ETTJ', 'ETTJ − ANBIMA (bp)']), hide_index=True, width='stretch', height=320)
        st.markdown('**Debêntures por indexador** (sem eventos extraordinários)')
        RS = le('consistencia_resumo'); RS = RS.assign(semaforo=RS.semaforo.map(icone))
        st.dataframe(num3(RS.rename(columns={'indexador': 'Indexador', 'mediana_bp': 'Mediana (bp)', 'p90_bp': 'P90 (bp)', 'ate_1bp_pct': '% até 1 bp', 'ate_3bp_pct': '% até 3 bp', 'ate_10bp_pct': '% até 10 bp',
                          'acima_10bp': 'Acima de 10 bp', 'vna_do_par': 'VNA do PU par', 'semaforo': ''}), ['Mediana (bp)', 'P90 (bp)', '% até 1 bp', '% até 3 bp', '% até 10 bp']), hide_index=True, width='stretch')
        RD = le('consistencia_debentures'); fora = RD[RD.causa.fillna('').ne('') | RD.evento.fillna('').ne('')]
        st.markdown('**Papéis fora da meta ou acima de 10 bp**')
        if not vazio(fora, 'Nenhum papel fora da meta nesta data-base.'):
            st.dataframe(num3(fora[['papel', 'indexador', 'erro_bp', 'erro_par_bp', 'vna_fonte', 'evento', 'causa']].rename(columns={'papel': 'Papel', 'indexador': 'Indexador', 'erro_bp': 'Erro (bp)',
                              'erro_par_bp': 'Erro do PU par (bp)', 'vna_fonte': 'VNA', 'evento': 'Evento', 'causa': 'Causa'}), ['Erro (bp)', 'Erro do PU par (bp)']), hide_index=True, width='stretch', height=260)
        st.markdown('**Backtest de marcação fora da amostra** (erro em bps de spread contra a ANBIMA)')
        BR = le('backtest_resumo'); c_ = st.columns(2)
        corte = c_[0].selectbox('Corte', list(BR.corte.unique()), key='bt_corte'); am = c_[1].selectbox('Amostra', list(BR.amostra.unique()), key='bt_amostra')
        br_ = BR[(BR.corte == corte) & (BR.amostra == am)]
        if not vazio(br_, 'Sem backtest para esse corte e essa amostra.'):
            st.dataframe(num3(br_.drop(columns=['corte', 'amostra']).rename(columns={'faixa': 'Faixa', 'metodo': 'Método', 'n': 'Papéis', 'cobertura_pct': 'Cobertura (%)',
                              'mediana_abs_bp': 'Mediana |erro|', 'p90_abs_bp': 'P90 |erro|', 'vies_mediano_bp': 'Viés mediano'}), ['Cobertura (%)', 'Mediana |erro|', 'P90 |erro|', 'Viés mediano']), hide_index=True, width='stretch')
        st.markdown('**Explicação de P&L (PLA): só risco nos dois lados**')
        PL = le('pla_resumo'); pla_ = le('pla')
        if PL is None or pla_ is None or 'metodo' not in PL: st.info('Ainda não há PLA. Rode `python run_aplicacoes.py`.')
        else:
            nd = pla_.data.nunique() + 1
            st.caption(f'{nd} dias de histórico ({nd - 1} variações diárias, {len(pla_)} pares papel-dia; {fmt.num(100 * pla_.empate.mean(), 3)}% com taxa indicativa inalterada). O semáforo do FRTB só vale a partir de '
                       f'{cons.PLA_MIN_DIAS} dias; antes disso, "em acompanhamento". Observado e explicado não incluem juros/correção do dia nem cupons e amortizações.')
            c_ = st.columns(3)
            corte = c_[0].selectbox('Corte', list(PL.corte.unique()), key='pla_corte'); met = c_[1].selectbox('Explicado por', list(PL.metodo.unique()), key='pla_metodo')
            am = c_[2].selectbox('Pares', ['todos os pares', 'sem empates'], key='pla_amostra')
            V_ = PL[(PL.corte == corte) & (PL.metodo == met) & (PL.amostra == am)].drop(columns=['corte', 'metodo', 'amostra'])
            V_ = V_.assign(zona=V_.zona.fillna('').map(lambda z: f'{icone.get(z, "")} {z}'.strip()))
            if not vazio(V_, 'Sem PLA para esse corte, método e amostra.'):
                st.dataframe(num3(V_.rename(columns={'nivel': 'Nível', 'grupo': 'Grupo', 'empates_pct': 'Empates (%)', 'spearman': 'Spearman', 'ks': 'KS', 'zona': 'Zona',
                                  'mediana_abs_residuo_bp': 'Resíduo mediano (bp do PU)'}), ['Empates (%)', 'Spearman', 'KS', 'Resíduo mediano (bp do PU)']), hide_index=True, width='stretch')
        BH = le('backtest_hierarquia_resumo')
        if BH is not None:
            st.markdown('**Backtest da hierarquia de marcação** (a partir do critério 3; erro em bps de spread)')
            c_ = st.columns(3)
            cl = c_[0].selectbox('Tratamento', list(BH.classe.unique()), index=list(BH.classe.unique()).index('tributado'), key='bh_classe')
            co = c_[1].selectbox('Corte', list(BH.corte.unique()), key='bh_corte'); am = c_[2].selectbox('Amostra', list(BH.amostra.unique()), key='bh_amostra')
            bh_ = BH[(BH.classe == cl) & (BH.corte == co) & (BH.amostra == am)]
            if not vazio(bh_, 'Sem backtest da hierarquia para essa combinação.'):
                st.dataframe(num3(bh_.drop(columns=['classe', 'corte', 'amostra']).rename(columns={'faixa': 'Faixa', 'metodo': 'Método', 'n': 'Papéis',
                                  'mediana_abs_bp': 'Mediana |erro|', 'p90_abs_bp': 'P90 |erro|'}), ['Mediana |erro|', 'P90 |erro|']), hide_index=True, width='stretch')

# ---------------------------------------------------------------- 12. provisão corporate (CMN 4.966 / IFRS 9; src/provisao/)
@st.cache_resource(show_spinner=False)
def _prov_base(dt): return prov_pd.carrega_base(HIST, dt)

@st.cache_data(show_spinner='Calculando a provisão…', max_entries=3)
def _prov_calcula(dados, dt):
    """Calcula em memória (cache_data não grava em disco). dados: bytes do XLSX enviado, ou None para a base simulada."""
    B = _prov_base(dt); par = prov_ecl.parametros_df(); avisos = []; P = None
    if dados is None: ops, simulada = prov_sim.gera(B), True
    else:
        X = pd.ExcelFile(io.BytesIO(dados)); simulada = False
        if 'Operacoes' not in X.sheet_names: raise ValueError('o XLSX não tem a aba "Operacoes" (use o layout baixado aqui)')
        ops = pd.read_excel(X, sheet_name='Operacoes', dtype=object)
        if 'Parametros' in X.sheet_names:
            try:
                par_env = pd.read_excel(X, sheet_name='Parametros'); P = prov_ecl.carrega_params(par_env); par = par_env; avisos.append('Parâmetros lidos da aba Parametros do arquivo enviado.')
            except Exception as e: avisos.append(f'Aba Parametros ignorada ({e}); usando os parâmetros padrão.')
    P = P or prov_ecl.carrega_params()
    ops, av = prov_layout.valida(ops, B.data); avisos += av
    R = prov_ecl.calcula(ops, B, P); RS = prov_ecl.resumo_estagios(R); fora = prov_ecl.fora_da_carteira(R, B)
    nv = int((R.sicr_mercado & ~R.persistencia_verificavel).sum())
    if P['prioridade_pd'] == 'mercado' and nv: avisos.append(f'Persistência do SICR não verificável em {nv} operação(ões): falta observação mensal. Rode src/provisao/painel_mensal.py após a rodada.')
    xlsx, erro_xlsx = None, ''
    try: xlsx = prov_ecl.xlsx_resultado(R, RS, par, simulada, data_kmv=B.data, prioridade=P['prioridade_pd'], ref_piso=P['ref_piso'], avisos=avisos, fora=fora, arquivo=dados, semente=prov_sim.SEMENTE)
    except Exception as e: erro_xlsx = f'{type(e).__name__}: {e}'
    return dict(R=R, RS=RS, avisos=avisos, simulada=simulada, data=B.data, data_ant=B.data_ant, prioridade=P['prioridade_pd'], ref_piso=P['ref_piso'], fora=fora, xlsx=xlsx, erro_xlsx=erro_xlsx, choque=prov_pd.choque_sistemico(B), persistencia=P['persistencia'])

with tabs[11]:
    st.subheader('Provisão corporate (Res. CMN 4.966 / IFRS 9) com PD de mercado')
    st.caption('Ferramenta de apoio: não substitui o modelo do banco. Pisos do estágio 3: Anexo I da Res. BCB 352/2023 (texto consolidado, referência em parametros_provisao.csv). Limiares de SICR, LGD e CCF '
               'padrão são premissas da ferramenta. O que você envia é processado em memória e não é gravado em disco.')
    if not datas: st.info('Sem rodada do KMV.')
    else:
        dt_prov = datas[-1]
        c_a, c_b, c_c = st.columns([1, 1, 2])
        c_a.download_button('Baixar layout (XLSX)', prov_layout.template_xlsx(prov_ecl.parametros_df()), 'layout_provisao_corporate.xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', key='dl_layout_prov',
                            help='Abas Operacoes (10 linhas de exemplo), Dicionario e Parametros')
        if c_b.button('Usar base simulada', key='prov_usa_sim'): st.session_state['prov_sim'] = True
        up = c_c.file_uploader('Enviar o layout preenchido (XLSX)', type=['xlsx'], key='prov_upload', on_change=lambda: st.session_state.update(prov_sim=False))
        dados = None if (st.session_state.get('prov_sim') or up is None) else up.getvalue()
        if up is None and not st.session_state.get('prov_sim'): st.info('Baixe o layout, preencha a aba Operacoes e envie o arquivo; ou use a base simulada para ver a ferramenta funcionando.')
        else:
            try: X_ = _prov_calcula(dados, dt_prov)
            except ValueError as e: st.error(str(e)); X_ = None
            except Exception as e: st.error(f'Não foi possível calcular a provisão ({type(e).__name__}: {e}).'); X_ = None
            if X_ is not None:
                R, RS, avisos, simulada, dt_kmv = X_['R'], X_['RS'], X_['avisos'], X_['simulada'], X_['data']
                if simulada: st.warning('**BASE SIMULADA**: nenhuma operação é real. Mistura companhias reais da amostra do KMV (CNPJ exato, filiais e subsidiárias), empresas fictícias sem ações e operações sem CNPJ. PDs internas, saldos, atrasos e datas são sorteados (semente fixa); só os atrasos são dosados.')
                for a in avisos: (st.warning if 'sem identificação' in a or 'descontinuada' in a or 'não verificável' in a else st.caption)(a)
                regra = {'interna': 'prevalece a **PD interna** (modelo do banco). O estágio automático vem só de atraso, evento formal, reestruturação e PD interna; o SICR pelo mercado é **sinal de acompanhamento**',
                         'mercado': f'prevalece a **PD de mercado** (EDF do KMV). O SICR pela EDF relativa ao setor leva ao estágio 2 se valer em {X_["persistencia"]} observações mensais consecutivas'}[X_['prioridade']]
                st.info(f'Regra ativa `prioridade_pd = {X_["prioridade"]}`: {regra}.')
                st.caption(f'PD de mercado da rodada de {datetime.datetime.strptime(dt_kmv, "%Y-%m-%d"):%d/%m/%Y}. {len(R)} operações; {int(R.cnpj[R.cnpj != ""].nunique())} tomadores identificados.')
                UR = R[R.pd_ultimo_recurso]
                if len(UR):
                    st.error(f'**{len(UR)} operação(ões) com PD de último recurso** (sem PD interna, de mercado, de setor × rating ou de rating: usada a mediana da amostra).')
                    st.dataframe(UR[['id_operacao', 'razao_social', 'estagio', 'ead', 'pd_usada', 'provisao']].rename(columns={'id_operacao': 'Operação', 'razao_social': 'Razão social', 'estagio': 'Estágio', 'ead': 'EAD (R$)',
                                 'pd_usada': 'PD usada', 'provisao': 'Provisão (R$)'}).style.format({'EAD (R$)': '{:,.0f}', 'PD usada': '{:.2%}', 'Provisão (R$)': '{:,.0f}'}, decimal=',', thousands='.'), hide_index=True, width='stretch')
                tot = RS[RS.estagio == 'Total'].iloc[0]; e = {k: RS[RS.estagio == str(k)].iloc[0] for k in (1, 2, 3)}
                cartoes([('Provisão total', fmt.brl(tot.provisao), fmt.num(tot.provisao)), *[(f'Estágio {k}: provisão', fmt.brl(e[k].provisao), fmt.num(e[k].provisao)) for k in (1, 2, 3)]])
                cartoes([('EAD total', fmt.brl(tot.ead), fmt.num(tot.ead)), *[(f'Estágio {k}: operações · cobertura', f'{int(e[k].operacoes)} · {fmt.pct(e[k].cobertura)}', 'EAD ' + fmt.num(e[k].ead)) for k in (1, 2, 3)]])
                n_cas = R.casamento.value_counts()
                cartoes([('PD de último recurso', str(int(R.pd_ultimo_recurso.sum())), 'operações'), ('Sem identificação do tomador', str(int(R.sem_identificacao.sum())), 'operações sem CNPJ'),
                         ('Suporte de grupo', str(int(R.suporte_grupo.sum())), 'referência: controladora'), ('SICR sinalizado pelo mercado', str(int(R.sicr_mercado_sinalizado.sum())), 'acompanhamento; não muda o estágio'), ('Casamento exato · raiz', f'{n_cas.get("exato", 0)} · {n_cas.get("raiz", 0)}', f'grupo {n_cas.get("grupo", 0)} · nenhum {n_cas.get("nenhum", 0)}')])
                st.markdown('**Por estágio**')
                st.dataframe(RS.rename(columns={'estagio': 'Estágio', 'operacoes': 'Operações', 'ead': 'EAD (R$)', 'provisao': 'Provisão (R$)', 'cobertura': 'Cobertura'}).style.format(
                    {'EAD (R$)': '{:,.0f}', 'Provisão (R$)': '{:,.0f}', 'Cobertura': '{:.2%}', 'Operações': '{:.0f}'}, decimal=',', thousands='.', na_rep='–'), hide_index=True, width='stretch')
                st.markdown('**Por operação**')
                cols_op = ['id_operacao', 'razao_social', 'casamento', 'estagio', 'motivo_estagio', 'estagio_interno', 'estagio_atual', 'ead', 'pd_usada', 'fonte_pd', 'pd_alternativa', 'fonte_pd_alternativa', 'pd_originacao', 'pd_atual_sicr', 'serie_sicr', 'falencia', 'lgd',
                           'prazo_meses', 'provisao', 'cobertura', 'meses_inadimplencia', 'piso_pct', 'piso_aplicado', 'suporte_grupo', 'sem_identificacao', 'pd_ultimo_recurso', 'alertas']
                est_f = st.multiselect('Filtrar estágio', [1, 2, 3], default=[1, 2, 3], key='prov_est')
                T_ = R[R.estagio.isin(est_f)][cols_op]
                if not vazio(T_, 'Nenhuma operação nos estágios escolhidos.'):
                    st.dataframe(T_.style.format({'ead': '{:,.0f}', 'provisao': '{:,.0f}', 'pd_usada': '{:.2%}', 'pd_alternativa': '{:.2%}', 'pd_originacao': '{:.2%}', 'pd_atual_sicr': '{:.2%}', 'lgd': '{:.1%}', 'cobertura': '{:.2%}', 'piso_pct': '{:.1%}',
                                                    'meses_inadimplencia': '{:.0f}', 'estagio_atual': '{:.0f}'}, decimal=',', thousands='.', na_rep='–'), hide_index=True, width='stretch', height=360)
                with st.expander('Diagnóstico do estágio 2: lifetime × 12 meses'):
                    DG = prov_ecl.diagnostico_estagio2(R)
                    st.caption('A razão fica em 1 quando o prazo é curto ou a amortização é rápida: o 12m não desconta nem amortiza, e o lifetime nunca fica abaixo dele.')
                    st.dataframe(DG.rename(columns={'id_operacao': 'Operação', 'razao_social': 'Razão social', 'prazo_meses': 'Prazo (meses)', 'ecl_12m': 'ECL 12m (R$)', 'ecl_vida': 'ECL lifetime (R$)', 'razao_vida_12m': 'Lifetime / 12m'}).style.format(
                        {'ECL 12m (R$)': '{:,.0f}', 'ECL lifetime (R$)': '{:,.0f}', 'Lifetime / 12m': '{:.2f}x'}, decimal=',', thousands='.', na_rep='–'), hide_index=True, width='stretch')
                st.markdown('**PD interna × EDF (PD de mercado)**')
                DV = prov_ecl.divergencias(R, 20); BO = R[R.pd_interna.notna() & R.pd_mercado.notna() & ~R.suporte_grupo]
                if len(BO) == 0: st.info('Nenhuma operação tem as duas PDs (interna e EDF).')
                else:
                    fig = go.Figure(go.Scatter(x=BO.pd_mercado, y=BO.pd_interna, mode='markers', text=BO.razao_social + ' (' + BO.id_operacao + ')', marker=dict(color=C_AZ, size=7, opacity=.7),
                                               hovertemplate='%{text}<br>EDF %{x:.2%}<br>PD interna %{y:.2%}<extra></extra>', name='operações'))
                    lo, hi = float(min(BO.pd_mercado.min(), BO.pd_interna.min())), float(max(BO.pd_mercado.max(), BO.pd_interna.max()))
                    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode='lines', line=dict(color=C_CZ, dash='dash'), name='PD interna = EDF'))
                    fig.update_layout(xaxis=dict(title='EDF (PD de mercado, 12m)', type='log', **PCT2), yaxis=dict(title='PD interna 12m', type='log', **PCT2), height=420, margin=dict(t=20), legend=dict(orientation='h'))
                    graf(fig)
                    st.markdown('**As 20 maiores divergências** (uma linha por tomador, a operação de maior saldo; |ln(PD interna / EDF)|)')
                    st.dataframe(DV.rename(columns={'cnpj': 'CNPJ', 'razao_social': 'Razão social', 'pd_interna': 'PD interna', 'pd_mercado': 'EDF', 'razao': 'Interna / EDF', 'estagio': 'Estágio (mercado)',
                                                    'estagio_interno': 'Estágio (interno)', 'saldo_devedor': 'Saldo (R$)', 'divergencia_abs': '|ln(razão)|'}).style.format(
                        {'PD interna': '{:.2%}', 'EDF': '{:.2%}', 'Interna / EDF': '{:.2f}x', 'Saldo (R$)': '{:,.0f}', '|ln(razão)|': '{:.2f}'}, decimal=',', thousands='.'), hide_index=True, width='stretch')
                ROT_ = {'id_operacao': 'Operação', 'razao_social': 'Razão social', 'estagio': 'Estágio', 'estagio_interno': 'Estágio (interno)', 'pd_originacao': 'EDF originação', 'pd_atual_sicr': 'EDF atual',
                        'razao_absoluta': 'Razão absoluta', 'razao_relativa': 'Razão relativa ao setor', 'referencia_setorial': 'Referência', 'sicr_mercado_persistente': 'Persistente', 'ead': 'EAD (R$)', 'provisao': 'Provisão (R$)'}
                FMT_ = {'EDF originação': '{:.2%}', 'EDF atual': '{:.2%}', 'Razão absoluta': '{:.2f}x', 'Razão relativa ao setor': '{:.2f}x', 'EAD (R$)': '{:,.0f}', 'Provisão (R$)': '{:,.0f}'}
                def quadro_(T):
                    T = T.rename(columns=ROT_)
                    st.dataframe(T.style.format({k: v for k, v in FMT_.items() if k in T}, decimal=',', thousands='.', na_rep='–'), hide_index=True, width='stretch')
                if X_['prioridade'] == 'interna':
                    st.markdown('**SICR sinalizado pelo mercado: lista de acompanhamento** (EDF relativa ao setor acima dos limiares; o estágio não muda)')
                    SM = prov_ecl.acompanhamento_mercado(R)
                    if len(SM) == 0: st.caption('Nenhuma operação.')
                    else: quadro_(SM)
                else:
                    st.markdown('**SICR antecipado pelo mercado** (estágio 2 pela EDF; o olhar interno ainda os mantém no estágio 1)')
                    SA = R[R.sicr_antecipado_mercado]
                    if len(SA) == 0: st.caption('Nenhuma operação.')
                    else: quadro_(SA[['id_operacao', 'razao_social', 'estagio_interno', 'pd_originacao', 'pd_atual_sicr', 'razao_absoluta', 'razao_relativa', 'ead', 'provisao']])
                st.markdown('**Choque sistêmico** (mediana da EDF da amostra)')
                st.caption('Evidência para ajuste prospectivo (overlay). Informativo: fora do estagiamento e da provisão. Mesmas companhias nas duas datas de cada linha.')
                st.dataframe(X_['choque'].rename(columns={'comparacao': 'Rodada atual contra', 'data_referencia': 'Data de referência', 'companhias': 'Companhias', 'mediana_referencia': 'Mediana na referência',
                             'mediana_atual': 'Mediana atual', 'variacao_pp': 'Variação (p.p.)', 'variacao_relativa': 'Variação relativa'}).style.format(
                    {'Mediana na referência': '{:.2%}', 'Mediana atual': '{:.2%}', 'Variação (p.p.)': '{:+.2f}', 'Variação relativa': '{:+.0%}'}, decimal=',', thousands='.'), hide_index=True, width='stretch')
                st.markdown('**Universo de mercado fora da carteira** (companhias do KMV que não são tomadoras na base; informativo, fora da provisão)')
                FC = X_['fora']; c1_, c2_ = st.columns([1, 3])
                ordem = c1_.selectbox('Ordenar por', ['EDF', 'Piora na semana'], key='prov_fora_ordem')
                c2_.caption(f'{len(FC)} companhias; {int((FC.variacao_semana_pp > 0).sum())} com EDF maior que na rodada de ' + (f'{datetime.datetime.strptime(X_["data_ant"], "%Y-%m-%d"):%d/%m/%Y}.' if X_['data_ant'] else '(sem rodada anterior).'))
                if ordem == 'Piora na semana': FC = FC.sort_values(['variacao_semana_pp', 'edf'], ascending=False)
                if not vazio(FC, 'Todas as companhias do KMV são tomadoras na base.'):
                    st.dataframe(FC[['empresa', 'setor', 'edf', 'edf_semana_anterior', 'variacao_semana_pp', 'controladora_de_tomador']].rename(columns={'empresa': 'Empresa', 'setor': 'Setor', 'edf': 'EDF 12m',
                                 'edf_semana_anterior': 'EDF uma semana antes', 'variacao_semana_pp': 'Variação (p.p.)', 'controladora_de_tomador': 'Controladora de tomador'}).style.format(
                        {'EDF 12m': '{:.2%}', 'EDF uma semana antes': '{:.2%}', 'Variação (p.p.)': '{:+.2f}'}, decimal=',', thousands='.', na_rep='–'), hide_index=True, width='stretch', height=320)
                if X_['xlsx'] is not None: st.download_button('Baixar o resultado (XLSX)', X_['xlsx'], f'provisao_corporate_{dt_kmv}.xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', key='dl_prov_res')
                else: st.warning(f'Planilha de resultado indisponível ({X_["erro_xlsx"]}).')

# ---------------------------------------------------------------- 13. sinais de alerta: PD interna × mercado (src/alertas/)
@st.cache_resource(show_spinner=False)
def _al_base(dt): return al_sinais.carrega_base(HIST, dt)

@st.cache_data(show_spinner='Avaliando os sinais…', max_entries=3)
def _al_calcula(dados, dt, envio=None):
    """Calcula em memória (cache_data não grava em disco). dados: bytes do XLSX enviado, ou None para a base simulada.
    envio: marca de cada nova simulação ou envio, para gerar um PDF novo (os filtros da aba reaproveitam o cache)."""
    B = _al_base(dt); par = al_layout.carrega_params(); tabela = al_layout.parametros_df(); avisos = []
    if dados is None:
        T, simulada, origem = al_sim.gera(B), True, al_xlsx.BASE_SIMULADA; avisos += T.attrs.get('avisos', [])
    else:
        X = pd.ExcelFile(io.BytesIO(dados)); simulada, origem = False, hashlib.sha256(dados).hexdigest()
        if 'Tomadores' not in X.sheet_names: raise ValueError('o XLSX não tem a aba "Tomadores" (use o layout baixado aqui)')
        T = pd.read_excel(X, sheet_name='Tomadores', dtype=object)
        if 'Parametros' in X.sheet_names:
            try:
                env = pd.read_excel(X, sheet_name='Parametros', dtype=str); par = al_layout.carrega_params(env); tabela = env; avisos.append('Parâmetros lidos da aba Parametros do arquivo enviado.')
            except Exception as e: avisos.append(f'Aba Parametros ignorada ({e}); usando os parâmetros padrão.')
    T, av = al_layout.valida(T, B.data)
    R, av2 = al_sinais.avalia(T, B, par); C, P, resumo = al_sinais.concordancia(R); avisos += av + av2
    xlsx, erro = None, ''
    try: xlsx = al_xlsx.exporta(R, (C, P), resumo, tabela, origem, B.data, avisos)
    except Exception as e: erro = f'{type(e).__name__}: {e}'
    pdf, erro_pdf, gerado = None, '', datetime.datetime.now()
    try: pdf = al_pdf.gera(R, (C, P), resumo, par, origem, B.data, avisos, simulada, gerado=gerado)
    except Exception as e: erro_pdf = f'{type(e).__name__}: {e}'
    return dict(R=R, C=C, P=P, resumo=resumo, par=par, avisos=avisos, simulada=simulada, data=B.data, xlsx=xlsx, erro_xlsx=erro, pdf=pdf, erro_pdf=erro_pdf, gerado=gerado)

ROT_AL = {'cnpj': 'CNPJ', 'razao_social': 'Razão social', 'casamento': 'Casamento', 'setor': 'Setor', 'rating_interno': 'Rating interno', 'pd_interna_12m': 'PD interna', 'rating_equivalente_interno': 'Equivalente interno',
          'edf': 'EDF', 'rating_mercado': 'Rating de mercado', 'gap_notches': 'Gap (notches)', 'gap_setor': 'Mediana do gap', 'gap_relativo': 'Gap relativo', 'razao_edf_pd': 'EDF / PD interna', 'razao_relativa': 'Razão relativa ao setor', 'edf_variacao_janela': 'EDF atual / início da janela',
          'pd_implicita_spread': 'PD implícita no spread', 'pd_implicita_inf': 'PD no spread, mínima', 'pd_implicita_sup': 'PD no spread, máxima', 'grau_implicito_spread': 'Grau no spread', 'n_papeis_spread': 'Papéis no spread', 'flags_spread': 'Flags do spread', 'pd_q_max_excluido': 'PD máxima excluída da mediana', 'pd_implicita_alfabeta': 'PD spread α,β (informativa)', 'escore_atual': 'Z″-EM atual', 'escore_anterior': 'Z″-EM anterior', 'sinais': 'Sinais', 'severidade': 'Severidade', 'motivos': 'Motivos', 'ead_total': 'EAD (R$)',
          'contexto_setor': 'EDF mediana do setor na janela', 'flag_mercado': 'Cotação'}
ORDEM_AL = ['severidade', 'sinais', 'razao_social', 'ead_total', 'flag_mercado', 'motivos', 'cnpj', 'casamento', 'setor', 'rating_interno', 'pd_interna_12m', 'rating_equivalente_interno', 'edf', 'rating_mercado', 'gap_notches',
            'gap_setor', 'gap_relativo', 'razao_edf_pd', 'razao_relativa', 'edf_variacao_janela', 'pd_implicita_spread', 'pd_implicita_inf', 'pd_implicita_sup', 'grau_implicito_spread', 'n_papeis_spread', 'flags_spread', 'pd_q_max_excluido', 'pd_implicita_alfabeta', 'escore_atual', 'escore_anterior', 'contexto_setor']
FMT_AL = {'PD interna': '{:.2%}', 'PD máxima excluída da mediana': '{:.3%}', 'PD no spread, mínima': '{:.2%}', 'PD no spread, máxima': '{:.2%}', 'PD spread α,β (informativa)': '{:.2%}', 'Papéis no spread': '{:.0f}', 'EDF': '{:.2%}', 'PD implícita no spread': '{:.2%}', 'Gap (notches)': '{:+.0f}', 'Mediana do gap': '{:+.1f}', 'Gap relativo': '{:+.1f}', 'EDF / PD interna': '{:.2f}x', 'Razão relativa ao setor': '{:.2f}x', 'EDF atual / início da janela': '{:.2f}x',
          'Z″-EM atual': '{:.2f}', 'Z″-EM anterior': '{:.2f}', 'EAD (R$)': '{:,.0f}', 'EDF mediana do setor na janela': '{:+.0%}'}

def _al_como_ler(par): st.markdown(al_metodo.markdown_app(par))   # texto em src/alertas/metodo.py, o mesmo do PDF

with tabs[12]:
    st.subheader('Sinais de alerta: a PD interna está adequada ao que o mercado mostra?')
    st.caption('Ferramenta de apoio para carteiras de crédito PJ, uma linha por tomador. O que você envia é processado em memória e não é gravado em disco.')
    if not datas: st.info('Sem rodada do KMV.')
    else:
        c_a, c_b, c_c = st.columns([1, 1, 2])
        c_a.download_button('Baixar layout (XLSX)', al_layout.template_xlsx(al_layout.parametros_df()), 'layout_sinais_de_alerta.xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', key='dl_layout_al',
                            help='Abas Tomadores (10 linhas de exemplo), Dicionario e Parametros')
        if c_b.button('Usar base simulada', key='al_usa_sim'): st.session_state.update(al_sim=True, al_envio=datetime.datetime.now().isoformat())
        up = c_c.file_uploader('Enviar o layout preenchido (XLSX)', type=['xlsx'], key='al_upload', on_change=lambda: st.session_state.update(al_sim=False, al_envio=datetime.datetime.now().isoformat()))
        dados = None if (st.session_state.get('al_sim') or up is None) else up.getvalue()
        if up is None and not st.session_state.get('al_sim'): st.info('Baixe o layout, preencha a aba Tomadores e envie o arquivo; ou use a base simulada para ver a ferramenta funcionando.')
        else:
            try: A_ = _al_calcula(dados, datas[-1], st.session_state.get('al_envio'))
            except ValueError as e: st.error(str(e).replace('$', '\\$')); A_ = None
            except Exception as e: st.error(f'Não foi possível avaliar os sinais ({type(e).__name__}: {e}).'); A_ = None
            if A_ is not None:
                R, par = A_['R'], A_['par']
                if A_['simulada']: st.warning('**BASE SIMULADA**: nenhum tomador é real. Mistura companhias reais da amostra do KMV (CNPJ exato, filiais e subsidiárias), empresas fictícias sem ações e tomadores sem CNPJ. PDs internas, ratings, datas e exposições são inventados, e alguns foram escolhidos para que cada sinal apareça. Os dados de mercado não são alterados.')
                for a in A_['avisos']: st.caption(a.replace('$', '\\$'))
                st.caption(f'Mercado da rodada de {datetime.datetime.strptime(A_["data"], "%Y-%m-%d"):%d/%m/%Y}.')
                n_cas = R.casamento.value_counts(); n_sev = R.severidade.value_counts()
                em_alerta = float(R[R.severidade.isin(['crítico', 'alto', 'moderado'])].ead_total.sum())
                cartoes([('Tomadores', str(len(R)), 'linhas avaliadas'), ('Casados (exato · raiz · grupo · nenhum)', ' · '.join(str(int(n_cas.get(k, 0))) for k in prov_pd.CASAMENTOS), 'cruzamento com o KMV pelo CNPJ'),
                         ('EAD em alerta', fmt.brl(em_alerta), 'crítico, alto e moderado: R$ ' + fmt.num(em_alerta))], 3)
                cartoes([(s.capitalize(), str(int(n_sev.get(s, 0))), 'tomadores') for s in ('crítico', 'alto', 'moderado', 'informativo')])
                rs0 = A_['resumo']
                cartoes([('Sem alerta (avaliados)', str(int(n_sev.get('sem alerta', 0))), 'com rating de mercado e sem sinal'),
                         ('Não avaliados pelo mercado', str(int(n_sev.get('não avaliado', 0))), 'sem rating de mercado; só S1 e S5 podem ser testados'),
                         ('Cobertura do mercado', fmt.pct(rs0['cobertura']), f'dos tomadores; {fmt.pct(rs0["cobertura_ead"])} da EAD')], 3)
                Q_ = R[R.flag_mercado != '']
                if len(Q_):
                    with st.expander(f'Preço defasado ou EDF congelada: {len(Q_)} tomador(es), com ou sem alerta'):
                        st.dataframe(Q_[['razao_social', 'severidade', 'flag_mercado', 'edf', 'ead_total']].rename(columns=ROT_AL).style.format(FMT_AL, decimal=',', thousands='.', na_rep='–'), hide_index=True, width='stretch')
                st.markdown('**Alertas** (ordenados por severidade e EAD)')
                f1, f2 = st.columns(2)
                sev_f = f1.multiselect('Severidade', list(al_sinais.SEVERIDADES), default=list(al_sinais.SEVERIDADES[:4]), key='al_sev')
                sin_f = f2.multiselect('Sinal (vazio mostra todos)', list(al_sinais.CODIGOS), format_func=lambda k: f'{k} {al_sinais.NOMES_SINAIS[k]}', key='al_sinal')
                V = R[R.severidade.isin(sev_f)]
                if sin_f: V = V[V.sinais.str.split(';').map(lambda x: bool(set(x) & set(sin_f))).astype(bool)]
                if not vazio(V, 'Nenhum alerta com a severidade e o sinal escolhidos.'):
                    V = V[ORDEM_AL].replace('', np.nan).rename(columns=ROT_AL)
                    st.dataframe(V.style.format(FMT_AL, decimal=',', thousands='.', na_rep='–'), hide_index=True, width='stretch', height=420,
                                 column_config={'Motivos': st.column_config.TextColumn('Motivos', width='large', help='Selecione a célula para ver o texto completo')})
                st.markdown('**Concordância entre o rating equivalente interno e o rating de mercado**')
                rs, C_, P_ = A_['resumo'], A_['C'], A_['P']
                if rs['tomadores'] == 0: st.info('Nenhum tomador tem rating de mercado.')
                else:
                    cartoes([('Na diagonal', fmt.pct(rs['diagonal']), 'mesmo rating'), ('A 2 notches ou mais', fmt.pct(rs['dois_ou_mais']), 'em qualquer direção'),
                             ('Assimetria', fmt.pct(rs['assimetria']), f'mercado pior {fmt.pct(rs["mercado_pior"])} menos mercado melhor {fmt.pct(rs["mercado_melhor"])}')], 3)
                    sem_ = rs.get('sem_rating', {}); k_ = len(C_.columns)
                    z_ = np.column_stack([P_.values.astype(float), np.full(len(C_.index), np.nan)])
                    cd_ = np.column_stack([C_.values, [int(sem_.get(g, 0)) for g in C_.index]])
                    tx_ = np.where(cd_ > 0, cd_.astype(int).astype(str), '')
                    fig = go.Figure(go.Heatmap(z=z_, x=list(C_.columns) + ['Sem rating'], y=list(C_.index), colorscale='Blues', zmin=0, zmax=1, text=tx_, texttemplate='%{text}',
                                               hovertemplate='interno %{y}, mercado %{x}<br>%{text} tomador(es)<extra></extra>', colorbar=dict(title='% da linha', tickformat='.0%')))
                    fig.add_shape(type='rect', x0=k_ - .5, x1=k_ + .5, y0=-.5, y1=len(C_.index) - .5, fillcolor='#E5E7EB', line_width=0, layer='below')
                    fig.add_vline(x=k_ - .5, line_width=1, line_color='#52606D')
                    fig.update_layout(xaxis=dict(title='Rating de mercado (EDF)', type='category'), yaxis=dict(title='Equivalente interno (PD do banco)', type='category', autorange='reversed'), height=420, margin=dict(t=20))
                    graf(fig)
                    st.caption(f'{rs["tomadores"]} de {rs["total"]} tomadores com rating de mercado ({fmt.pct(rs["cobertura"])} dos tomadores, {fmt.pct(rs["cobertura_ead"])} da EAD). As medidas de concordância usam só esses tomadores. '
                               'A coluna Sem rating mostra, por rating interno, os que não puderam ser comparados com o mercado, e a ausência de alerta neles não indica concordância. Os números são contagens; a cor é a fração da linha.')
                with st.expander('Como ler os sinais'): _al_como_ler(par)
                d_x, d_p = st.columns(2)
                if A_['xlsx'] is not None: d_x.download_button('Baixar o resultado (XLSX)', A_['xlsx'], f'sinais_de_alerta_{A_["data"]}.xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', key='dl_al_res')
                else: d_x.warning(f'Planilha de resultado indisponível ({A_["erro_xlsx"]}).')
                if A_['pdf'] is not None: d_p.download_button('Baixar relatório (PDF)', A_['pdf'], f'sinais_de_alerta_{A_["data"]}_{A_["gerado"]:%Y%m%d-%H%M}.pdf', 'application/pdf', key='dl_al_pdf')
                else: d_p.warning(f'Relatório PDF indisponível ({A_["erro_pdf"]}).')
