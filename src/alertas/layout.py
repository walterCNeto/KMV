"""Layout da carteira de sinais de alerta (uma linha por tomador), parâmetros, validação e template XLSX. Mesmo formato de provisao/layout.py.
Convenções: PDs em fração (0,02 = 2%); datas AAAA-MM-DD ou data do Excel; valores em R$."""
import io, os
import numpy as np, pandas as pd
import cnpj
from provisao import layout as prov

# (nome, tipo, obrigatória, descrição, domínio ou unidade)
COLUNAS = [
    ('cnpj', 'texto', True, 'CNPJ do tomador (pontuação é ignorada); a coluna é obrigatória, o valor pode ficar vazio (gera aviso, sem identificação do tomador)', '14 dígitos ou vazio, sem repetição'),
    ('rating_interno', 'texto', True, 'Rating interno do banco, na escala do banco', 'texto livre'),
    ('pd_interna_12m', 'número', True, 'PD de 12 meses do modelo interno', 'fração, (0, 1]'),
    ('ead_total', 'número', True, 'Exposição total no tomador (R$)', '>= 0'),
    ('razao_social', 'texto', False, 'Razão social do tomador', ''),
    ('grupo_economico', 'texto', False, 'Grupo econômico do tomador', 'texto livre'),
    ('setor', 'texto', False, 'Setor do tomador; vazio usa o setor da companhia casada no KMV', 'mesmos nomes de setor da CVM/KMV'),
    ('data_ultima_revisao_rating', 'data', False, 'Data da última revisão do rating interno', 'AAAA-MM-DD, até a data-base'),
    ('rating_interno_anterior', 'texto', False, 'Rating interno antes da última revisão', 'texto livre'),
    ('pd_interna_anterior', 'número', False, 'PD de 12 meses antes da última revisão', 'fração, (0, 1]'),
    ('dias_atraso_max', 'inteiro', False, 'Maior atraso do tomador na data-base, em dias', 'inteiro >= 0'),
    ('em_default_interno', 'booleano', False, 'Tomador já classificado em default pelo banco', 'sim/não, 1/0; padrão não'),
]
NOMES = [c[0] for c in COLUNAS]
OBRIGATORIAS = [c[0] for c in COLUNAS if c[2]]
ARQ_PARAMS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'parametros_alertas.csv')
_INTEIROS = ('notches_divergencia', 'persistencia_meses', 'janela_deterioracao_meses', 'meses_sem_revisao', 'folga_spread_notches', 'queda_escore_faixas', 'notches_inversa')
_REAIS = ('razao_edf', 'alta_edf_pp', 'razao_divergencia')

def parametros_df(): return pd.read_csv(ARQ_PARAMS, dtype=str)

def carrega_params(df=None):
    """dict parametro -> valor tipado, a partir do CSV padrão ou de uma tabela (aba Parametros enviada)."""
    df = parametros_df() if df is None else df
    if not {'parametro', 'valor'} <= set(df.columns): raise ValueError('parâmetros sem as colunas parametro e valor')
    v = {str(r.parametro).strip(): str(r.valor).strip() for r in df.itertuples()}
    falta = [k for k in (*_INTEIROS, *_REAIS, 'criterios_spread') if k not in v]
    if falta: raise ValueError(f'parâmetros ausentes ({", ".join(falta)})')
    P = {k: float(v[k].replace(',', '.')) for k in (*_INTEIROS, *_REAIS)}
    ruim = [k for k, x in P.items() if not np.isfinite(x) or x < 0] + [k for k in _INTEIROS if P[k] != round(P[k])]
    ruim += [k for k in ('persistencia_meses', 'janela_deterioracao_meses') if P[k] < 1]
    ruim += ['razao_divergencia'] if P['razao_divergencia'] <= 1 else []
    if ruim: raise ValueError(f'parâmetros inválidos ({", ".join(sorted(set(ruim)))})')
    for k in _INTEIROS: P[k] = int(P[k])
    P['criterios_spread'] = tuple(x.strip().replace('.0', '') for x in v['criterios_spread'].split(',') if x.strip())
    return P

def valida(df, data_base=None):
    """Confere o layout. Devolve (tomadores tipados, avisos) ou levanta ValueError com TODOS os problemas (linhas = linhas da planilha, cabeçalho na 1)."""
    if df is None or len(df) == 0: raise ValueError('layout, a aba Tomadores está vazia')
    df = df.copy(); df.columns = [str(c).strip().lower() for c in df.columns]
    falta = [c for c in OBRIGATORIAS if c not in df.columns]
    if falta: raise ValueError(f'layout, faltam colunas obrigatórias ({", ".join(falta)}). Use o template (botão "Baixar layout").')
    extras = [c for c in df.columns if c not in NOMES and c != 'simulada']
    avisos = [f'Colunas ignoradas por estarem fora do layout ({prov._lista(extras)}).'] if extras else []
    for c in NOMES:
        if c not in df.columns: df[c] = np.nan
    df = df[NOMES].reset_index(drop=True); E = []
    lin = lambda m: prov._lista([int(i) + 2 for i in np.flatnonzero(np.asarray(m))])
    def erro(msg, m):
        m = np.asarray(m, dtype=bool)
        if m.any(): E.append(f'{msg}, linha(s) {lin(m)}')
    vazio = lambda s: s.isna() | (s.astype(str).str.strip() == '')
    for c, _, ob, _, _ in COLUNAS:
        if ob and c != 'cnpj': erro(f'{c} em branco', vazio(df[c]))
    branco = vazio(df.cnpj); d = df.cnpj.astype(str).str.replace(r'\.0$', '', regex=True).str.upper().str.replace(r'[^A-Z0-9]', '', regex=True).where(~branco, '')
    erro('cnpj não tem 14 dígitos', ~branco & ~d.map(cnpj.valido))
    df['cnpj'] = d.where(d.str.strip('0') != '', '')
    erro('cnpj repetido (o layout tem uma linha por tomador)', (df.cnpj != '') & df.cnpj.duplicated(keep=False))
    for c in ('razao_social', 'setor', 'grupo_economico', 'rating_interno', 'rating_interno_anterior'):
        df[c] = df[c].where(~vazio(df[c]), '').astype(str).str.strip()
    dt = pd.to_datetime(df.data_ultima_revisao_rating, errors='coerce')
    erro('data_ultima_revisao_rating inválida (use AAAA-MM-DD)', dt.isna() & ~vazio(df.data_ultima_revisao_rating)); df['data_ultima_revisao_rating'] = dt
    if data_base is not None: erro('data_ultima_revisao_rating posterior à data-base', (dt > pd.Timestamp(data_base)).fillna(False))
    for c, tp, *_ in COLUNAS:
        if tp in ('número', 'inteiro'):
            n = pd.to_numeric(df[c].astype(str).str.replace(',', '.', regex=False).where(~vazio(df[c]), np.nan), errors='coerce')
            erro(f'{c} não numérico', n.isna() & ~vazio(df[c])); df[c] = n.astype(float)
    for c in ('pd_interna_12m', 'pd_interna_anterior'): erro(f'{c} fora de (0, 1] (informe fração, 0,02 = 2%)', ~((df[c] > 0) & (df[c] <= 1)) & df[c].notna())
    erro('ead_total negativo ou infinito', (df.ead_total < 0) | np.isinf(df.ead_total))
    a = df.dias_atraso_max; erro('dias_atraso_max negativo ou não inteiro', a.notna() & ((a < 0) | (a != a.round())))
    r = df.em_default_interno.astype(str).str.strip().str.lower().str.replace(r'\.0$', '', regex=True).where(df.em_default_interno.notna(), '')
    erro('em_default_interno deve ser sim/não (ou 1/0)', ~r.isin(prov._SIM | prov._NAO)); df['em_default_interno'] = r.isin(prov._SIM)
    if E: raise ValueError('layout inválido\n- ' + '\n- '.join(E))
    sem = (df.cnpj == '').values
    if sem.any(): avisos.append(f'{int(sem.sum())} tomador(es) sem CNPJ, linha(s) {lin(sem)}, ficam sem cruzamento com o mercado.')
    return df, avisos

def template_xlsx(params_df, exemplos=None):
    """Bytes do XLSX-template com as abas Tomadores (10 linhas de exemplo), Dicionario e Parametros."""
    D = pd.DataFrame(COLUNAS, columns=['coluna', 'tipo', 'obrigatoria', 'descricao', 'dominio_ou_unidade']); D['obrigatoria'] = D.obrigatoria.map({True: 'sim', False: 'não'})
    ex = exemplos if exemplos is not None else exemplo_linhas()
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine='xlsxwriter', engine_kwargs=dict(options=dict(in_memory=True))) as xw:
        for nome, T, larg in (('Tomadores', ex, 22), ('Dicionario', D, 30), ('Parametros', params_df, 26)):
            T.to_excel(xw, sheet_name=nome, index=False); ws = xw.sheets[nome]; ws.set_column(0, len(T.columns) - 1, larg); ws.freeze_panes(1, 0)
        xw.sheets['Dicionario'].set_column(3, 3, 90); xw.sheets['Dicionario'].set_column(4, 4, 45)
    return bio.getvalue()

def exemplo_linhas():
    """10 tomadores FICTÍCIOS (CNPJs de exemplo, não correspondem a empresas)."""
    L = [('11.111.111/0001-11', 'A2', 0.004, 17_000_000, 'Empresa Exemplo Alfa S.A.', 'Grupo Alfa', 'Energia Elétrica', '2026-09-15', 'A2', 0.004, 0, 'não'),
         ('22.222.222/0001-22', 'B3', 0.050, 3_800_000, 'Empresa Exemplo Beta Ltda.', '', 'Comércio (Atacado e Varejo)', '2026-02-10', 'B2', 0.030, 35, 'não'),
         ('33.333.333/0001-33', 'B1', 0.020, 24_000_000, 'Empresa Exemplo Gama S.A.', 'Grupo Gama', 'Construção Civil, Mat. Constr. e Decoração', '2025-11-20', 'B1', 0.020, 0, 'não'),
         ('44.444.444/0001-44', 'A3', 0.008, 6_500_000, 'Empresa Exemplo Delta S.A.', '', 'Metalurgia e Siderurgia', '2026-10-01', 'A2', 0.005, 0, 'não'),
         ('55.555.555/0001-55', 'C1', 0.090, 1_200_000, 'Empresa Exemplo Épsilon Ltda.', '', '', None, '', None, 10, 'não'),
         ('66.666.666/0001-66', 'A1', 0.001, 32_000_000, 'Empresa Exemplo Zeta S.A.', 'Grupo Zeta', 'Agricultura (Açúcar, Álcool e Cana)', '2026-07-05', 'A1', 0.001, 0, 'não'),
         ('77.777.777/0001-77', 'D', 1.0, 2_500_000, 'Empresa Exemplo Eta S.A.', '', 'Têxtil e Vestuário', '2026-11-12', 'C2', 0.200, 130, 'sim'),
         ('88.888.888/0001-88', 'B2', 0.030, 9_000_000, 'Empresa Exemplo Teta S.A.', '', 'Alimentos', '2026-04-30', 'B2', 0.030, 0, 'não'),
         ('99.999.999/0001-99', 'A2', 0.004, 4_200_000, 'Empresa Exemplo Iota S.A.', 'Grupo Alfa', 'Serviços Transporte e Logística', '2026-08-18', 'A3', 0.008, 0, 'não'),
         ('', 'B1', 0.020, 800_000, 'Tomador de Exemplo sem CNPJ', '', '', None, '', None, None, 'não')]
    return pd.DataFrame(L, columns=NOMES)
