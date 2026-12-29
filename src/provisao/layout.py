"""Layout da carteira corporate para o cálculo de provisão: colunas, tipos, obrigatoriedade, validação com mensagens claras e template XLSX.
Convenções: taxas, PDs, CCF, LGD e proporções em fração (0,14 = 14%); datas AAAA-MM-DD ou data do Excel; valores em R$."""
import io, os, re
import numpy as np, pandas as pd
import cnpj

MODALIDADES = ('capital_de_giro', 'financiamento', 'cce_adiantamento', 'desconto_recebiveis', 'conta_garantida', 'cartao_corporativo', 'garantia_prestada', 'outra')
AMORTIZACOES = ('bullet', 'price', 'sac')
GARANTIAS = ('sem_garantia', 'aval_fianca', 'recebiveis', 'veiculos_equipamentos', 'imoveis', 'financeira', 'outro')
CARTEIRAS = ('C1', 'C2', 'C3', 'C4', 'C5')
ESTAGIOS = (1, 2, 3)
GRAUS = tuple(pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'escala_mestra.csv')).grau)     # ratings da escala mestra

# (nome, tipo, obrigatória, descrição, domínio ou unidade)
COLUNAS = [
    ('id_operacao', 'texto', True, 'Identificador único da operação', 'sem repetição'),
    ('cnpj', 'texto', True, 'CNPJ do tomador (pontuação é ignorada); a coluna é obrigatória, o valor pode ficar vazio (gera aviso: sem identificação do tomador)', '14 dígitos ou vazio'),
    ('razao_social', 'texto', False, 'Razão social do tomador', ''),
    ('setor', 'texto', False, 'Setor do tomador (usado na PD de empresas sem ações: mediana da EDF do setor × rating)', 'mesmos nomes de setor da CVM/KMV'),
    ('modalidade', 'texto', True, 'Modalidade da operação', ' | '.join(MODALIDADES)),
    ('data_contratacao', 'data', True, 'Data de contratação', 'AAAA-MM-DD'),
    ('data_vencimento', 'data', True, 'Data de vencimento final', 'AAAA-MM-DD, posterior à contratação'),
    ('tipo_amortizacao', 'texto', True, 'Forma de amortização do saldo devedor atual até o vencimento', ' | '.join(AMORTIZACOES)),
    ('saldo_devedor', 'número', True, 'Saldo devedor na data-base (R$)', '> 0'),
    ('taxa_efetiva_aa', 'número', True, 'Taxa efetiva da operação, a.a. (desconta o fluxo e remunera o saldo)', 'fração; -0,10 a 1,00'),
    ('limite_nao_utilizado', 'número', False, 'Limite contratado ainda não utilizado (R$)', '>= 0; padrão 0'),
    ('ccf', 'número', False, 'Fator de conversão do limite não utilizado', '0 a 1; padrão: parâmetro ccf.padrao'),
    ('lgd', 'número', False, 'Perda dado o default da operação', '0 a 1; padrão: pelo tipo_garantia (parâmetros lgd.*)'),
    ('tipo_garantia', 'texto', False, 'Tipo da garantia principal', ' | '.join(GARANTIAS) + '; padrão sem_garantia'),
    ('valor_garantia', 'número', False, 'Valor da garantia (R$); sem LGD informada, pondera a LGD da garantia e a de sem_garantia pela cobertura', '>= 0'),
    ('dias_atraso', 'número', False, 'Dias de atraso na data-base', 'inteiro >= 0; padrão 0'),
    ('reestruturado_dificuldade_financeira', 'booleano', False, 'Reestruturação por dificuldade financeira do tomador: estágio 3, ativo com problema de recuperação de crédito', 'sim/não, 1/0; padrão não'),
    ('renegociado_comercial', 'booleano', False, 'Renegociação comercial, sem dificuldade financeira: não muda o estágio por si só', 'sim/não, 1/0; padrão não'),
    ('falencia', 'booleano', False, 'Falência decretada do devedor (Res. BCB 352, art. 77): provisão de 100%; a situação FALIDA no cadastro da CVM também é usada', 'sim/não, 1/0; padrão não'),
    ('carteira_bcb', 'texto', False, 'Carteira da Res. BCB 352/2023 (define o piso do estágio 3)', ' | '.join(CARTEIRAS) + '; padrão: parâmetro carteira.padrao'),
    ('pd_interna_12m', 'número', False, 'PD de 12 meses do modelo interno do banco', 'fração, (0, 1]'),
    ('rating_interno', 'texto', False, f'Rating interno; se for {GRAUS[0]}..{GRAUS[-1]} (escala mestra do KMV), entra no fallback de PD', 'texto livre'),
    ('pd_originacao', 'número', False, 'PD de 12 meses na originação; usada quando o histórico do KMV não cobre a data de contratação', 'fração, (0, 1]'),
    ('estagio_atual', 'inteiro', False, 'Estágio hoje contabilizado no banco (só para comparação)', '1, 2 ou 3'),
]
NOMES = [c[0] for c in COLUNAS]
OBRIGATORIAS = [c[0] for c in COLUNAS if c[2]]
_SIM = {'sim', 's', 'true', '1', 'verdadeiro', 'x', 'yes', 'y'}; _NAO = {'nao', 'não', 'n', 'false', '0', 'falso', '', 'no'}

def _lista(l, n=6):
    return ', '.join(str(x) for x in l[:n]) + (f' … (+{len(l) - n})' if len(l) > n else '')

def valida(df, data_base=None):
    """Confere o layout. Devolve (operações tipadas, avisos) ou levanta ValueError com TODOS os problemas (linhas = linhas da planilha, cabeçalho na 1)."""
    if df is None or len(df) == 0: raise ValueError('layout: a aba Operacoes está vazia')
    df = df.copy(); df.columns = [str(c).strip().lower() for c in df.columns]
    falta = [c for c in OBRIGATORIAS if c not in df.columns]
    if falta: raise ValueError(f'layout: faltam colunas obrigatórias: {_lista(falta, 20)}. Use o template (botão "Baixar layout").')
    for c in NOMES:
        if c not in df.columns: df[c] = np.nan
    sim = df['simulada'].astype(str).str.lower().isin(_SIM).values if 'simulada' in df.columns else None      # coluna de procedência (base simulada)
    desconhecidas = [c for c in df.columns if c not in NOMES and c != 'simulada']
    avisos = [f'colunas ignoradas (fora do layout): {_lista(desconhecidas)}'] if desconhecidas else []
    if 'renegociado' in desconhecidas: avisos.append('a coluna renegociado foi descontinuada e NÃO foi considerada: use reestruturado_dificuldade_financeira e renegociado_comercial')
    df = df[NOMES].reset_index(drop=True); E = []
    lin = lambda m: _lista([int(i) + 2 for i in np.flatnonzero(np.asarray(m))])
    if sim is not None: df['simulada'] = sim
    def erro(msg, m):
        m = np.asarray(m, dtype=bool)
        if m.any(): E.append(f'{msg}: linha(s) {lin(m)}')
    vazio = lambda s: s.isna() | (s.astype(str).str.strip() == '')
    for c, _, ob, _, _ in COLUNAS:
        if ob and c != 'cnpj': erro(f'{c} em branco', vazio(df[c]))
    df['id_operacao'] = df.id_operacao.astype(str).str.strip(); erro('id_operacao repetido', df.id_operacao.duplicated(keep=False) & ~vazio(df.id_operacao))
    branco = vazio(df.cnpj); d = df.cnpj.astype(str).str.replace(r'\.0$', '', regex=True).str.upper().str.replace(r'[^A-Z0-9]', '', regex=True).where(~branco, '')
    erro('cnpj não tem 14 dígitos', ~branco & ~d.map(cnpj.valido))
    df['cnpj'] = d.where(d.str.strip('0') != '', '')
    for c in ('razao_social', 'setor'): df[c] = df[c].where(~vazio(df[c]), '').astype(str).str.strip()
    def dominio(c, valores, padrao=None):
        v = df[c].astype(str).str.strip().str.lower().where(~vazio(df[c]), '')
        if padrao is None: erro(f'{c} fora de {{{", ".join(valores)}}}', (~v.isin(valores)) & (v != ''))
        else: erro(f'{c} fora de {{{", ".join(valores)}}}', ~v.isin(valores) & (v != '')); v = v.where(v != '', padrao)
        df[c] = v
    dominio('modalidade', MODALIDADES); dominio('tipo_amortizacao', AMORTIZACOES); dominio('tipo_garantia', GARANTIAS, 'sem_garantia')
    cb = df.carteira_bcb.astype(str).str.strip().str.upper().where(~vazio(df.carteira_bcb), ''); erro(f'carteira_bcb fora de {CARTEIRAS}', ~cb.isin(CARTEIRAS) & (cb != '')); df['carteira_bcb'] = cb
    for c in ('data_contratacao', 'data_vencimento'):
        d = pd.to_datetime(df[c], errors='coerce'); erro(f'{c} inválida (use AAAA-MM-DD)', d.isna() & ~vazio(df[c])); df[c] = d
    erro('data_vencimento não é posterior à data_contratacao', (df.data_vencimento <= df.data_contratacao).fillna(False))
    if data_base is not None: erro('data_contratacao posterior à data-base', (df.data_contratacao > pd.Timestamp(data_base)).fillna(False))
    num = lambda c: pd.to_numeric(df[c].astype(str).str.replace(',', '.', regex=False).where(~vazio(df[c]), np.nan), errors='coerce')
    for c, tp, *_ in COLUNAS:
        if tp in ('número', 'inteiro'):
            n = num(c); erro(f'{c} não numérico', n.isna() & ~vazio(df[c])); df[c] = n
    erro('saldo_devedor deve ser > 0', ~(df.saldo_devedor > 0) & df.saldo_devedor.notna())
    erro('taxa_efetiva_aa fora de [-0,10; 1,00] (informe fração: 0,14 = 14% a.a.)', ~df.taxa_efetiva_aa.between(-0.10, 1.0) & df.taxa_efetiva_aa.notna())
    for c in ('limite_nao_utilizado', 'valor_garantia'): erro(f'{c} negativo', df[c] < 0)
    for c in ('ccf', 'lgd'): erro(f'{c} fora de [0, 1]', ~df[c].between(0, 1) & df[c].notna())
    for c in ('pd_interna_12m', 'pd_originacao'): erro(f'{c} fora de (0, 1] (informe fração: 0,02 = 2%)', ~((df[c] > 0) & (df[c] <= 1)) & df[c].notna())
    df['dias_atraso'] = df.dias_atraso.fillna(0); erro('dias_atraso negativo ou não inteiro', (df.dias_atraso < 0) | (df.dias_atraso != df.dias_atraso.round()))
    df['limite_nao_utilizado'] = df.limite_nao_utilizado.fillna(0.0)
    erro('estagio_atual fora de {1, 2, 3}', ~df.estagio_atual.isin(ESTAGIOS) & df.estagio_atual.notna())
    for c in ('reestruturado_dificuldade_financeira', 'renegociado_comercial', 'falencia'):
        r = df[c].astype(str).str.strip().str.lower().str.replace(r'\.0$', '', regex=True).where(df[c].notna(), ''); erro(f'{c} deve ser sim/não (ou 1/0)', ~r.isin(_SIM | _NAO)); df[c] = r.isin(_SIM)
    ri = df.rating_interno.astype(str).str.strip().str.upper().where(~vazio(df.rating_interno), ''); df['rating_interno'] = ri
    if E: raise ValueError('layout inválido:\n- ' + '\n- '.join(E))
    df['dias_atraso'] = df.dias_atraso.astype(int)
    sem = (df.cnpj == '').values
    if sem.any(): avisos.append(f'{int(sem.sum())} operação(ões) sem identificação do tomador (cnpj vazio), linha(s) {lin(sem)}: sem cruzamento com o KMV; recebem só a PD interna ou a PD de último recurso')
    return df, avisos

def template_xlsx(params_df, exemplos=None):
    """Bytes do XLSX-template: Operacoes (10 linhas de exemplo), Dicionario e Parametros (referência dos parâmetros em vigor)."""
    D = pd.DataFrame(COLUNAS, columns=['coluna', 'tipo', 'obrigatoria', 'descricao', 'dominio_ou_unidade']); D['obrigatoria'] = D.obrigatoria.map({True: 'sim', False: 'não'})
    ex = exemplos if exemplos is not None else exemplo_linhas()
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine='openpyxl') as xw:
        ex.to_excel(xw, sheet_name='Operacoes', index=False); D.to_excel(xw, sheet_name='Dicionario', index=False); params_df.to_excel(xw, sheet_name='Parametros', index=False)
        for ws, larg in ((xw.sheets['Operacoes'], 18), (xw.sheets['Dicionario'], 30), (xw.sheets['Parametros'], 22)):
            for col in ws.columns: ws.column_dimensions[col[0].column_letter].width = larg
            ws.freeze_panes = 'A2'
        xw.sheets['Dicionario'].column_dimensions['D'].width = 90; xw.sheets['Dicionario'].column_dimensions['E'].width = 60
    return bio.getvalue()

def exemplo_linhas():
    """10 operações FICTÍCIAS (CNPJs de exemplo, não correspondem a empresas) cobrindo os três tipos de amortização e os casos de estágio."""
    L = [('EX001', '11.111.111/0001-11', 'Empresa Exemplo Alfa S.A.', 'Energia Elétrica', 'capital_de_giro', '2025-03-10', '2028-03-10', 'bullet', 5_000_000, 0.145, 0, None, None, 'sem_garantia', None, 0, 'não', 'não', 'não', 'C3', 0.020, 'G4', 0.015, 1),
         ('EX002', '11.111.111/0001-11', 'Empresa Exemplo Alfa S.A.', 'Energia Elétrica', 'financiamento', '2024-06-20', '2031-06-20', 'sac', 12_000_000, 0.130, 0, None, 0.30, 'imoveis', 20_000_000, 0, 'não', 'não', 'não', 'C2', 0.020, 'G4', 0.015, 1),
         ('EX003', '22.222.222/0001-22', 'Empresa Exemplo Beta Ltda.', 'Comércio (Atacado e Varejo)', 'capital_de_giro', '2025-08-01', '2027-08-01', 'price', 3_000_000, 0.180, 500_000, 0.5, None, 'recebiveis', 1_500_000, 0, 'não', 'não', 'não', 'C3', 0.050, 'G6', 0.050, 1),
         ('EX004', '22.222.222/0001-22', 'Empresa Exemplo Beta Ltda.', 'Comércio (Atacado e Varejo)', 'conta_garantida', '2025-11-01', '2026-12-31', 'bullet', 800_000, 0.220, 200_000, None, None, 'aval_fianca', None, 35, 'não', 'não', 'não', 'C4', 0.050, 'G6', 0.050, 2),
         ('EX005', '33.333.333/0001-33', 'Empresa Exemplo Gama S.A.', 'Construção Civil', 'financiamento', '2023-02-15', '2029-02-15', 'price', 20_000_000, 0.120, 0, None, None, 'imoveis', 35_000_000, 0, 'não', 'sim', 'não', 'C2', 0.040, 'G5', 0.020, 2),
         ('EX006', '33.333.333/0001-33', 'Empresa Exemplo Gama S.A.', 'Construção Civil', 'capital_de_giro', '2024-09-05', '2027-09-05', 'bullet', 4_000_000, 0.160, 0, None, None, 'sem_garantia', None, 95, 'não', 'não', 'não', 'C4', 0.040, 'G5', 0.020, 3),
         ('EX007', '44.444.444/0001-44', 'Empresa Exemplo Delta S.A.', 'Metalurgia e Siderurgia', 'cce_adiantamento', '2026-01-10', '2027-01-10', 'bullet', 6_500_000, 0.110, 0, None, None, 'sem_garantia', None, 0, 'não', 'não', 'não', 'C3', None, None, None, 1),
         ('EX008', '55.555.555/0001-55', 'Empresa Exemplo Épsilon Ltda.', '', 'desconto_recebiveis', '2026-06-01', '2027-06-01', 'bullet', 1_200_000, 0.200, 0, None, None, 'recebiveis', 1_400_000, 0, 'não', 'não', 'não', None, None, None, None, None),
         ('EX009', '66.666.666/0001-66', 'Empresa Exemplo Zeta S.A.', 'Agricultura (Açúcar, Álcool e Cana)', 'financiamento', '2022-04-01', '2032-04-01', 'sac', 30_000_000, 0.095, 2_000_000, 0.5, None, 'veiculos_equipamentos', 25_000_000, 10, 'não', 'não', 'não', 'C1', 0.015, 'G4', 0.012, 1),
         ('EX010', '77.777.777/0001-77', 'Empresa Exemplo Eta S.A.', 'Têxtil e Vestuário', 'capital_de_giro', '2024-12-01', '2027-12-01', 'price', 2_500_000, 0.210, 0, None, 0.65, 'sem_garantia', None, 130, 'sim', 'não', 'não', 'C5', 0.300, 'G7', 0.200, 3)]
    return pd.DataFrame(L, columns=NOMES)
