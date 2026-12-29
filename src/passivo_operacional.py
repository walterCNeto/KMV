"""Ponto de default da EDF v2: PC + 0,5·PNC sem os passivos operacionais, lidos do BPP dos zips de DFP/ITR da CVM.
Passivos operacionais: 2.01.01 (obrigações sociais e trabalhistas), 2.01.02 (fornecedores), 2.01.03 (obrigações fiscais) e, em 'Outros' (2.01.05.02 e 2.02.02.02), as linhas de fornecedores,
trabalhistas, fiscais e adiantamentos de clientes. Linhas de fornecedores com reverse factoring (risco sacado, forfait, confirming, convênio, cessão de crédito, FIDC, acordos de financiamento)
ficam no ponto de default (dívida financeira), assim como tributos diferidos e provisões.
A parte comercial (COM_PC, COM_PNC: fornecedores e adiantamentos de clientes) é o que a variante v2b retira; as obrigações fiscais e trabalhistas (créditos privilegiados) ficam."""
import numpy as np, pandas as pd
import balancos

CHAVE = ['cnpj', 'doc', 'dt_refer', 'versao', 'tipo']
RE_FINANCEIRO = (r'sacado|convenio|convenia|forfait|confirming|factoring|cessao de credito|cessao com credito|fornecedor\w* - antecipac'
                 r'|acordos? de financiamento|fornecedor.*\bfidc\b')
REGRA = 2            # versão da classificação: os caches raw/escores/*_oper.parquet de outra regra são refeitos
RE_OPERACIONAL = (r'fornecedor|trabalhist|salari|encargos sociais|obrigac\w+ sociais|adiantamento\w* (?:de |a |- )?clientes?|antecipac\w+ (?:de )?clientes?|clientes? - adiantamento'
                  r'|\bimpostos?\b|tributos?\b|tributari|\bfisca(?:l|is)\b|\bpis\b|cofins|\bicms\b|\brefis\b|parcelamento de tribut')
RE_FORA = r'diferid|14\.182|provis|arrendament|emprestimo|financiamento'      # linhas que citam um termo operacional mas não são passivo operacional corrente
RE_COMERCIAL = r'fornecedor|empreiteir|client'
RE_PRIVILEGIADO = r'trabalhist|salari|encargos|sociais|\bimpostos?\b|tributos?\b|tributari|\bfisca(?:l|is)\b|\bpis\b|cofins|\bicms\b|\brefis\b'      # linha que cita os dois fica como privilegiada
DP_MIN = 0.01        # piso do ponto de default operacional, em fração do atual (evita DP nulo em quem só tem passivo operacional)

def classifica(cd, ds):
    """'financeiro' (fica no DP), 'operacional' ou '' para as linhas de 5º nível; as de 3º nível 2.01.01 a 2.01.03 são operacionais por inteiro. Séries alinhadas."""
    fin = ds.str.contains(RE_FINANCEIRO, regex=True); outros = cd.str.match(r'^(?:2\.01\.05\.02|2\.02\.02\.02)\.\d\d$')
    op = cd.isin(['2.01.01', '2.01.02', '2.01.03']) | (outros & ds.str.contains(RE_OPERACIONAL, regex=True) & ~ds.str.contains(RE_FORA, regex=True) & ~fin)
    sac = cd.str.match(r'^2\.01\.02(?:\.\d\d){1,2}$') & fin
    return np.where(op, 'operacional', np.where(sac, 'financeiro', ''))

def soma_operacional(L):
    """L: cnpj, dt_refer, versao, tipo, cd, ds (normalizada), valor. Por balanço: OP_PC, OP_PNC (já sem o risco sacado de 2.01.02), SACADO e, dentro deles, a parte comercial COM_PC e COM_PNC."""
    k = ['cnpj', 'dt_refer', 'versao', 'tipo']; L = L.assign(c=classifica(L.cd, L.ds)); L = L[L.c != '']
    fin = L.c == 'financeiro'; pais = pd.MultiIndex.from_frame(L.loc[fin, k + ['cd']])      # linha de 5º nível cujo pai já é financeiro não soma de novo
    L = L[~(fin & pd.MultiIndex.from_frame(L[k].assign(cd=L.cd.str[:-3])).isin(pais))].copy()
    L['g'] = np.where(L.c == 'financeiro', 'SACADO', np.where(L.cd.str.startswith('2.01'), 'OP_PC', 'OP_PNC'))
    com = (L.c == 'operacional') & ((L.cd == '2.01.02') | (L.cd.str.match(r'^2\.0[12]\.0[25]\.02\.\d\d$') & L.ds.str.contains(RE_COMERCIAL, regex=True) & ~L.ds.str.contains(RE_PRIVILEGIADO, regex=True)))
    L = pd.concat([L, L[com].assign(g='COM_' + L[com].g.str[3:])])
    W = L.pivot_table(index=k, columns='g', values='valor', aggfunc='sum').reindex(columns=['OP_PC', 'OP_PNC', 'SACADO', 'COM_PC', 'COM_PNC']).fillna(0.0).reset_index()
    W['OP_PC'] -= W.SACADO; W['COM_PC'] -= W.SACADO; return W

def le_zip(z, doc, ano):
    """Passivos operacionais por balanço de um zip anual de DFP ou ITR (zipfile aberto): cnpj, dt_refer, versao, tipo, OP_PC, OP_PNC, SACADO, COM_PC, COM_PNC, doc."""
    S = []
    for tipo in ('con', 'ind'):
        x = pd.read_csv(z.open(f'{doc}_cia_aberta_BPP_{tipo}_{ano}.csv'), sep=';', encoding='latin1', dtype=str, usecols=['CNPJ_CIA', 'DT_REFER', 'VERSAO', 'ESCALA_MOEDA', 'ORDEM_EXERC', 'CD_CONTA', 'DS_CONTA', 'VL_CONTA'])
        x = x[(x.ORDEM_EXERC == 'ÚLTIMO') & x.CD_CONTA.str.match(r'^2\.0[12]\.')]
        m = {d: balancos.norm(d) for d in x.DS_CONTA.unique()}
        L = pd.DataFrame(dict(cnpj=x.CNPJ_CIA, dt_refer=pd.to_datetime(x.DT_REFER), versao=x.VERSAO.astype(int), tipo=tipo, cd=x.CD_CONTA, ds=x.DS_CONTA.map(m).fillna(''), valor=x.VL_CONTA.astype(float) * x.ESCALA_MOEDA.map({'MIL': 1e3, 'UNIDADE': 1.0})))
        S.append(soma_operacional(L).assign(doc=doc.upper()))
    return pd.concat(S, ignore_index=True)

def limita(X):
    """OP_PC e COM_PC em [0; PC], OP_PNC e COM_PNC em [0; PNC] (as colunas presentes); NaN onde o documento não tem o detalhe."""
    X = X.copy()
    for a, b in (('OP_PC', 'PC'), ('OP_PNC', 'PNC'), ('COM_PC', 'PC'), ('COM_PNC', 'PNC')):
        if a in X: X[a] = np.minimum(X[a].clip(lower=0), X[b].fillna(0).clip(lower=0))
    return X

def junta(B, W):
    """Balanços com OP_PC, OP_PNC e SACADO (documento, versão e tipo idênticos), limitados a [0, PC] e [0, PNC]; `tem_oper` = False onde o documento não tem o detalhe (o DP fica o atual)."""
    X = limita(B.merge(W, on=CHAVE, how='left')); X['tem_oper'] = X.OP_PC.notna(); c = [k for k in ('OP_PC', 'OP_PNC', 'COM_PC', 'COM_PNC') if k in X]; X[c] = X[c].fillna(0.0); return X

def dp_atual(b): return (b.PC if pd.notna(b.PC) else 0.0) + 0.5 * (b.PNC if pd.notna(b.PNC) else 0.0)
def dp_oper(b):
    """DP operacional; balanço sem as colunas de passivo operacional (ou sem o detalhe): o atual."""
    a = dp_atual(b); f = lambda k: float(b[k]) if k in b.index and pd.notna(b[k]) else 0.0
    return max(a - f('OP_PC') - 0.5 * f('OP_PNC'), DP_MIN * a)
def dp_sem_comercial(b):
    """DP atual sem fornecedores e adiantamentos de clientes, com o mesmo piso; balanço sem o detalhe: o atual."""
    a = dp_atual(b); f = lambda k: float(b[k]) if k in b.index and pd.notna(b[k]) else 0.0
    return max(a - f('COM_PC') - 0.5 * f('COM_PNC'), DP_MIN * a)
def ponto_default(b, versao): return dp_oper(b) if versao == 'v2' else dp_atual(b)
