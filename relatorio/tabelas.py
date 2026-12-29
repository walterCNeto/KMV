"""Estatísticas (macros em tex/stats.tex), tabelas LaTeX e figuras de resultados do relatório. Uso: python tabelas.py [--data AAAA-MM-DD]
Todo número escrito no texto de relatorio.tex vem de uma macro gerada aqui (nomes só com letras, sem colisão)."""
import os, re, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import comum, conhecidos, formato
import fontes

a = comum.args(); DATA, H, OUT = a.data, a.hist, a.out
os.makedirs(f'{OUT}/tex', exist_ok=True); os.makedirs(f'{OUT}/fig', exist_ok=True)

par = comum.carrega_params(H, DATA)
R = pd.read_csv(f'{H}/resultado_{DATA}.csv', dtype={'cnpj': str})
P = pd.read_parquet(f'{H}/precos_{DATA}.parquet')
S = pd.read_parquet(f'{H}/series_{DATA}.parquet')
R['raiz'] = R.ticker.fillna(R.tickers_fca.fillna('').str.split(',').str[0]).str[:4]
R['conhecido'] = conhecidos.caso_conhecido(R, DATA)  # lista única em src/conhecidos.py (+ overrides.csv + default nos 24 meses até a data-base)
R['corrigida'] = R['flags'].fillna('').str.contains('qtd substituída pelo Yahoo|evento pós-ITR registrado no Yahoo|evento registrado no Yahoo e não refletido|qtd manual')
A = R[R.status == 'analisada'].copy()
last = P.sort_values('date').groupby('ticker').close.last()
A['E_yahoo'] = A.shares_yahoo * A.ticker.map(last)
A['razao_mkt'] = A.E / A.E_yahoo
A['inconsistente'] = ((A.razao_mkt > 3) | (A.razao_mkt < 1 / 3)) & ~A.ticker.str.endswith('11')  # residual, depois da correção
A['E_antes'] = A.E / A.fator_qtd_yahoo.fillna(1.0)  # E com a quantidade da CVM, antes da substituição
A['razao_antes'] = A.E_antes / A.E_yahoo
A['aviso'] = A.corrigida | A.inconsistente

# ------------------------------------------------------------------ formatação
def esc(s):
    s = str(s)
    for x, y in [('\\', '\\textbackslash{}'), ('&', '\\&'), ('%', '\\%'), ('$', '\\$'), ('#', '\\#'), ('_', '\\_'), ('{', '\\{'), ('}', '\\}'), ('~', '\\~{}'), ('^', '\\^{}')]:
        s = s.replace(x, y)
    return s

def n3(x):
    return '--' if pd.isna(x) else f'{x:,.2f}'.replace(',', 'X').replace('.', ',').replace('X', '.')

def pd_eq(rot, x):
    """'rot = 42,40\\%'; nos extremos (< 0,01\\% / > 99,99\\%) sem o '='."""
    s = pl(x)
    return f'{rot} {s}' if s.startswith('\\ensuremath{<}') or s.startswith('\\ensuremath{>}') else f'{rot} = {s}'

def pl(x):
    """PD (fração) em % pt-BR para LaTeX; vírgula protegida (serve em texto e em matemática)."""
    if pd.isna(x): return '--'
    return formato.pct(x).replace('%','\\%').replace('<', '\\ensuremath{<}').replace('>', '\\ensuremath{>}').replace(',', '{,}').replace(formato.MENOS, '\\ensuremath{-}')

def m3(x):
    """Número com 2 casas para macro (texto ou matemática): vírgula protegida e sinal de menos tipográfico."""
    s = n3(x).replace(',', '{,}')
    return '\\ensuremath{-}' + s[1:] if s.startswith('-') else s

MESES = ['janeiro', 'fevereiro', 'março', 'abril', 'maio', 'junho', 'julho', 'agosto', 'setembro', 'outubro', 'novembro', 'dezembro']
def data_longa(s):
    y, m, d = (int(v) for v in str(s)[:10].split('-')); return f'{d} de {MESES[m - 1]} de {y}'

UNI = ['nenhuma', 'uma', 'duas', 'três', 'quatro', 'cinco', 'seis', 'sete', 'oito', 'nove', 'dez', 'onze', 'doze', 'treze', 'catorze', 'quinze', 'dezesseis',
       'dezessete', 'dezoito', 'dezenove', 'vinte', 'vinte e uma', 'vinte e duas', 'vinte e três', 'vinte e quatro', 'vinte e cinco', 'vinte e seis',
       'vinte e sete', 'vinte e oito', 'vinte e nove', 'trinta']
extenso = lambda n: UNI[n] if 0 <= n <= 30 else str(n)  # feminino (concorda com "companhias")

def junta(xs):
    xs = list(xs)
    return '' if not xs else xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' e ' + xs[-1]

PEQ = {'de', 'da', 'do', 'das', 'dos', 'e', 'para', 'em', 'a', 'o'}
def titulo(n):
    out = []
    for i, w in enumerate(n.split()):
        lw = w.lower()
        if i > 0 and lw in PEQ: out.append(lw)
        elif w.upper() in ('S.A.', 'S/A', 'SA', 'S.A', 'LTDA'): out.append(w.upper())
        elif lw in ('cia', 'cia.'): out.append(w.capitalize())
        elif len(w) <= 3 and w.isalpha(): out.append(w.upper())
        else: out.append('-'.join(p[:1].upper() + p[1:].lower() for p in w.split('-')))
    return ' '.join(out)

def nome(e):
    n = e.razao_social if isinstance(e.razao_social, str) and e.razao_social.strip() else e.empresa
    n = re.sub(r'\s*-?\s*EM RECUPERA[ÇC][ÃA]O (JUDICIAL|EXTRAJUDICIAL)', '', str(n), flags=re.I).strip(' -')
    return titulo(n) if n.isupper() else n

def setor_curto(s):
    s = str(s).replace('Emp. Adm. Part. - ', '')
    return {'Sem Setor Principal': 'Holdings diversas', 'Const. Civil, Mat. Const. e Decoração': 'Construção Civil, Mat. Constr. e Decoração',
            'Máqs., Equip., Veíc. e Peças': 'Máquinas, Equipamentos, Veículos e Peças'}.get(s, s)

# nome do setor no meio de uma frase
ALIAS = {'Construção Civil, Mat. Constr. e Decoração': 'construção civil', 'Saneamento, Serv. Água e Gás': 'saneamento', 'Agricultura (Açúcar, Álcool e Cana)': 'agricultura',
         'Comércio (Atacado e Varejo)': 'comércio', 'Máquinas, Equipamentos, Veículos e Peças': 'máquinas e veículos', 'Serviços Transporte e Logística': 'transporte e logística'}
em_frase = lambda s: ALIAS.get(s, s.lower())

A['nome'] = [nome(e) for e in A.itertuples()]
A['setor_c'] = A.setor.map(setor_curto)

def auc(score, y):
    s1, s0 = score[y], score[~y]
    return (np.mean(s1.values[:, None] > s0.values[None, :]) + 0.5 * np.mean(s1.values[:, None] == s0.values[None, :]))

# ------------------------------------------------------------------ estatísticas -> macros
y = A.conhecido.values.astype(bool); m_ok = ~A.inconsistente.values
fl = A['flags'].fillna('')
mot = R[R.status != 'analisada'].motivo_exclusao.value_counts()
bal = A.data_balanco.mode().iloc[0]
g5 = A.groupby('setor_c').filter(lambda d: len(d) >= 5)
gs = g5[g5.setor_c != 'Holdings diversas'].groupby('setor_c').agg(n=('cnpj', 'size'), med=('PD_RN', 'median'), mean=('PD_RN', 'mean')).sort_values('med')
t30 = A.sort_values(['PD_RN', 'DD'], ascending=[False, True]).head(30)
corr = A[A.corrigida].sort_values('razao_antes', ascending=False)


# ------------------------------------------------------------------ eventos de crédito (src/eventos_credito.py)
TIPOS_EV = [('pedido_rj', 'Pedido de RJ'), ('rec_extrajudicial', 'Rec. extrajudicial'), ('falencia', 'Falência'), ('chapter_11', 'Chapter 11'),
            ('vencimento_antecipado', 'Venc. antecipado'), ('inadimplemento', 'Inadimplemento')]
DEF = conhecidos.defaults(f'{H}/defaults.csv'); DEF = DEF[DEF.data_evento <= pd.Timestamp(DATA)]
_fev = f'{H}/eventos_credito.csv'
EVD = pd.read_csv(_fev, dtype=str) if os.path.exists(_fev) else pd.DataFrame(columns=['cnpj', 'nome', 'data_entrega'])
_nomes_ev = EVD.drop_duplicates('cnpj').set_index('cnpj').nome
DEF12 = DEF[DEF.data_evento > pd.Timestamp(DATA) - pd.DateOffset(months=12)].sort_values('data_evento', ascending=False)

M = {}  # nome da macro -> texto
def put(nome_, v):
    assert re.fullmatch(r'[A-Za-z]+', nome_), f'nome de macro inválido: {nome_}'; assert nome_ not in M, f'macro duplicada: {nome_}'
    M[nome_] = m3(v) if isinstance(v, (float, np.floating)) else str(v)

for k, v in dict(
        DataLonga=data_longa(DATA), DataCurta=f'{DATA[8:10]}/{DATA[5:7]}/{DATA[:4]}', NPreg=int(S.date.nunique()), NUniv=len(R), NAn=len(A), NExc=int((R.status != 'analisada').sum()),
        NExcSemCotacao=int(mot.get('sem cotação', 0)), NExcFinanceira=int(mot.get('financeira', 0)), NExcCancelado=int(mot.get('registro CVM cancelado', 0)),
        NExcSemBalanco=int(mot.get('sem balanço', 0)), NExcDPNulo=int(mot.get('DP nulo', 0)),
        Cdi=par['cdi_pct'], DataCdi=par.get('data_cdi', ''), TaxaR=par['r_continuo'], Premio=par['premio'],
        DataBalanco=data_longa(bal), BaseIso=DATA, BalancoIso=str(bal)[:10], BalancoCurta=f'{str(bal)[8:10]}/{str(bal)[5:7]}/{str(bal)[:4]}', NBalanco=int((A.data_balanco == bal).sum()),
        AucRn=auc(A.PD_RN.reset_index(drop=True), pd.Series(y)), AucRw=auc(A.PD_RW.reset_index(drop=True), pd.Series(y)),
        AucRnCons=auc(A.PD_RN[m_ok].reset_index(drop=True), pd.Series(y[m_ok])),
        NConhecidos=int(y.sum()), NDemais=int((~y).sum()),
        MedRnConh=pl(A.PD_RN[y].median()), MedRnDemais=pl(A.PD_RN[~y].median()), MedDdConh=A.DD[y].median(), MedDdDemais=A.DD[~y].median(),
        MedRwConh=pl(A.PD_RW[y].median()), MedRwDemais=pl(A.PD_RW[~y].median()),
        MedPdRn=pl(A.PD_RN.median()), MediaPdRn=pl(A.PD_RN.mean()), NPdZero=int((A.PD_RN < 0.0005).sum()), NPdMeio=int((A.PD_RN > 0.5).sum()),
        LimPdZero=pl(0.0005), LimPdMeio=pl(0.5),
        MedAlav=A.alavancagem_DP_V.median(), MedSigmaE=A.sigma_E.median(), MedSigmaV=A.sigma_V.median(),
        BetaMed=A.beta_V.median(), BetaPCinco=A.beta_V.quantile(.05), BetaPNoventaCinco=A.beta_V.quantile(.95),
        DriftPP=100 * (A.mu_CAPM - par['cdi_pct'] / 100).median(),
        Spearman=A[['PD_RN', 'PD_RW']].corr(method='spearman').iloc[0, 1], DifMinima=pl((A.PD_RW - A.PD_RN).min()),
        NIterativo=int((A.metodo == 'iterativo').sum()), NDuasEq=int((A.metodo == '2 eq.').sum()), NIngenua=int((A.metodo == 'ingênua').sum()),
        NIliquidas=int(fl.str.contains('ilíquido').sum()), NRJ=int(fl.str.contains('RJ/falência').sum()), NEscala=int(fl.str.contains('qtd ITR corrigida').sum()),
        NSplitPosItr=int(R.decisao_qtd.fillna('').str.startswith('yahoo_split').sum()), ListaSplitPosItr=junta(esc(t) for t in R.ticker[R.decisao_qtd.fillna('').str.startswith('yahoo_split')]) or 'nenhuma',
        NDefasado=int((R.decisao_qtd == 'cvm_yahoo_defasado').sum()), ListaDefasado=junta(esc(t) for t in R.ticker[R.decisao_qtd == 'cvm_yahoo_defasado']) or 'nenhuma',
        NSemResolucao=int((R.decisao_qtd == 'cvm_sem_resolucao').sum()), NConvSplit=int(fl.str.contains('convertida para base pós-split').sum()),
        NCorrigidas=int(len(corr)), NInconsistentes=int(A.inconsistente.sum()), ListaCorrigidas=junta(esc(t) for t in corr.ticker),
        NTopConhecidos=int(t30.conhecido.sum()),
        NDocEv=len(EVD), NDefEv=len(DEF), NDefEmp=int(DEF.cnpj.nunique()), NDefDozeMeses=len(DEF12), AnoIniEv=int(DEF.data_evento.dt.year.min()) if len(DEF) else 2010,
        NRefDefault=int(A.cnpj.isin(conhecidos.cnpjs_default_recente(DATA)).sum()), NRefSoDefault=int((A.cnpj.isin(conhecidos.cnpjs_default_recente(DATA)) & ~(A.raiz.isin(conhecidos.raizes()) | A['flags'].fillna('').str.contains('RJ/falência|reestruturação externa'))).sum())).items():
    put(k, v)

# frases que dependem do resultado
gr = [(rz, nm) for rz, nm in (('WEGE', 'WEG'), ('VALE', 'Vale'), ('PETR', 'Petrobras')) if (A.raiz == rz).any()]
if gr:
    rr = [A[A.raiz == rz].iloc[0] for rz, _ in gr]
    zero = all(x.PD_RN < 0.0005 for x in rr)
    put('FraseGrandes', f"Entre as maiores companhias, {junta(nm for _, nm in gr)} apresentam DD de {junta(n3(x.DD) for x in rr)}, com "
        + (f"$\\PD_{{RN}}$ inferior a {pl(0.0005)}." if zero else f"$\\PD_{{RN}}$ de {junta(pl(x.PD_RN) for x in rr)}."))
else: put('FraseGrandes', '')

if len(gs) >= 3:
    k = min(6, len(gs) // 2)
    put('FraseSetores', f"{junta(em_frase(s) for s in gs.index[::-1][:k])} concentram as maiores medianas; {junta(em_frase(s) for s in gs.index[:min(5, len(gs) // 2)])}, as menores")
    gap = (gs['mean'] - gs['med']).idxmax()
    put('FraseGap', (f"No setor de {em_frase(gap)}, a $\\PD_{{RN}}$ mediana é {pl(gs.med[gap])}, mas a média é {pl(gs['mean'][gap])}, por conta de poucas companhias muito alavancadas. "
                     if gs['mean'][gap] - gs.med[gap] > 0.1 else ''))
else: put('FraseSetores', ''); put('FraseGap', '')

dem = t30[~t30.conhecido]; sdem = dem.setor_c.value_counts().head(3).index
put('FraseTopConhecidos', f"{extenso(int(t30.conhecido.sum())).capitalize()} delas pertencem ao grupo de referência.")
put('FraseTopDemais', (f"As {extenso(len(dem))} demais, fora do grupo de referência, concentram-se nos setores de {junta(em_frase(s) for s in sdem)}, com $\\DP/V$ mediano de {n3(dem.alavancagem_DP_V.median())}. " if len(dem) else ''))
mt = t30.head(10).metodo.value_counts()
put('FraseTopMetodo', f"Entre as dez primeiras posições, {extenso(int(mt.get('ingênua', 0)))} têm solução pela volatilidade ingênua, {extenso(int(mt.get('2 eq.', 0)))} pelo sistema de duas equações e {extenso(int(mt.get('iterativo', 0)))} pelo método iterativo.")

resid = A[A.inconsistente].sort_values('razao_mkt', ascending=False)
put('TextoLimiteQtd',
    (f"Depois da normalização de escala, o valor de mercado $E$ calculado com as quantidades da CVM foi comparado a $E^{{\\text{{Yahoo}}}}$, obtido com as ações em circulação do Yahoo Finance e o último preço do ticker de $\\sigma_E$. "
     + (f"Em {M['NCorrigidas']} companhias ({M['ListaCorrigidas']}), $|\\ln(E/E^{{\\text{{Yahoo}}}})|$ excedeu $\\ln 3$ e a divergência é explicada por splits que o Yahoo registrou depois do último balanço (ou, em menor número, pela regra de substituição pela quantidade do Yahoo); a quantidade da CVM foi multiplicada pelo fator acumulado dos splits e os preços, já ajustados, foram mantidos (Tabela~\\ref{{tab:incons}}). "
        "Essas companhias permanecem marcadas e devem ser lidas com cautela. "
        if len(corr) else "Nenhuma companhia exigiu a correção. ")
     + (f"Em {M['NDefasado']} companhia(s) ({M['ListaDefasado']}), o grupamento aparece no preço e já consta do último ITR, enquanto o Yahoo ainda informa a quantidade anterior ao evento; mantém-se a CVM. " if int(M['NDefasado']) else '')
     + (f"Em {M['NSemResolucao']} companhias a divergência não foi resolvida por nenhuma das regras e permanece a quantidade da CVM, marcada como divergente sem resolução. " if int(M['NSemResolucao']) else '')
     + ('Depois da correção, nenhuma companhia analisada fica com razão fora de $[1/3,\\,3]$. ' if not len(resid) else
        f"Depois da correção, uma companhia permanece com razão fora de $[1/3,\\,3]$: {esc(resid.ticker.iloc[0])}. " if len(resid) == 1 else
        f"Depois da correção, {extenso(len(resid))} companhias permanecem com razão fora de $[1/3,\\,3]$: {junta(esc(t) for t in resid.ticker)}. ")
     + 'Para units (sufixo 11), a comparação não se aplica e elas foram desconsideradas nesse teste.'))

# ------------------------------------------------------------------ escores contábeis e matrizes de PD (src/escores.py, src/matrizes.py)
import glob as _glob, matrizes as _mz
_fm = f'{H}/matrizes_{DATA}.csv'
if not os.path.exists(_fm):
    _c = sorted(_glob.glob(f'{H}/matrizes_*.csv')); _fm = _c[-1] if _c else None
if _fm is None: raise SystemExit('sem saida/historico/matrizes_*.csv: rode run_all.py')
MZ = pd.read_csv(_fm, dtype={'linha': str, 'coluna': str}, keep_default_na=False, na_values=['']); MZ['coluna'] = MZ.coluna.fillna('')
NOME_ESC = {'altman_z': "Altman $Z$", 'altman_zl': "Altman $Z'$", 'altman_zll': "Altman $Z''$", 'altman_zem': "Altman $Z''$-EM", 'springate': 'Springate',
            'zmijewski': 'Zmijewski', 'kanitz': 'Kanitz', 'z_estab': '$Z$ de estabilidade'}
def mzv(escore, tipo, linha, coluna, metrica):
    x = MZ[(MZ.escore == escore) & (MZ.tipo_matriz == tipo) & (MZ.linha == linha) & (MZ.coluna == coluna) & (MZ.metrica == metrica)]
    return float(x.valor.iloc[0]) if len(x) else float('nan')
def p1(x): return '--' if pd.isna(x) else formato.num(100 * x, 1).replace(',', '{,}') + '\\%'
FAIXAS = [f for _, _, f in _mz.FAIXAS_PD]
def tex_faixa(f): return f.replace('<', '$<$').replace('>', '$>$').replace('%', '\\%').replace(',', '{,}').replace('–', '--')
def tex_zona(z): return z.replace('<', '$<$').replace('>', '$>$').replace('–', '--')

# concordância (zona do escore × faixa de PD_RN), corte atual
for k, arq in (('altman_zem', 'tab_conc_zem'), ('kanitz', 'tab_conc_kanitz')):
    L = ['\\begin{tabular}{lr' + 'r' * len(FAIXAS) + '}', '\\toprule', 'Zona & $n$ & ' + ' & '.join(f'PD$_{{RN}}$ {tex_faixa(f)}' for f in FAIXAS) + ' \\\\', '\\midrule']
    for z in _mz.ORDEM_ZONAS[k]:
        tot = int(sum(mzv(k, 'b_concordancia', z, f, 'n') for f in FAIXAS))
        L.append(f'{z} & {tot}$^{{\\dagger}}$ & ' .replace('$^{\\dagger}$', '$^{\\dagger}$' if tot < _mz.N_MIN else '') + ' & '.join(f"{int(mzv(k, 'b_concordancia', z, f, 'n'))} ({p1(mzv(k, 'b_concordancia', z, f, 'pct_linha'))})" for f in FAIXAS) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    open(f'{OUT}/tex/{arq}.tex', 'w', encoding='utf-8').write('\n'.join(L))

# taxa de default observada por zona (painel), com intervalo de Wilson
L = ['\\begin{tabular}{llrrrl}', '\\toprule', 'Escore & Zona & Balanços & Defaults & Taxa (\\%) & IC 95\\% (Wilson) \\\\', '\\midrule']
for k in NOME_ESC:
    for i, z in enumerate(_mz.ORDEM_ZONAS[k] + ['Total']):
        n = int(mzv(k, 'c_painel_taxa', z, '', 'n_balancos')); d = int(mzv(k, 'c_painel_taxa', z, '', 'n_defaults'))
        L.append(f"{NOME_ESC[k] if i == 0 else ''} & {tex_zona(z)} & {n}{'$^{\\dagger}$' if n < _mz.N_MIN else ''} & {d} & {pl(mzv(k, 'c_painel_taxa', z, '', 'taxa'))} & "
                 f"{pl(mzv(k, 'c_painel_taxa', z, '', 'wilson_inf'))} a {pl(mzv(k, 'c_painel_taxa', z, '', 'wilson_sup'))} \\\\")
    L.append('\\midrule' if k != 'z_estab' else '')
L = L[:-1] + ['\\bottomrule', '\\end{tabular}']
open(f'{OUT}/tex/tab_taxa_zonas.tex', 'w', encoding='utf-8').write('\n'.join(L))

# AUC: escores no painel e no corte (grupo de referência), ao lado da PD_RN e da PD_RW
L = ['\\begin{tabular}{lrrr}', '\\toprule', 'Medida & AUC (painel) & Defaults (painel) & AUC (corte) \\\\', '\\midrule']
for k in list(NOME_ESC) + ['z_estab_roa_trim']:
    nome_k = NOME_ESC.get(k, '$Z$ de estab. (ROA do trimestre)')
    a_p, a_c = mzv(k, 'd_auc', 'painel', '', 'auc'), mzv(k, 'd_auc', 'corte', '', 'auc'); nd = mzv(k, 'd_auc', 'painel', '', 'n_defaults')
    L.append(f"{nome_k} & {n3(a_p)} & {int(nd) if nd == nd else '--'} & {n3(a_c)} \\\\")
L += ['\\midrule'] + [f"PD$_{{{r}}}$ (Merton/KMV) & -- & -- & {n3(mzv('PD_' + r, 'd_auc', 'corte', '', 'auc'))} \\\\" for r in ('RN', 'RW')] + ['\\bottomrule', '\\end{tabular}']
open(f'{OUT}/tex/tab_auc.tex', 'w', encoding='utf-8').write('\n'.join(L))

# macros do texto
def _n(k, z, m, t='c_painel_taxa'): return mzv(k, t, z, '', m)
for k, v in dict(
        EscNPainel=int(_n('altman_zll', 'Total', 'n_balancos')), EscNDefPainel=int(_n('altman_zll', 'Total', 'n_defaults')), EscTaxaPainel=pl(_n('altman_zll', 'Total', 'taxa')),
        EscNFinPainel=int(_n('z_estab', 'Total', 'n_balancos')), EscNDefFin=int(_n('z_estab', 'Total', 'n_defaults')),
        EscNDefBase=int(len(pd.read_csv(f'{H}/eventos_credito.csv', dtype=str).query("situacao == 'default' and terceiro != 'True'"))),
        AucZemPainel=mzv('altman_zem', 'd_auc', 'painel', '', 'auc'), AucZemCorte=mzv('altman_zem', 'd_auc', 'corte', '', 'auc'),
        AucKanitzPainel=mzv('kanitz', 'd_auc', 'painel', '', 'auc'), AucKanitzCorte=mzv('kanitz', 'd_auc', 'corte', '', 'auc'),
        AucZlPainel=mzv('altman_zl', 'd_auc', 'painel', '', 'auc'), AucSpringatePainel=mzv('springate', 'd_auc', 'painel', '', 'auc'), AucZmijPainel=mzv('zmijewski', 'd_auc', 'painel', '', 'auc'),
        AucEscRn=mzv('PD_RN', 'd_auc', 'corte', '', 'auc'), AucEscRw=mzv('PD_RW', 'd_auc', 'corte', '', 'auc'),
        SpZem=mzv('altman_zem', 'b_spearman', 'altman_zem × DD', '', 'rho'), SpKanitz=mzv('kanitz', 'b_spearman', 'kanitz × DD', '', 'rho'),
        TaxaZemDistress=pl(_n('altman_zem', 'distress', 'taxa')), TaxaZemSegura=pl(_n('altman_zem', 'segura', 'taxa')), TaxaZemCinzenta=pl(_n('altman_zem', 'cinzenta', 'taxa')),
        QZemDistress=pl(mzv('altman_zem', 'c_comparacao_PQ', 'distress', '', 'PD_RN_media_Q')), QZemSegura=pl(mzv('altman_zem', 'c_comparacao_PQ', 'segura', '', 'PD_RN_media_Q')),
        TaxaKanitzIns=pl(_n('kanitz', 'insolvente', 'taxa')), TaxaKanitzSol=pl(_n('kanitz', 'solvente', 'taxa')),
        NKanitzIns=int(_n('kanitz', 'insolvente', 'n', 'a_corte_zona')), NKanitzCorte=int(sum(_n('kanitz', z, 'n', 'a_corte_zona') for z in _mz.ORDEM_ZONAS['kanitz'])),
        NZemDistressCorte=int(_n('altman_zem', 'distress', 'n', 'a_corte_zona')), NZemCorte=int(sum(_n('altman_zem', z, 'n', 'a_corte_zona') for z in _mz.ORDEM_ZONAS['altman_zem'])),
        ZemDistressFaixaAlta=p1(mzv('altman_zem', 'b_concordancia', 'distress', '> 20%', 'pct_linha')), ZemSeguraFaixaBaixa=p1(mzv('altman_zem', 'b_concordancia', 'segura', '< 0,1%', 'pct_linha')),
        ).items(): put(k, v)

# Americanas: escores no último balanço recebido antes do default
_pn = pd.read_parquet(f'{H}/escores_painel.parquet'); _am = R[R.raiz == 'AMER'].cnpj
_d = DEF[DEF.cnpj.isin(_am)].sort_values('data_evento')
if len(_d):
    _dd = _d.data_evento.iloc[0]; _x = _pn[(_pn.cnpj.isin(_am)) & (pd.to_datetime(_pn.dt_receb) < _dd)].sort_values('dt_receb').iloc[-1]
    for k, v in dict(AmerDefault=data_longa(_dd), AmerBalanco=data_longa(_x.data_balanco), AmerRecebido=data_longa(_x.dt_receb), AmerZll=_x.altman_zll, AmerZonaZll=_x.zona_altman_zll,
                     AmerZem=_x.altman_zem, AmerZonaZem=_x.zona_altman_zem, AmerRating=_x.rating_altman_zem, AmerSpringate=_x.springate, AmerZonaSpringate=_x.zona_springate,
                     AmerZmij=_x.zmijewski, AmerKanitz=_x.kanitz, AmerZonaKanitz=_x.zona_kanitz).items(): put(k, v)
else:
    for k in ('AmerDefault', 'AmerBalanco', 'AmerRecebido', 'AmerZll', 'AmerZonaZll', 'AmerZem', 'AmerZonaZem', 'AmerRating', 'AmerSpringate', 'AmerZonaSpringate', 'AmerZmij', 'AmerKanitz', 'AmerZonaKanitz'): put(k, '--')


# ------------------------------------------------------------------ calibragem DD→EDF (src/edf.py) e painel trimestral do KMV (run_painel.py)
_cj = f'{H}/edf_calibragem.json'
if os.path.exists(_cj) and os.path.exists(f'{H}/kmv_painel.parquet'):
    CJ = json.load(open(_cj, encoding='utf-8')); mA_, mB_, oo = CJ['modelos']['A'], CJ['modelos']['B'], CJ['fora_do_tempo']
    PN = pd.read_parquet(f'{H}/kmv_painel.parquet'); AU = pd.read_csv(f'{H}/kmv_painel_auc.csv'); FQ = pd.read_csv(f'{H}/kmv_painel_faixas.csv')
    CV = pd.read_csv(f'{H}/edf_calibragem_curva.csv'); DA = pd.read_csv(f'{H}/edf_calibragem_decis_A.csv'); TJ = pd.read_csv(f'{H}/kmv_painel_trajetoria.csv', parse_dates=['data'])
    _vz = len(_glob.glob(os.path.join(comum.BASE, 'raw', 'precos_hist', '*.vazio'))); _pq = len(_glob.glob(os.path.join(comum.BASE, 'raw', 'precos_hist', '*.parquet'))) - 1   # -1: o arquivo do Ibovespa
    from scipy.stats import norm as _nn; norm_cdf = _nn.cdf
    mp = PN.motivo.value_counts(); ano = PN.assign(ano=PN.data.dt.year).groupby('ano').apply(lambda d: (d.status == 'analisada').mean())
    sig = lambda x: '\\ensuremath{-}' + m3(abs(x)) if x < 0 else m3(x)
    def au_(medida, col): return float(AU.loc[AU.medida == medida, col].iloc[0])
    def tj_(caso, d, col):
        x = TJ[(TJ.caso == caso) & (TJ.data == pd.Timestamp(d))]; return float(x[col].iloc[0]) if len(x) and pd.notna(x[col].iloc[0]) else float('nan')
    for k, v in dict(
            PainelNObs=len(PN), PainelNKmv=int((PN.status == 'analisada').sum()), PainelPctKmv=pl((PN.status == 'analisada').mean()), PainelNCias=int(PN.cnpj.nunique()), PainelNDatas=int(PN.data.nunique()),
            PainelNDefObs=int((PN.default_12m == 1).sum()), PainelNCiasDef=int(PN.loc[PN.default_12m == 1, 'cnpj'].nunique()),
            PainelCoberIni=pl(ano.get(2011)), PainelCoberFim=pl(ano.get(2026)), PainelDataRotulo=data_longa(str((PN.data[PN.default_12m.notna()].max()).date())),
            PainelNPvpa=int(mp.get('qtd inconsistente (P/VPA > 50)', 0)), PainelNSemCotacao=int(mp.get('sem cotação', 0)), PainelNSemBalanco=int(mp.get('sem balanço', 0)),
            PainelNTickers=_vz + _pq, PainelNTickersSemPreco=_vz, PainelNTickersComPreco=_pq,
            CalN=CJ['n'], CalDefaults=CJ['defaults'], CalNCias=CJ['companhias'], CalNCiasDef=CJ['companhias_default'], CalPiso=pl(CJ['edf_piso']),
            CalNInter=int(au_('DD', 'n_inter')), CalDefInter=int(au_('DD', 'defaults_inter')), CalAucDD=au_('DD', 'auc_inter'), CalAucPdrw=au_('PD_RW', 'auc_inter'), CalAucDDProp=au_('DD', 'auc_propria'),
            CalAucZem=au_("Altman Z''-EM", 'auc_inter'), CalAucSpringate=au_('Springate', 'auc_inter'), CalAucZmij=au_('Zmijewski', 'auc_inter'), CalAucKanitz=au_('Kanitz', 'auc_inter'),
            CalCoefConst=sig(mA_['coef'][0]), CalCoefDD=sig(mA_['coef'][1]), CalEpConst=m3(mA_['erro_padrao'][0]), CalEpDD=m3(mA_['erro_padrao'][1]),
            CalBConst=sig(mB_['coef'][0]), CalBDD=sig(mB_['coef'][1]), CalBZem=sig(mB_['coef'][2]), CalBEpZem=m3(mB_['erro_padrao'][2]), CalBEpDD=m3(mB_['erro_padrao'][1]), CalBN=mB_['n'], CalBDef=mB_['defaults'],
            CalAucA=mA_['auc'], CalAucB=mB_['auc'], CalAucAmesma=mB_['auc_A_mesma_amostra'], CalBrierB=formato.num(mB_['brier'], 4).replace(',', '{,}'), CalBrierAmesma=formato.num(mB_['brier_A_mesma_amostra'], 4).replace(',', '{,}'), CalBrierA=formato.num(mA_['brier'], 4).replace(',', '{,}'),
            OotCorte=data_longa(oo['corte']), OotNTreino=oo['n_treino'], OotDefTreino=oo['defaults_treino'], OotNTeste=oo['n_teste'], OotDefTeste=oo['defaults_teste'], OotUltimaTreino=data_longa(oo['ultima_data_treino']),
            OotAucA=oo['A']['auc'], OotBrierA=formato.num(oo['A']['brier'], 4).replace(',', '{,}'), OotBrierBase=formato.num(oo['A']['brier_base'], 4).replace(',', '{,}'), OotEdfMedia=pl(oo['A']['edf_media']), OotTaxaMedia=pl(oo['A']['taxa_media']),
            OotNB=oo['B_amostra']['n'], OotDefB=oo['B_amostra']['defaults'], OotAucAmesma=oo['A_na_amostra_B']['auc'], OotAucB=oo['B']['auc'], OotBrierAmesma=formato.num(oo['A_na_amostra_B']['brier'], 4).replace(',', '{,}'), OotBrierB=formato.num(oo['B']['brier'], 4).replace(',', '{,}'),
            OotEdfMediaB=pl(oo['B']['edf_media']), OotTaxaMediaB=pl(oo['B']['taxa_media']), OotAucZem=oo['zem_so']['auc'], OotBss=formato.num(oo['A']['bss'], 2).replace(',', '{,}'), OotCalMedia=formato.num(oo['A']['calibragem_na_media'], 2).replace(',', '{,}'), OotTtcDelta=formato.num(oo['ttc']['delta_intercepto'], 2).replace(',', '{,}'), OotTtcEdf=pl(oo['ttc']['edf_media_teste']), OotTtcAlvo=pl(oo['ttc']['alvo']), CalTtcDelta=formato.num(mA_['ttc']['delta_intercepto'], 2).replace(',', '{,}'), CalTtcEdf=pl(mA_['ttc']['edf_media_resultante']), CalTtcSem=pl(mA_['ttc']['edf_media_sem_ajuste']), CalTaxaMedia=pl(mA_['ttc']['alvo']), CalTaxaDDBaixo=pl(float(CV.defaults[CV.DD_medio < 1].sum() / CV.n[CV.DD_medio < 1].sum())), CalEdfDDBaixo=pl(float((CV.EDF_modelo_A * CV.n)[CV.DD_medio < 1].sum() / CV.n[CV.DD_medio < 1].sum())), CalNDDBaixo=int(CV.n[CV.DD_medio < 1].sum()),
            CalTaxaAlto=pl(FQ.taxa_P.iloc[-1]), CalQAlto=pl(FQ.PD_RN_media_Q.iloc[-1]), CalRazaoAlto=m3(FQ.razao_Q_sobre_P.iloc[-1]), CalTaxaBaixo=pl(FQ.taxa_P.iloc[0]), CalQBaixo=pl(FQ.PD_RN_media_Q.iloc[0]),
            CalTaxaDDAlto=pl(CV.taxa_observada.iloc[-1]), CalNDDAlto=int(CV.n.iloc[-1]), CalWilsonDDAlto=pl(CV.wilson_sup.iloc[-1]), CalTaxaDDQuatro=pl(CV.taxa_observada.iloc[-2]), CalPdrnDDQuatro=pl(float(norm_cdf(-CV.DD_medio.iloc[-2]))), CalDDMedioQuatro=float(CV.DD_medio.iloc[-2]), CalNDefDDQuatro=int(CV.defaults.iloc[-2]), CalDDAltoFaixa=CV.faixa_DD.iloc[-1].replace('inf', '\\infty'), CalPdrnDDAlto=pl(float(norm_cdf(-CV.DD_medio.iloc[-1]))),
            AmerDDMarDois=tj_('Americanas', '2022-03-31', 'DD'), AmerPdMarDois=pl(tj_('Americanas', '2022-03-31', 'PD_RN')), AmerDDDezDois=tj_('Americanas', '2022-12-31', 'DD'), AmerPdDezDois=pl(tj_('Americanas', '2022-12-31', 'PD_RN')),
            LightDDMarUm=tj_('Light', '2021-03-31', 'DD'), LightPdMarUm=pl(tj_('Light', '2021-03-31', 'PD_RN')), LightDDMarTres=tj_('Light', '2023-03-31', 'DD'), LightPdMarTres=pl(tj_('Light', '2023-03-31', 'PD_RN')),
            ).items(): put(k, v)
    # tabelas
    L = ['\\begin{tabular}{lrrr}', '\\toprule', 'Medida & Obs. (interseção) & AUC (interseção) & AUC (amostra própria) \\\\', '\\midrule']
    nome_m = {'DD': 'DD (Merton/KMV)', 'PD_RN': 'PD$_{RN}$', 'PD_RW': 'PD$_{RW}$', "Altman Z'": "Altman $Z'$", "Altman Z''": "Altman $Z''$", "Altman Z''-EM": "Altman $Z''$-EM", 'Springate': 'Springate', 'Zmijewski': 'Zmijewski', 'Kanitz': 'Kanitz'}
    for r_ in AU[AU.medida.isin(nome_m)].itertuples(): L.append(f'{nome_m[r_.medida]} & {int(r_.n_inter)} & {n3(r_.auc_inter)} & {n3(r_.auc_propria)} \\\\')
    L += ['\\bottomrule', '\\end{tabular}']; open(f'{OUT}/tex/tab_painel_auc.tex', 'w', encoding='utf-8').write('\n'.join(L))
    L = ['\\begin{tabular}{lrrrlrr}', '\\toprule', 'Faixa de PD$_{RN}$ & $n$ & Defaults & $P$ (\\%) & IC 95\\% (Wilson) & $Q$ (\\%) & $Q/P$ \\\\', '\\midrule']
    for r_ in FQ.itertuples(): L.append(f'{tex_faixa(r_.faixa)} & {r_.n} & {r_.defaults} & {pl(r_.taxa_P)} & {pl(r_.wilson_inf)} a {pl(r_.wilson_sup)} & {pl(r_.PD_RN_media_Q)} & {n3(r_.razao_Q_sobre_P).replace(",", "{,}")} \\\\')
    L += ['\\bottomrule', '\\end{tabular}']; open(f'{OUT}/tex/tab_qp.tex', 'w', encoding='utf-8').write('\n'.join(L))
    L = ['\\begin{tabular}{llrrrr}', '\\toprule', 'Modelo & Termo & Coeficiente & Erro-padrão & $z$ & $n$ / defaults \\\\', '\\midrule']
    for k_, m_ in (('A', mA_), ('B', mB_)):
        for i_, (t_, c_, e_, z_) in enumerate(zip(m_['termos'], m_['coef'], m_['erro_padrao'], m_['z'])):
            tn = {'const': 'constante', 'DD': 'DD', 'Z_EM': "$Z''$-EM"}[t_]
            L.append(f"{k_ if i_ == 0 else ''} & {tn} & {m3(c_).replace('{,}', ',')} & {n3(e_)} & {n3(z_)} & {str(m_['n']) + ' / ' + str(m_['defaults']) if i_ == 0 else ''} \\\\".replace(',', '{,}').replace('{{,}}', '{,}'))
        if k_ == 'A': L.append('\\midrule')
    L += ['\\bottomrule', '\\end{tabular}']; open(f'{OUT}/tex/tab_edf_coef.tex', 'w', encoding='utf-8').write('\n'.join(L))
    L = ['\\begin{tabular}{lrrrrrr}', '\\toprule', 'Modelo (amostra) & $n$ & Defaults & AUC & Brier & EDF média (\\%) & Taxa média (\\%) \\\\', '\\midrule']
    for nm, nn, dd_, m_ in (('A (teste completo)', oo['n_teste'], oo['defaults_teste'], oo['A']), ('A (com $Z\'\'$-EM)', oo['B_amostra']['n'], oo['B_amostra']['defaults'], oo['A_na_amostra_B']),
                            ('B (com $Z\'\'$-EM)', oo['B_amostra']['n'], oo['B_amostra']['defaults'], oo['B'])):
        L.append(f"{nm} & {nn} & {dd_} & {n3(m_['auc'])} & {formato.num(m_['brier'], 4).replace(',', '{,}')} & {pl(m_['edf_media'])[:-2]} & {pl(m_['taxa_media'])[:-2]} \\\\")
    L += ['\\bottomrule', '\\end{tabular}']; open(f'{OUT}/tex/tab_edf_oot.tex', 'w', encoding='utf-8').write('\n'.join(L))
    L = ['\\begin{tabular}{rrrrrl}', '\\toprule', 'Decil & $n$ & Defaults & EDF média (\\%) & Observada (\\%) & IC 95\\% (Wilson) \\\\', '\\midrule']
    for r_ in DA.itertuples(): L.append(f'{r_.decil} & {r_.n} & {r_.defaults} & {pl(r_.EDF_media)[:-2]} & {pl(r_.taxa_observada)[:-2]} & {pl(r_.wilson_inf)[:-2]} a {pl(r_.wilson_sup)}  \\\\')
    L += ['\\bottomrule', '\\end{tabular}']; open(f'{OUT}/tex/tab_edf_decis.tex', 'w', encoding='utf-8').write('\n'.join(L))
    # figura (monocromática): taxa observada por faixa de DD com Wilson, EDF do modelo A, isotônica e PD_RN = N(-DD)
    import edf as _edf
    K, G1 = '0.0', '0.45'
    from scipy.stats import norm as _norm
    ISO = pd.read_csv(f'{H}/edf_calibragem_isotonica.csv'); gr = np.linspace(_edf.DD_MIN, _edf.DD_MAX, 300)
    with plt.rc_context(comum.rc()):
        fig, ax = plt.subplots(figsize=(5.2, 3.3))
        ax.errorbar(CV.DD_medio, CV.taxa_observada, yerr=[CV.taxa_observada - CV.wilson_inf, CV.wilson_sup - CV.taxa_observada], fmt='o', ms=3.6, color=K, ecolor=G1, elinewidth=.8, capsize=2, label='Taxa observada (Wilson 95\\%)', zorder=3)
        ax.plot(gr, _edf.prob(mA_, pd.DataFrame(dict(DD=gr, zem=np.nan))), color=K, lw=1.4, label='EDF (modelo A)')
        ax.step(ISO.DD, np.maximum(ISO.taxa_isotonica, _edf.EDF_PISO), where='post', color=G1, lw=.9, ls='--', label='Isotônica (conferência)')
        ax.plot(gr, _norm.cdf(-gr), color=G1, lw=1.0, ls=':', label='PD$_{RN}$ = N($-$DD)')
        ax.set_yscale('log'); ax.set_ylim(2e-4, 1.2); ax.set_xlabel('Distância ao default (DD)'); ax.set_ylabel('Probabilidade de default em 12 meses')
        ax.yaxis.set_major_formatter(lambda v, _: formato.pct(v)); ax.legend(fontsize=7.2, loc='lower left')
        fig.tight_layout(pad=.3); fig.savefig(f'{OUT}/fig/edf_calibragem.pdf'); plt.close(fig)
else:
    print('AVISO: sem calibragem DD→EDF (rode python run_painel.py); a seção do relatório fica sem números.')

# ------------------------------------------------------------------ EDF v2: resultados gravados pelo estudo (tools/*_edf_v2.py em work/edf_v2, versionados); três casas decimais
_v2 = lambda n_: os.path.join(comum.BASE, 'work', 'edf_v2', n_)
_d3 = lambda x: formato.num(x, 3).replace(',', '{,}'); _p3 = lambda x: _d3(x) + '\\%'; _mil = lambda n_: f'{n_:,}'.replace(',', '.')
_VA = json.load(open(_v2('avaliacao_amostra.json'), encoding='utf-8')); _VI = json.load(open(_v2('impacto_resumo.json'), encoding='utf-8')); _VR = pd.read_csv(_v2('avaliacao_resumo.csv')); _VD = pd.read_csv(_v2('diagnostico_total.csv')).iloc[0]
_vr = _VR.set_index(['variante', 'mapa'])
for k, v in dict(EvData=data_longa(_VI['data']), EvDiagOper=_d3(-_VD.dEDF_pp_oper_bruta), EvDiagRob=_d3(-_VD.dEDF_pp_atual_robusta), EvDiagAmbas=_d3(-_VD.dEDF_pp_oper_robusta), EvDiagEwma=_d3(_VD.dEDF_pp_atual_ewma),
                 EvNTreino=_mil(_VA['n_treino']), EvDefTreino=str(_VA['defaults_treino']), EvNTeste=_mil(_VA['n_teste']), EvDefTeste=str(_VA['defaults_teste']), EvCiasTeste=str(_VA['cias_default_teste']),
                 EvTaxaPior=_p3(_VA['taxa_pior_pct']), EvPdqPior=_p3(_VA['pd_q_pior_pct']), EvAucAtual=_d3(_vr.auc['atual_bruta', 'atual']), EvAucDois=_d3(_vr.auc['oper_bruta', 'atual']),
                 EvNCias=str(_VI['companhias']), EvEdfAtual=_p3(_VI['edf_mediana_pct']), EvEdfDois=_p3(_VI['edf_mediana_v2_pct']), EvMudam=str(_VI['mudam_grau']), EvUmGrau=str(_VI['um_grau']), EvPdAtual=_p3(_VI['pd_grau_pct']),
                 EvPdDois=_p3(_VI['pd_grau_v2_pct']), EvPapeisPu=str(_VI['papeis_pu']), EvCriteriosPu=' e '.join(_VI['criterios_pu']), EvPuMax=_p3(_VI['pu_max_pct']), EvProvIntAtual=_d3(_VI['provisao_interna_atual_mi']),
                 EvProvIntDois=_d3(_VI['provisao_interna_v2_mi']), EvProvMerAtual=_d3(_VI['provisao_mercado_atual_mi']), EvProvMerDois=_d3(_VI['provisao_mercado_v2_mi'])).items(): put(k, v)
L = ['\\begin{tabular}{@{}lllrrrrrc@{}}', '\\toprule', 'Ponto de default & Volatilidade & Mapa & AUC & Brier & Razão G4 & Razão G5 & Razão G7 & Aceita \\\\', '\\midrule']
for r_ in _VR[_VR.aceita | ((_VR.mapa == 'atual') & _VR.variante.str.endswith('robusta'))].sort_values('aceita', ascending=False, kind='stable').itertuples():
    dp_, sg_ = r_.variante.split('_')
    L.append(f"{dict(atual='Vigente', oper='Operacional')[dp_]} & {dict(bruta='Desvio-padrão', robusta='Robusta', ewma='Exponencial')[sg_]} & {dict(atual='Vigente', logit='Logístico', iso='Isotônico')[r_.mapa]} & "
             + ' & '.join(_d3(x) for x in (r_.auc, r_.brier, r_.r_G4, r_.r_G5, r_.r_G7)) + f" & {'sim' if r_.aceita else 'não'} \\\\")
L += ['\\bottomrule', '\\end{tabular}']; open(f'{OUT}/tex/tab_edf_v2.tex', 'w', encoding='utf-8').write('\n'.join(L))
# v2b (tools/estudo_edf_v2b.py e casos_edf_v2b.py): critérios com o mapa vigente, diferenças de AUC e efeito na rodada
_BR = pd.read_csv(_v2('v2b_resumo.csv')); _BR = _BR[_BR.mapa == 'atual'].set_index('versao'); _BA = pd.read_csv(_v2('v2b_auc.csv')).set_index(['de', 'para']); _BD = pd.read_csv(_v2('v2b_dia.csv'))
_muda = lambda v_: str(int((_BD[f'grau_{v_}'] != _BD.grau_atual).sum()))
for k, v in dict(VbSinal=str(int(_BD.sinal.fillna('').ne('').sum())), VbNCias=str(len(_BD)), VbEdf=_p3(_BD.edf_pct_v2b.median()), VbMudam=_muda('v2b')).items(): put(k, v)
L = ['\\begin{tabular}{@{}lrrcrr@{}}', '\\toprule', 'Versão & AUC & Brier & Ratings em (ii) & EDF mediana na rodada & Mudam de rating \\\\', '\\midrule']
for v_, n_ in (('atual', 'Vigente'), ('v2', 'v2'), ('v2b', 'v2b')):
    r_ = _BR.loc[v_]; L.append(f"{n_} & {_d3(r_.auc)} & {_d3(r_.brier)} & {r_.graus_ok} & {_p3(_BD[f'edf_pct_{v_}'].median())} & {_muda(v_)} \\\\")
L += ['\\midrule', 'Diferença de AUC & Valor & \\multicolumn{2}{c}{Intervalo de 95\\%} & $p$ & \\\\', '\\midrule']
for (a_, b_), n_ in ((('atual', 'v2'), 'v2 menos vigente'), (('atual', 'v2b'), 'v2b menos vigente'), (('v2', 'v2b'), 'v2b menos v2')):
    r_ = _BA.loc[(a_, b_)]; L.append(f"{n_} & {_d3(r_.dif)} & \\multicolumn{{2}}{{c}}{{[{_d3(r_.inf)};\\ {_d3(r_.sup)}]}} & {_d3(r_.p)} & \\\\")
L += ['\\bottomrule', '\\end{tabular}']; open(f'{OUT}/tex/tab_edf_v2b.tex', 'w', encoding='utf-8').write('\n'.join(L))

# ------------------------------------------------------------------ aplicação ao crédito privado (src/aplicacoes; saídas já gravadas em saida/historico, nada é recalculado)
from aplicacoes import marcacao as mc, consistencia as cons, curvas as cv
_ap = lambda nome_: f'{H}/{nome_}_{DATA}.csv'
_apl = lambda nome_: pd.read_csv(_ap(nome_))
pc3 = lambda x: m3(x) + '\\%'                      # x já em pontos percentuais
nq = lambda x: str(int(round(x))) if abs(x - round(x)) < 1e-9 else m3(x)      # constante de regra: inteiro sem casas, senão duas casas
pq = lambda x: nq(x) + '\\%'
gr_ = lambda s: str(s).replace('–', '--')
tex_n = lambda x: '--' if pd.isna(x) else str(int(x))

def escreve(nome_, linhas): open(f'{OUT}/tex/{nome_}.tex', 'w', encoding='utf-8').write('\n'.join(linhas))

_have_ap = all(os.path.exists(_ap(n_)) for n_ in ('marcacao', 'marcacao_distribuicao', 'backtest_hierarquia_resumo', 'backtest_intragrupo', 'backtest_resumo', 'consistencia_resumo', 'pla_resumo', 'debentures_spread', 'premio_isencao'))
if not _have_ap:
    print('AVISO: sem as saídas de run_aplicacoes.py para a data-base; a seção de aplicação do relatório fica sem números.')
else:
    # --- curvas de crédito (a)
    CC = pd.read_parquet(f'{H}/curvas_credito_{DATA}.parquet'); DS = _apl('debentures_spread')
    CAL = json.load(open(os.path.join(comum.BASE, 'src', 'aplicacoes', 'calibragem_spread.json'), encoding='utf-8')); assert CAL['data'] == DATA, 'calibragem_spread.json de outra data'
    LGD = cv.carrega_lgd(); Lt = {(x['indexador'], x['faixa']): x for x in CAL['l']}
    _vt = open(f'{H}/curvas_credito_{DATA}_validacao.txt', encoding='utf-8').read()      # suporte de grupo: contagem gravada pela rodada
    SUP = tuple(int(x) for x in re.search(r'controlador no KMV: (\d+); forte (\d+), moderado (\d+)', _vt).groups())
    FIG = comum.emissores_curvas(H, DATA)
    for (tk_, cn_, gr__, nd_), sf in zip(FIG, ('Um', 'Dois', 'Tres')):
        put('ApFigTicker' + sf, esc(tk_)); put('ApFigGrau' + sf, gr__); put('ApFigNDeb' + sf, nd_)
    e1 = CC[CC['T'] == 1.0].drop_duplicates('cnpj'); EST = DS[DS.na_estimacao]; gnum = EST.grau.str[1:].astype(int)
    banda = lambda m_: EST[m_].credito_bps.mean() / EST[m_].spread_mercado_bps.mean() * 100
    for k, v in dict(
            ApLgdQuiro=LGD['quirografaria'], ApLgdGarReal=LGD['garantia_real'], ApLgdFlut=LGD['flutuante'], ApLgdSub=LGD['subordinada'],
            ApAlfa=CAL['alpha'], ApBeta=CAL['beta'], ApNPapEst=CAL['n_papeis'], ApNEmisEst=CAL['n_emissores'], ApRmseLog=CAL['metricas']['rmse_log'], ApRmseBps=CAL['metricas']['rmse_bps'],
            ApSpearCal=CAL['metricas']['spearman'], ApLiqDI=1e4 * Lt[('DI', 'todas')]['l'], ApNLiqDI=Lt[('DI', 'todas')]['n'],
            ApNEmissCurv=int(CC.cnpj.nunique()), ApNEmissDef=int(e1[e1.grau == 'D'].cnpj.nunique()), ApNGraus=int(CC[CC.grau != 'D'].grau.nunique()), ApGrauMin=comum.graus_escala()[0], ApGrauMax=comum.graus_escala()[-1], ApGrauEsp=comum.graus_escala()[-3], ApNVert=int(CC['T'].nunique()), ApVertMax=int(CC['T'].max()),
            ApNCtl=SUP[0], ApNForte=SUP[1], ApNModerado=SUP[2],
            ApCredBaixo=pc3(banda(gnum <= 3)), ApCredMedio=pc3(banda((gnum >= 4) & (gnum <= 5))), ApCredAlto=pc3(banda(gnum >= 6)), ApCredTotal=pc3(banda(gnum > 0)),
            ApCredPTotal=pc3(EST.credito_p_bps.mean() / EST.spread_mercado_bps.mean() * 100)).items(): put(k, v)

    # --- consistência com a indicativa da ANBIMA (b)
    CR = _apl('consistencia_resumo'); CT = pd.read_csv(f'{H}/consistencia_titulos_{DATA}.csv'); CT = CT[CT.data == DATA]
    ct = CR[CR.indexador == 'todos'].iloc[0]
    BR = _apl('backtest_resumo'); BR = BR[(BR.iloc[:, 0] == 'total') & (BR.faixa == 'todos')]
    bk = lambda am, mt: BR[(BR.amostra == am) & BR.metodo.str.startswith(mt)].iloc[0]
    for k, v in dict(
            ApConsN=int(ct.n), ApConsMed=ct.mediana_bp, ApConsPNoventa=ct.p90_bp, ApConsAteUm=pc3(ct.ate_1bp_pct), ApConsAcima=int(ct.acima_10bp), ApConsVnaPar=int(ct.vna_do_par),
            ApTitN=len(CT), ApTitMax=float(CT.erro_bp.abs().max()),
            ApBtComumN=int(bk('amostra comum', '(a)').n), ApBtAMed=bk('amostra comum', '(a)').mediana_abs_bp, ApBtAP=bk('amostra comum', '(a)').p90_abs_bp,
            ApBtBMed=bk('amostra comum', '(b)').mediana_abs_bp, ApBtBP=bk('amostra comum', '(b)').p90_abs_bp, ApBtCMed=bk('amostra comum', '(c)').mediana_abs_bp, ApBtCP=bk('amostra comum', '(c)').p90_abs_bp,
            ApBtCobA=pc3(bk('cobertura própria', '(a)').cobertura_pct), ApBtCobB=pc3(bk('cobertura própria', '(b)').cobertura_pct), ApBtCobC=pc3(bk('cobertura própria', '(c)').cobertura_pct)).items(): put(k, v)
    L = ['\\begin{tabular}{lrrrrr}', '\\toprule', 'Indexador & $n$ & Mediana (bp) & P90 (bp) & Até 1 bp (\\%) & Acima de 10 bp \\\\', '\\midrule']
    for r_ in CR.itertuples():
        if r_.indexador == 'todos': L.append('\\midrule')
        L.append(f"{esc(r_.indexador) if r_.indexador != 'todos' else 'Todos'} & {r_.n} & {n3(r_.mediana_bp)} & {n3(r_.p90_bp)} & {n3(r_.ate_1bp_pct)} & {r_.acima_10bp} \\\\")
    L += ['\\bottomrule', '\\end{tabular}']; escreve('tab_cons_pu', L)
    L = ['\\begin{tabular}{lrrrrrrr}', '\\toprule', ' & \\multicolumn{3}{c}{Cobertura própria} & \\multicolumn{4}{c}{Amostra comum} \\\\', '\\cmidrule(lr){2-4}\\cmidrule(lr){5-8}',
         'Método & Cobertura (\\%) & Mediana (bp) & P90 (bp) & $n$ & Mediana (bp) & P90 (bp) & Viés (bp) \\\\', '\\midrule']
    for mt, nm_ in (('(a)', '(a) Mesmo emissor'), ('(b)', '(b) Comparáveis'), ('(c)', '(c) Modelo')):
        p_, c_ = bk('cobertura própria', mt), bk('amostra comum', mt)
        L.append(f'{nm_} & {n3(p_.cobertura_pct)} & {n3(p_.mediana_abs_bp)} & {n3(p_.p90_abs_bp)} & {c_.n} & {n3(c_.mediana_abs_bp)} & {n3(c_.p90_abs_bp)} & {m3(c_.vies_mediano_bp).replace("{,}", ",")} \\\\')
    L += ['\\bottomrule', '\\end{tabular}']; escreve('tab_backtest_metodos', L)

    # --- critério de marcação (c)
    MA = _apl('marcacao'); M0 = MA[MA.metodo.fillna('') != mc.FALTA_CADASTRO].copy(); MK = M0[M0.degrau.notna()]
    d1 = M0[M0.degrau == '1']; ativo = lambda v: int(sum(mc.mercado_ativo(a_, b_, min_volume=v) for a_, b_ in zip(d1.dias_extra, d1.volume_extra)))
    mud = M0[M0.nivel_cpc46.notna() & (M0.nivel_cpc46 != M0.nivel_cpc46_com_intragrupo)]
    NG = pd.read_parquet(f'{H}/marcacao_negocios_{DATA}.parquet'); NG = NG[(NG.data >= f'{mc.inicio_janela(DATA, mc.N_DIAS):%Y-%m-%d}') & (NG.data <= DATA)]      # só a contagem de dias da janela
    pg = mc.intragrupo_por_tipo(pd.read_parquet(f'{H}/negocios_b3.parquet'), DATA).set_index('tipo').pct_intragrupo      # definição única, a mesma do laudo
    DG = _apl('marcacao_distribuicao'); DG.columns = ['degrau', 'n1', 'n2', 'n3', 'sn', 'total']
    tot = DG[DG.degrau == 'total'].iloc[0]; nmarc = int(tot.total - tot.sn)
    B3SC = _apl('marcacao_distribuicao_b3_sem_cadastro'); b3 = dict(zip(B3SC.iloc[:, 0], B3SC.iloc[:, 1]))
    ipe_ = M0[M0.degrau == 'D'].default_origem.value_counts()
    PR = _apl('premio_isencao'); PM = _apl('premio_isencao_mudancas')
    g6 = M0[M0.degrau == '6g']
    for k, v in dict(
            ApMinDias=pq(100 * mc.MIN_DIAS_NEG), ApMinVol=nq(mc.MIN_VOLUME / 1e6), ApVolBaixo=nq(mc.VOLUMES_SENSIBILIDADE[0] / 1e6), ApVolAlto=nq(mc.VOLUMES_SENSIBILIDADE[2] / 1e6),
            ApNAtivoBaixo=ativo(mc.VOLUMES_SENSIBILIDADE[0]), ApNAtivoBase=ativo(mc.VOLUMES_SENSIBILIDADE[1]), ApNAtivoAlto=ativo(mc.VOLUMES_SENSIBILIDADE[2]),
            ApNDiasJanela=mc.N_DIAS, ApFiltroBp=nq(mc.FILTRO_BP), ApMinNeg=mc.MIN_NEGOCIOS, ApNMudaNivel=len(mud), ApNDegUm=len(d1),
            ApIntraCRA=pc3(pg.get('CRA', np.nan)), ApIntraCRI=pc3(pg.get('CRI', np.nan)), ApIntraDEB=pc3(pg.get('DEB', np.nan)),
            ApPuMin=pq(100 * mc.PU_MIN_CONFIRMA), ApDuSnd=mc.DU_MIN_SND, ApRecPadrao=pq(100 * mc.RECUPERACAO_PADRAO), ApNDefault=int((M0.degrau == 'D').sum()), ApNDefIpe=int(ipe_.get('IPE', 0)),
            ApNDefIpeSnd=int(ipe_.get('IPE+SND', 0)), ApNDefSnd=int(ipe_.get('SND', 0)), ApNAlertaSnd=int(M0.alerta_snd.sum()), ApNDefSemMarc=int(M0.metodo.fillna('').str.contains('default sem negócios').sum()),
            ApMinCelula=mc.MIN_PREMIO, ApMinTrib=mc.MIN_TRIBUTADOS, ApNCelPremio=len(PR), ApNCelValida=int(PR.valido.sum()), ApNCelNaoNula=int((PR.premio_bps != 0).sum()),
            ApNCelBrutoPos=int(PR.bruto_positivo.sum()), ApPremioDI=PR.premio_bps.min(), ApPremioBrutoDI=PR.premio_bruto_bps.max(),
            ApMaxTribIPCA=int(PR[PR.grupo == 'IPCA'].n_tributado.max()), ApMinIsIPCA=int(PR[PR.grupo == 'IPCA'].n_isento.min()), ApNMudaPremio=int((PM.premio_isencao_bps != 0).sum()),
            ApNSeis=len(g6), ApMinCelCurva=mc.MIN_CELULA, ApCompGrau=mc.FAIXA_GRAU, ApCompDur=nq(mc.FAIXA_DURATION), ApCompMin=mc.MIN_COMPARAVEIS, ApNMarcaveis=int(tot.total), ApNMarcados=nmarc, ApNSemMarc=int(tot.sn), ApNNivelUm=int(tot.n1), ApNNivelDois=int(tot.n2), ApNNivelTres=int(tot.n3),
            ApPctNivelUm=pc3(100 * tot.n1 / nmarc), ApPctNivelDois=pc3(100 * tot.n2 / nmarc), ApPctNivelTres=pc3(100 * tot.n3 / nmarc),
            ApNBTresCriCra=int(b3.get('CRI/CRA', 0)), ApNBTresDeb=int(b3.get('debênture', 0)),
            ApNSemIndexador=int(M0.metodo.fillna('').str.contains('indexador não precificado').sum())).items(): put(k, v)

    # tabela dos degraus (texto) e distribuição degrau × nível
    DEGR = [('1', 'Negócios extragrupo do papel na janela', 'Média ponderada pelo volume, com filtro e mínimo de negócios', '1 em mercado ativo, senão 2'),
            ('2', 'Taxa indicativa da ANBIMA', 'Taxa do dia, convertida em PU pelo fluxo', '2'),
            ('2b', 'Negócios intragrupo do papel', 'Só sem indicativa, com filtro contra a curva do emissor', '2'),
            ('3', 'Mesmo emissor', 'Outros papéis do emissor, interpolados na duration', '2'),
            ('4', 'Comparáveis e modelo', 'Pesos pelo inverso do erro quadrático do backtest', '3'),
            ('5', 'Modelo', 'PD implícita de mercado e prêmio de liquidez', '3'),
            ('6', 'Curva de spread por rating, setor e duration', 'Mediana da célula, calibrada nos critérios 1 a 3', '3'),
            ('6g', 'Curva genérica, só duration', 'Mesma curva sem rating nem setor', '3'),
            ('D', 'Papel em default formal', 'PU dos negócios do papel, do mesmo emissor ou recuperação padrão', '3')]
    L = ['\\begin{tabular}{lp{4.4cm}p{5.0cm}p{2.9cm}}', '\\toprule', 'Critério & Fonte do preço & Forma & Nível CPC 46 \\\\', '\\midrule']
    L += [f'{a_} & {b_} & {c_} & {d_} \\\\' for a_, b_, c_, d_ in DEGR]; L += ['\\bottomrule', '\\end{tabular}']; escreve('tab_degraus', L)
    L = ['\\begin{tabular}{p{6.2cm}rrrrr}', '\\toprule', 'Critério & Nível 1 & Nível 2 & Nível 3 & Sem nível & Total \\\\', '\\midrule']
    for r_ in DG.itertuples():
        if r_.degrau == 'total': L.append('\\midrule')
        nm_ = 'Total' if r_.degrau == 'total' else esc(r_.degrau).replace('sem marcação: ', 'Sem marcação, ')
        nm_ = re.sub(r'^\((\w+)\) ', lambda m_: f'({m_.group(1)}) ', nm_)
        L.append(f'{nm_} & {r_.n1} & {r_.n2} & {r_.n3} & {r_.sn} & {r_.total} \\\\')
    L += ['\\bottomrule', '\\end{tabular}']; escreve('tab_distribuicao', L)

    # backtest do filtro/degrau: intragrupo × extragrupo × indicativa
    BI = _apl('backtest_intragrupo'); BI = BI[(BI.alvo.str.startswith('negócio extragrupo')) & (BI.amostra == 'comum')]
    ROT_BI = [('(i)', 'Só negócios extragrupo'), ('(ii)', 'Só negócios intragrupo'), ('(iii)', 'Indicativa da ANBIMA da véspera'), ('(iv)', 'Todos os negócios')]
    # '(iii)' casa só a indicativa da véspera ('(iii b)' é a do próprio dia)
    bi = lambda cl, p_: BI[(BI.classe == cl) & (BI.preco.str.startswith(p_ + ' ') | (BI.preco == p_))].iloc[0]
    L = ['\\begin{tabular}{lrrrrrr}', '\\toprule', ' & \\multicolumn{3}{c}{Isentos} & \\multicolumn{3}{c}{Tributados} \\\\', '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
         'Preço usado na previsão & $n$ & Mediana (bp) & P90 (bp) & $n$ & Mediana (bp) & P90 (bp) \\\\', '\\midrule']
    for p_, nm_ in ROT_BI:
        a_, b_ = bi('isento', p_), bi('tributado', p_)
        L.append(f'{nm_} & {a_.n} & {n3(a_.mediana_abs_bp)} & {n3(a_.p90_abs_bp)} & {b_.n} & {n3(b_.mediana_abs_bp)} & {n3(b_.p90_abs_bp)} \\\\')
    L += ['\\bottomrule', '\\end{tabular}']; escreve('tab_bt_intragrupo', L)
    for k, v in dict(ApBiExtraIs=bi('isento', '(i)').mediana_abs_bp, ApBiIntraIs=bi('isento', '(ii)').mediana_abs_bp, ApBiExtraTr=bi('tributado', '(i)').mediana_abs_bp, ApBiIntraTr=bi('tributado', '(ii)').mediana_abs_bp,
                     ApBiExtraIsP=bi('isento', '(i)').p90_abs_bp, ApBiIntraIsP=bi('isento', '(ii)').p90_abs_bp, ApBiIndIs=bi('isento', '(iii)').mediana_abs_bp, ApBiIndTr=bi('tributado', '(iii)').mediana_abs_bp,
                     ApBiNIs=int(bi('isento', '(i)').n), ApBiNTr=int(bi('tributado', '(i)').n)).items(): put(k, v)

    # backtest da hierarquia por classe
    BH = _apl('backtest_hierarquia_resumo'); BH = BH[(BH.amostra == 'cobertura própria') & (BH.corte == 'total')]
    bh = lambda cl, mt: BH[(BH.classe == cl) & (BH.metodo == mt)].iloc[0]
    ROT_BH = [('(a) mesmo emissor', 'Mesmo emissor (critério 3)'), ('(b) comparáveis com filtro', 'Comparáveis com filtro'), ('(c) modelo', 'Modelo'), ('(4) combinação b + c', 'Combinação b + c (critério 4)'),
              ('(6) curva de spread', 'Curva de spread (critério 6)'), ('hierarquia a partir do degrau 3', 'Hierarquia, critérios 3 a 6')]
    L = ['\\begin{tabular}{lrrrrrr}', '\\toprule', ' & \\multicolumn{3}{c}{Tributados} & \\multicolumn{3}{c}{Isentos} \\\\', '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
         'Método & $n$ & Mediana (bp) & P90 (bp) & $n$ & Mediana (bp) & P90 (bp) \\\\', '\\midrule']
    for mt, nm_ in ROT_BH:
        t_, i_ = bh('tributado', mt), bh('isento', mt)
        L.append(f'{nm_} & {t_.n} & {n3(t_.mediana_abs_bp)} & {n3(t_.p90_abs_bp)} & {i_.n} & {n3(i_.mediana_abs_bp)} & {n3(i_.p90_abs_bp)} \\\\')
    L += ['\\bottomrule', '\\end{tabular}']; escreve('tab_bt_hierarquia', L)
    for k, v in dict(ApHierMedTr=bh('tributado', 'hierarquia a partir do degrau 3').mediana_abs_bp, ApHierPTr=bh('tributado', 'hierarquia a partir do degrau 3').p90_abs_bp,
                     ApHierMedIs=bh('isento', 'hierarquia a partir do degrau 3').mediana_abs_bp, ApHierPIs=bh('isento', 'hierarquia a partir do degrau 3').p90_abs_bp,
                     ApSeisMedTr=bh('tributado', '(6) curva de spread').mediana_abs_bp, ApSeisMedIs=bh('isento', '(6) curva de spread').mediana_abs_bp,
                     ApSeisPIs=bh('isento', '(6) curva de spread').p90_abs_bp, ApModMedIs=bh('isento', '(c) modelo').mediana_abs_bp, ApModMedTr=bh('tributado', '(c) modelo').mediana_abs_bp,
                     ApEmiMedTr=bh('tributado', '(a) mesmo emissor').mediana_abs_bp, ApEmiMedIs=bh('isento', '(a) mesmo emissor').mediana_abs_bp).items(): put(k, v)

    # controles (d): desvio contra a curva do emissor e emissão implícita; exemplo de CRI isento no degrau 3
    ctr = M0[M0.desvio_emissor_bps.notna()]; emi = M0[M0.emissao_implicita.notna()]
    ex = M0[(M0.degrau == '3') & (M0.tipo == 'CRI/CRA') & (M0.classe == 'isento') & ~M0.papel.str.startswith('CRA') & M0.emissao_cadastro.notna() & M0.emissao_implicita.notna()].copy()
    ex['adif'] = ex.dif_emissao_pp.abs(); ex = ex.sort_values(['n_emissor', 'adif', 'papel'], ascending=[False, True, True]).iloc[0]
    un_ex = {'%DI': '\\% do DI', 'DI+': '\\% a.a. acima do DI', 'IPCA+': '\\% a.a. acima do IPCA', 'PRE': '\\% a.a.'}[ex.indexador]
    for k, v in dict(ApExUnidade=un_ex, ApNDesvio=len(ctr), ApNDesvioAcima=int(ctr.flag_desvio_emissor.astype(bool).sum()), ApNEmissao=len(emi), ApNEmissaoDiv=int(emi.flag_emissao.astype(bool).sum()),
                     ApTolEmiDI=nq(mc.TOL_EMISSAO['%DI']), ApTolEmiOut=nq(mc.TOL_EMISSAO['IPCA+'] * 100), ApDurMinEmi=mc.DUR_MIN_EMISSAO,
                     ApExPapel=esc(ex.papel), ApExEmissor=esc(ex.emissor), ApExIndexador=esc(ex.indexador),
                     ApExDur=ex.duration, ApExNEmi=int(ex.n_emissor), ApExSpread=ex.spread_bps, ApExTaxa=ex.taxa_pct, ApExPctPar=ex.pct_par, ApExEmiImp=ex.emissao_implicita, ApExEmiCad=ex.emissao_cadastro,
                     ApExDif=ex.dif_emissao_pp, ApExDesvio=ex.desvio_emissor_bps, ApExPNoventa=ex.p90_emissor_bps).items(): put(k, v)
    L = ['\\begin{tabular}{lr}', '\\toprule', 'Grandeza & Valor \\\\', '\\midrule',
         f'Papel (emissor) & {esc(ex.papel)} ({esc(ex.emissor)}) \\\\',
         f'Indexador, duration (anos) & {esc(ex.indexador)}, {n3(ex.duration)} \\\\', f'Papéis do emissor na curva (critério 3) & {int(ex.n_emissor)} \\\\',
         f'Spread marcado (bp) & {n3(ex.spread_bps)} \\\\', f'Taxa de mercado ({un_ex}) & {n3(ex.taxa_pct)} \\\\', f'PU em \\% do PU par & {n3(ex.pct_par)} \\\\',
         f'Emissão implícita ({un_ex}) & {n3(ex.emissao_implicita)} \\\\', f'Taxa de emissão do cadastro ({un_ex}) & {n3(ex.emissao_cadastro)} \\\\',
         f'Diferença (p.p.) & {m3(ex.dif_emissao_pp).replace("{,}", ",")} \\\\', f'Desvio contra a curva do emissor (bp) & {m3(ex.desvio_emissor_bps).replace("{,}", ",")} \\\\',
         f'P90 do erro do critério 3 na classe (bp) & {n3(ex.p90_emissor_bps)} \\\\', '\\bottomrule', '\\end{tabular}']
    escreve('tab_exemplo_cri', L)

    # PLA
    PL = _apl('pla_resumo'); PLd = pd.read_csv(f'{H}/pla_{DATA}.csv'); SEM = _apl('consistencia_semaforo')
    dias_pla = int(re.search(r'\((\d+) dias', SEM[SEM.meta.str.startswith('PLA')].meta.iloc[0]).group(1))
    pl_ = lambda cl, cr, me='reavaliação completa': PL[(PL.nivel == cl) & (PL.corte == cr) & (PL.metodo == me) & (PL.amostra == 'todos os pares')].iloc[0]
    pt_ = pl_('papel-dia', 'total'); ps_ = pl_('papel-dia', 'total', 'sensibilidades')
    for k, v in dict(ApPlaN=int(pt_.n), ApPlaSpear=pt_.spearman, ApPlaKs=pt_.ks, ApPlaDias=dias_pla, ApPlaVar=int(PLd.data.nunique()), ApPlaMinDias=cons.PLA_MIN_DIAS,
                     ApPlaSpVerde=m3(cons.PLA_SPEARMAN[0]), ApPlaSpVerm=m3(cons.PLA_SPEARMAN[1]), ApPlaKsVerde=m3(cons.PLA_KS[0]), ApPlaKsVerm=m3(cons.PLA_KS[1]),
                     ApPlaSpearSens=ps_.spearman, ApPlaKsSens=ps_.ks, ApPlaResid=pt_.mediana_abs_residuo_bp).items(): put(k, v)
    L = ['\\begin{tabular}{lrrrrr}', '\\toprule', ' & & \\multicolumn{2}{c}{Reavaliação completa} & \\multicolumn{2}{c}{Sensibilidades} \\\\', '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}',
         'Corte (papel-dia) & $n$ & Spearman & KS & Spearman & KS \\\\', '\\midrule']
    for cr, nm_ in (('todos', 'Total'), ('DI+', 'DI+'), ('IPCA+', 'IPCA+'), ('PRE', 'Prefixados')):
        a_ = pl_('papel-dia', 'total' if cr == 'todos' else 'indexador', 'reavaliação completa') if cr == 'todos' else PL[(PL.nivel == 'papel-dia') & (PL.corte == 'indexador') & (PL.grupo == cr) & (PL.metodo == 'reavaliação completa') & (PL.amostra == 'todos os pares')].iloc[0]
        b_ = ps_ if cr == 'todos' else PL[(PL.nivel == 'papel-dia') & (PL.corte == 'indexador') & (PL.grupo == cr) & (PL.metodo == 'sensibilidades') & (PL.amostra == 'todos os pares')].iloc[0]
        L.append(f'{nm_} & {int(a_.n)} & {n3(a_.spearman)} & {n3(a_.ks)} & {n3(b_.spearman)} & {n3(b_.ks)} \\\\')
    L += ['\\bottomrule', '\\end{tabular}']; escreve('tab_pla', L)

    # histórico curto (limitações)
    an = lambda f_: pd.read_parquet(f'{H}/{f_}.parquet'); dn = lambda d_: int((pd.to_datetime(d_.data) <= pd.Timestamp(DATA)).pipe(lambda m_: d_.data[m_].nunique()))
    for k, v in dict(ApDiasNeg=dn(an('negocios_b3')), ApDiasAnbDeb=dn(an('anbima_debentures')), ApDiasAnbCri=dn(an('anbima_cri_cra')), ApDiasEmpJanela=int(NG.data.nunique())).items(): put(k, v)

# ------------------------------------------------------------------ relatório semanal: resultados de PD e de pricing (macros \stRl..., tabelas tab_rl_*)
if _have_ap:
    import migracao as _mg, glob as _gl
    from aplicacoes import preco as _pr
    esc_g = _mg.carrega_escala(); rot_g = _mg.rotulos(esc_g)
    A['grau'] = _mg.edf_para_grau(A.EDF.values, esc_g)
    curto = lambda s_, n_=34: (lambda t_: t_ if len(t_) <= n_ else t_[:n_ - 1].rstrip(' .,') + '.')(titulo(str(s_)) if str(s_).isupper() else str(s_))
    TOK = {'rec_extrajudicial': 'recuperação extrajudicial', 'pedido_rj': 'pedido de recuperação judicial', 'vencimento_antecipado': 'vencimento antecipado', 'falencia': 'falência', 'chapter_11': 'Chapter 11', 'deferimento_rj': 'deferimento de recuperação judicial'}
    def dmy(t_):
        t_ = re.sub(r'(\d{4})-(\d{2})-(\d{2})', r'\3/\2/\1', str(t_))
        for a_, b_ in TOK.items(): t_ = t_.replace(a_, b_)
        t_ = re.sub(r'a (\d+\.\d+)%', lambda m_: 'a ' + n3(float(m_.group(1))) + '%', t_)
        return t_.replace('não liquidado(a)', 'não liquidado')
    pp = lambda x_: m3(100 * x_)                       # variação de probabilidade em pontos percentuais

    # --- EDF por grau e por setor
    L = ['\\begin{tabular}{lrrrrrr}', '\\toprule', 'Rating & EDF de (\\%) & EDF até (\\%) & $n$ & Parte (\\%) & DD mediano & PD$_{RW}$ mediana (\\%) \\\\', '\\midrule']
    for r_ in esc_g.itertuples():
        x_ = A[A.grau == r_.grau]
        L.append(f'{r_.grau} & {pl(r_.edf_min)[:-2]} & {pl(r_.edf_max)[:-2]} & {len(x_)} & {m3(100 * len(x_) / len(A))} & {n3(x_.DD.median())} & {pl(x_.PD_RW.median())[:-2]} \\\\')
    L += ['\\midrule', f'Total & & & {len(A)} & 100{{,}}000 & {n3(A.DD.median())} & {pl(A.PD_RW.median())[:-2]} \\\\', '\\bottomrule', '\\end{tabular}']; escreve('tab_rl_graus', L)
    gset = A.groupby('setor_c').filter(lambda d_: len(d_) >= 5).groupby('setor_c').agg(n=('cnpj', 'size'), edf=('EDF', 'median'), rn=('PD_RN', 'median'), dd=('DD', 'median')).sort_values('edf', ascending=False).head(15)
    L = ['\\begin{tabular}{lrrrr}', '\\toprule', 'Setor (CVM) & $n$ & EDF mediana (\\%) & PD$_{RN}$ mediana (\\%) & DD mediano \\\\', '\\midrule']
    L += [f'{esc(s_)} & {int(e_.n)} & {pl(e_.edf)[:-2]} & {pl(e_.rn)[:-2]} & {n3(e_.dd)} \\\\' for s_, e_ in gset.iterrows()]
    L += ['\\bottomrule', '\\end{tabular}']; escreve('tab_rl_setores', L)
    T20 = A.sort_values(['EDF', 'PD_RN'], ascending=False).head(20)
    L = ['\\begin{tabular}{rllrrrrr}', '\\toprule', '\\# & Companhia & Ticker & Rating & DD & EDF (\\%) & PD$_{RW}$ (\\%) & PD$_{RN}$ (\\%) \\\\', '\\midrule']
    L += [f'{i_} & {esc(curto(e_.nome))} & {e_.ticker} & {e_.grau} & {n3(e_.DD)} & {pl(e_.EDF)[:-2]} & {pl(e_.PD_RW)[:-2]} & {pl(e_.PD_RN)[:-2]} \\\\' for i_, e_ in enumerate(T20.itertuples(), 1)]
    L += ['\\bottomrule', '\\end{tabular}']; escreve('tab_rl_top20', L)

    # --- variação da EDF contra a rodada de cinco dias úteis antes (ou a mais antiga com EDF)
    ds_ = sorted(re.search(r'resultado_(\d{4}-\d{2}-\d{2})\.csv$', f_).group(1) for f_ in _gl.glob(f'{H}/resultado_????-??-??.csv') if not os.path.basename(f_).startswith('ref_'))
    ds_todas = ds_
    ds_ = [d_ for d_ in ds_ if d_ < DATA and 'EDF' in pd.read_csv(f'{H}/resultado_{d_}.csv', nrows=1).columns]
    alvo_ = str(np.busday_offset(np.datetime64(DATA), -5, roll='backward', holidays=_pr.FERIADOS))
    ref_ = max([d_ for d_ in ds_ if d_ <= alvo_] or [min(ds_)]) if ds_ else None
    if ref_:
        Rr = pd.read_csv(f'{H}/resultado_{ref_}.csv', dtype={'cnpj': str}); Rr = Rr[Rr.status == 'analisada'].drop_duplicates('cnpj').set_index('cnpj').EDF
        V_ = A.assign(edf_ref=A.cnpj.map(Rr)).dropna(subset=['edf_ref', 'EDF']); V_['d'] = V_.EDF - V_.edf_ref
        V_['grau_ref'] = _mg.edf_para_grau(V_.edf_ref.values, esc_g)
        frase_ref = (f'A comparação usa a rodada de {data_longa(ref_)}, de cinco dias úteis antes.' if ref_ == alvo_ else
                     f'Não há rodada com EDF em {data_longa(alvo_)}, de cinco dias úteis antes, e a comparação usa a mais antiga disponível, de {data_longa(ref_)}.')
        for k, v in dict(RlFraseRef=frase_ref, RlDataRef=data_longa(ref_), RlNComp=len(V_), RlNPioraram=int((V_.d > 0).sum()), RlNMelhoraram=int((V_.d < 0).sum()),
                         RlNGrauPior=int((V_.grau.map(rot_g.index) > V_.grau_ref.map(rot_g.index)).sum()), RlNGrauMelhor=int((V_.grau.map(rot_g.index) < V_.grau_ref.map(rot_g.index)).sum()),
                         RlMedDelta=pp(V_.d.median())).items(): put(k, v)
        def tab_var(nome_, x_):
            L = ['\\begin{tabular}{llrrrl}', '\\toprule', 'Companhia & Ticker & EDF anterior (\\%) & EDF atual (\\%) & Variação (p.p.) & Rating \\\\', '\\midrule']
            L += [f'{esc(curto(e_.nome, 30))} & {e_.ticker} & {pl(e_.edf_ref)[:-2]} & {pl(e_.EDF)[:-2]} & {pp(e_.d)} & {e_.grau_ref}$\\to${e_.grau} \\\\' for e_ in x_.itertuples()]
            L += ['\\bottomrule', '\\end{tabular}']; escreve(nome_, L)
        P_ = V_.sort_values('d', ascending=False).head(10); tab_var('tab_rl_pioras', P_); tab_var('tab_rl_melhoras', V_.sort_values('d').head(10))
        for i_, sf in enumerate(('Um', 'Dois', 'Tres')):
            e_ = P_.iloc[i_]; put('RlPior' + sf, esc(curto(e_.nome, 70))); put('RlPior' + sf + 'Tk', e_.ticker); put('RlPior' + sf + 'D', pp(e_.d)); put('RlPior' + sf + 'Para', pl(e_.EDF))
        e_ = V_.sort_values('d').iloc[0]; put('RlMelhorUm', esc(curto(e_.nome, 70))); put('RlMelhorUmD', pp(e_.d))
    # --- PD real e neutra ao risco, só o essencial
    for k, v in dict(RlMedPdRw=pl(A.PD_RW.median()), RlMedEdf=pl(A.EDF.median()), RlMediaEdf=pl(A.EDF.mean()), RlRazaoRnRw=(A.PD_RN / A.PD_RW).median(),
                     RlGrauAlto=rot_g[-2], RlNGrauAlto=int((A.grau == rot_g[-2]).sum()), RlPctGrauAlto=pc3(100 * (A.grau == rot_g[-2]).mean()), RlNEdfBaixa=int((A.edf_dd_baixo.fillna(False).astype(bool)).sum())).items(): put(k, v)
    # --- eventos de crédito dos últimos doze meses (até 20 linhas, os mais recentes)
    rot_ev = dict(TIPOS_EV); porcnpj = A.drop_duplicates('cnpj').set_index('cnpj'); todos = R.drop_duplicates('cnpj').set_index('cnpj')
    L = ['\\begin{tabular}{llllrr}', '\\toprule', 'Companhia & Ticker & Data & Tipo & EDF (\\%) & PD$_{RN}$ (\\%) \\\\', '\\midrule']
    for e_ in DEF12.head(20).itertuples():
        r_ = porcnpj.loc[e_.cnpj] if e_.cnpj in porcnpj.index else None
        nm_ = nome(todos.loc[e_.cnpj]) if e_.cnpj in todos.index else titulo(re.sub(r'\s*-?\s*EM RECUPERA[ÇC][ÃA]O (JUDICIAL|EXTRAJUDICIAL)', '', str(_nomes_ev.get(e_.cnpj, e_.cnpj)), flags=re.I).strip(' -'))
        tk_ = r_.ticker if r_ is not None else (todos.loc[e_.cnpj].ticker if e_.cnpj in todos.index and isinstance(todos.loc[e_.cnpj].ticker, str) else '--')
        L.append(f'{esc(curto(nm_, 34))} & {tk_} & {e_.data_evento:%d/%m/%Y} & {rot_ev[e_.tipo]} & {pl(r_.EDF)[:-2] if r_ is not None else "--"} & {pl(r_.PD_RN)[:-2] if r_ is not None else "--"} \\\\')
    if not len(DEF12): L.append('\\multicolumn{6}{c}{Nenhum default nos últimos 12 meses.} \\\\')
    L += ['\\bottomrule', '\\end{tabular}']; escreve('tab_rl_eventos', L)
    # --- curvas por grau (companhias do KMV, spread de crédito mais prêmio de liquidez do DI, quirografária)
    CK = CC[CC.cnpj.isin(A.cnpj) & (CC.grau != 'D')].copy(); CK['s'] = 1e4 * (CK.spread_quirografaria + CK.l_di)
    L = ['\\begin{tabular}{lrrrrr}', '\\toprule', 'Rating & Emissores & $\\PD_P$ em 1 ano (\\%) & Spread 1 ano (bp) & Spread 3 anos (bp) & Spread 5 anos (bp) \\\\', '\\midrule']
    for g_ in rot_g[:-1]:
        x_ = CK[CK.grau == g_]
        if not len(x_): continue
        L.append(f"{g_} & {x_.cnpj.nunique()} & {pl(x_[x_['T'] == 1].cpd_p_efetiva.median())[:-2]} & " + ' & '.join(n3(x_[x_['T'] == t_].s.median()) for t_ in (1, 3, 5)) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}']; escreve('tab_rl_curvas', L)
    # --- papéis em default (D) e em alerta_snd
    D_ = M0[M0.degrau == 'D'].sort_values(['emissor', 'papel'])
    L = ['\\begin{tabular}{llllr}', '\\toprule', 'Papel & Emissor & Origem & Evento e data & \\% do par \\\\', '\\midrule']
    L += [f"{esc(e_.papel)} & {esc(curto(e_.emissor, 22))} & {esc(e_.default_origem)} & {esc(dmy(str(e_.default_evento).replace('IPE: ', '').replace('SND: ', '').split(';')[0]))} & {n3(e_.pct_par)} \\\\" for e_ in D_.itertuples()]
    L += ['\\bottomrule', '\\end{tabular}']; escreve('tab_rl_default', L)
    AL_ = M0[M0.alerta_snd.astype(bool)].sort_values(['emissor', 'papel'])
    L = ['\\begin{tabular}{llp{7.2cm}}', '\\toprule', 'Papel & Emissor & Evento do SND e data \\\\', '\\midrule']
    L += [f"{esc(e_.papel)} & {esc(curto(e_.emissor, 28))} & {esc(dmy(str(e_.alerta_snd_evento).replace('SND: ', '')))} \\\\" for e_ in AL_.itertuples()]
    L += ['\\bottomrule', '\\end{tabular}']; escreve('tab_rl_alerta', L)
    # --- maiores desvios contra a curva do emissor
    DV_ = M0[M0.desvio_emissor_bps.notna()].assign(ad=lambda d_: d_.desvio_emissor_bps.abs()).sort_values('ad', ascending=False).head(20)
    L = ['\\begin{tabular}{llllrrr}', '\\toprule', 'Papel & Emissor & Critério & Classe & Spread (bp) & Desvio (bp) & P90 (bp) \\\\', '\\midrule']
    L += [f"{esc(e_.papel)} & {esc(curto(e_.emissor, 26))} & {e_.degrau} & {e_.classe} & {m3(e_.spread_bps).replace('{,}', ',')} & {m3(e_.desvio_emissor_bps).replace('{,}', ',')} & {n3(e_.p90_emissor_bps)} \\\\" for e_ in DV_.itertuples()]
    L += ['\\bottomrule', '\\end{tabular}']; escreve('tab_rl_desvios', L)
    for k, v in dict(RlMaiorDesvio=DV_.desvio_emissor_bps.iloc[0], RlMaiorDesvioPapel=esc(DV_.papel.iloc[0]), RlNDesvioTres=int(((M0.degrau == '3') & M0.flag_desvio_emissor.astype(bool)).sum())).items(): put(k, v)
    # --- fontes e cobertura da coleta diária
    FT = pd.read_csv(f'{H}/fontes_{DATA}.csv')
    L = ['\\begin{tabular}{llrrl}', '\\toprule', 'Fonte & Situação & Data do dado & Defasagem (dias) & Criticidade \\\\', '\\midrule']
    L += [f"{esc(e_.fonte)} & {esc(e_.status)} & {dmy(e_.data_dado)} & {e_.defasagem} {e_.unidade} & {esc(e_.criticidade)} \\\\" for e_ in FT.itertuples()]
    L += ['\\bottomrule', '\\end{tabular}']; escreve('tab_rl_fontes', L)
    put('RlNFontes', len(FT)); put('RlNContingencia', int((FT.status != 'ok').sum()))
    cob = [('Rodadas do KMV (resultado)', pd.Series(ds_todas)), ('Negócios da B3', an('negocios_b3').data), ('ANBIMA, debêntures', an('anbima_debentures').data), ('ANBIMA, CRI e CRA', an('anbima_cri_cra').data),
           ('ANBIMA, ETTJ', an('anbima_ettj').data), ('ANBIMA, títulos públicos', an('anbima_titulos_publicos').data), ('SND, eventos', an('snd_eventos').data)]
    L = ['\\begin{tabular}{lrrr}', '\\toprule', 'Fonte & Primeira data & Última data & Dias acumulados \\\\', '\\midrule']
    for nm_, s_ in cob:
        s_ = pd.to_datetime(s_); s_ = s_[s_ <= pd.Timestamp(DATA)]
        L.append(f'{nm_} & {s_.min():%d/%m/%Y} & {s_.max():%d/%m/%Y} & {s_.nunique()} \\\\')
    L += ['\\bottomrule', '\\end{tabular}']; escreve('tab_rl_coleta', L)

# nomes de macro: só letras e sem colisão
# nota automática da seção de dados: fontes em contingência na rodada (saida/historico/fontes_<data>.csv)
_fc = os.path.join(a.hist, f'fontes_{a.data}.csv')
_av = fontes.avisos(pd.read_csv(_fc)) if os.path.exists(_fc) else []
_tex = lambda t: ''.join('\\' + c if c in '&%$#_{}' else ' ' if c in '\\~^<>' else c for c in t)
M['NotaFontes'] = ('Nesta rodada, as seguintes fontes operaram em contingência, com o último dado gravado dentro da tolerância: ' + _tex('; '.join(x.split('; motivo:')[0] for x in _av)) + '.') if _av else ''
with open(f'{OUT}/tex/stats.tex', 'w', encoding='utf-8') as f:
    for k, v in M.items(): f.write(f'\\newcommand{{\\st{k}}}{{{v}}}\n')
json.dump(M, open(f'{OUT}/tex/stats.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)

# ------------------------------------------------------------------ tabelas
# construção da amostra
rot = {'sem cotação': 'Sem cotação no período (ticker deslistado ou desatualizado no FCA)', 'financeira': 'Instituições financeiras, seguradoras e holdings financeiras',
       'registro CVM cancelado': 'Registro na CVM cancelado', 'sem balanço': 'Sem demonstração financeira disponível', 'DP nulo': 'Ponto de default nulo'}
L = ['\\begin{tabular}{lr}', '\\toprule', 'Etapa & Companhias \\\\', '\\midrule', f'Companhias com ações em bolsa no FCA & {len(R)} \\\\']
for k, v in mot.items(): L.append(f'\\quad (--) {rot.get(k, esc(k))} & {v} \\\\')
L += ['\\midrule', f'Companhias analisadas & {len(A)} \\\\', '\\bottomrule', '\\end{tabular}']
open(f'{OUT}/tex/tab_amostra.tex', 'w', encoding='utf-8').write('\n'.join(L))

# métodos e tratamentos
fs = fl.str.split('; ').explode()
fs = fs[fs != ''].str.replace(r'\(\d+ pregões\)', '', regex=True).str.replace(r'\(\d{4}-\d{2}-\d{2}\)', '', regex=True).str.strip()
fc = fs.value_counts()
rotf = {'qtd ITR corrigida (escala ×10^k)': 'Quantidade de ações normalizada (escala $\\times 10^k$)', 'ilíquido': 'Ilíquida (negociada em menos de 80\\% dos pregões)',
        'qtd substituída pelo Yahoo (grupamento/escala pós-ITR)': 'Quantidade substituída pela do Yahoo (grupamento ou escala posterior ao balanço)',
        'preco_defasado': 'Sem negócio há mais de 10 pregões', 'emissão/conversão (sem confirmação de preço)': 'Emissão/conversão sem confirmação no preço',
        'RJ/falência (CVM)': 'Em recuperação judicial ou falência (cadastro CVM)', 'σ_V≈0: verificar dados': 'Solução iterativa com $\\sigma_V<0{,}050$',
        'ON sem cotação: preço PN': 'ON sem cotação (preço da PN)', 'solução degenerada → σ_V ingênua (Bharath-Shumway)': 'Solução degenerada: $\\sigma_V$ ingênua',
        'PN sem cotação: preço ON': 'PN sem cotação (preço da ON)', 'várias classes PN: preço da mais líquida': 'Várias classes PN (preço da mais líquida)',
        'emissão/conversão': 'Emissão/conversão com quebra de preço', 'fallback 2 eq.': 'Sistema de duas equações', 'E ≪ DP: σ_V ingênua (Bharath-Shumway)': '$E \\ll DP$: $\\sigma_V$ ingênua',
        'qtd sem validação externa': 'Quantidade sem validação externa', 'preço derivado da unit': 'Preço derivado da unit', 'grupamento/desdobramento': 'Grupamento/desdobramento',
        'σ_V > σ_E: inconsistente': '$\\sigma_V>\\sigma_E$ (recálculo)', 'reestruturação externa (Chapter 11)': 'Reestruturação no exterior (Chapter 11)',
        'trimestre de qtd descartado (erro de dado)': 'Trimestre de quantidade descartado', 'erro de preço removido': 'Cotações espúrias removidas (Hampel)',
        'quebra estrutural em V_t': 'Quebra estrutural em $V_t$'}
L = ['\\begin{tabular}{lr}', '\\toprule', 'Marcador & Companhias \\\\', '\\midrule']
for k, v in fc.items(): L.append(f'{rotf.get(k, esc(k))} & {v} \\\\')
L += ['\\bottomrule', '\\end{tabular}']
open(f'{OUT}/tex/tab_flags.tex', 'w', encoding='utf-8').write('\n'.join(L))

# setores
g = A.groupby('setor_c').agg(n=('cnpj', 'size'), dd=('DD', 'median'), rn=('PD_RN', 'median'), rnm=('PD_RN', 'mean'), rw=('PD_RW', 'median')).sort_values(['rn', 'n'], ascending=[False, False])
L = ['\\begin{tabular}{lrrrrr}', '\\toprule', 'Setor (CVM) & $n$ & DD med. & PD$_{RN}$ med. (\\%) & PD$_{RN}$ média (\\%) & PD$_{RW}$ med. (\\%) \\\\', '\\midrule']
for s, e in g.iterrows(): L.append(f'{esc(s)} & {int(e.n)} & {n3(e.dd)} & {pl(e.rn)} & {pl(e.rnm)} & {pl(e.rw)} \\\\')
L += ['\\midrule', f'Total & {len(A)} & {n3(A.DD.median())} & {pl(A.PD_RN.median())} & {pl(A.PD_RN.mean())} & {pl(A.PD_RW.median())} \\\\', '\\bottomrule', '\\end{tabular}']
open(f'{OUT}/tex/tab_setor.tex', 'w', encoding='utf-8').write('\n'.join(L))

# top 30
mk_ = lambda e: ('$^{a}$' if e.conhecido else '') + ('$^{b}$' if e.aviso else '')
L = ['\\begin{tabular}{rllrrrrrl}', '\\toprule', '\\# & Companhia & Ticker & DP/V & $\\sigma_V$ & DD & PD$_{RN}$ (\\%) & PD$_{RW}$ (\\%) & Método \\\\', '\\midrule']
for i, e in enumerate(t30.itertuples(), 1):
    L.append(f'{i} & {esc(e.nome)}{mk_(e)} & {e.ticker} & {n3(e.alavancagem_DP_V)} & {n3(e.sigma_V)} & {n3(e.DD)} & {pl(e.PD_RN)} & {pl(e.PD_RW)} & {e.metodo} \\\\')
L += ['\\bottomrule', '\\end{tabular}']
open(f'{OUT}/tex/tab_top30.tex', 'w', encoding='utf-8').write('\n'.join(L))

# consistência
L = ['\\begin{tabular}{lrrrr}', '\\toprule', 'Grupo & $n$ & DD med. & PD$_{RN}$ med. (\\%) & PD$_{RW}$ med. (\\%) \\\\', '\\midrule',
     f'RJ, falência ou estresse conhecido & {int(y.sum())} & {n3(A.DD[y].median())} & {pl(A.PD_RN[y].median())} & {pl(A.PD_RW[y].median())} \\\\',
     f'Demais & {int((~y).sum())} & {n3(A.DD[~y].median())} & {pl(A.PD_RN[~y].median())} & {pl(A.PD_RW[~y].median())} \\\\', '\\midrule',
     f'AUC (separação entre os grupos) & & & {M["AucRn"]} & {M["AucRw"]} \\\\', '\\bottomrule', '\\end{tabular}']
open(f'{OUT}/tex/tab_sanidade.tex', 'w', encoding='utf-8').write('\n'.join(L))
kc = A[A.conhecido].sort_values('PD_RN', ascending=False)
L = ['\\begin{tabular}{llrrrl}', '\\toprule', 'Companhia & Ticker & DD & PD$_{RN}$ (\\%) & Percentil & Situação \\\\', '\\midrule']
for e in kc.itertuples():
    pct = (A.PD_RN <= e.PD_RN).mean()
    sit = 'RJ/falência' if 'RJ/falência' in str(e.flags) else ('Chapter 11' if 'Chapter 11' in str(e.flags) else 'estresse conhecido')
    if 'EXTRAJUDICIAL' in str(e.situacao_emissor): sit = 'rec. extrajudicial'
    L.append(f'{esc(e.nome)} & {e.ticker} & {n3(e.DD)} & {pl(e.PD_RN)} & {n3(pct)} & {sit} \\\\')
L += ['\\bottomrule', '\\end{tabular}']
open(f'{OUT}/tex/tab_conhecidos.tex', 'w', encoding='utf-8').write('\n'.join(L))

# eventos de crédito: contagem por tipo e ano e defaults dos últimos 12 meses
cnt = DEF.assign(ano=DEF.data_evento.dt.year).groupby(['ano', 'tipo']).size().unstack(fill_value=0).reindex(columns=[t for t, _ in TIPOS_EV], fill_value=0)
cnt = cnt.reindex(range(int(cnt.index.min()), int(cnt.index.max()) + 1), fill_value=0) if len(cnt) else cnt
L = ['\\begin{tabular}{l' + 'r' * (len(TIPOS_EV) + 1) + '}', '\\toprule', 'Ano & ' + ' & '.join(r for _, r in TIPOS_EV) + ' & Total \\\\', '\\midrule']
for ano, e in cnt.iterrows(): L.append(f'{ano} & ' + ' & '.join(str(int(e[t])) for t, _ in TIPOS_EV) + f' & {int(e.sum())} \\\\')
L += ['\\midrule', 'Total & ' + ' & '.join(str(int(cnt[t].sum())) for t, _ in TIPOS_EV) + f' & {int(cnt.values.sum())} \\\\', '\\bottomrule', '\\end{tabular}']
open(f'{OUT}/tex/tab_eventos_ano.tex', 'w', encoding='utf-8').write('\n'.join(L))
rot_ev = dict(TIPOS_EV); porcnpj = A.drop_duplicates('cnpj').set_index('cnpj'); todos = R.drop_duplicates('cnpj').set_index('cnpj')
L = ['\\begin{tabular}{llllrr}', '\\toprule', 'Companhia & Ticker & Data & Tipo & PD$_{RN}$ (\\%) & PD$_{RW}$ (\\%) \\\\', '\\midrule']
for e in DEF12.itertuples():
    r_ = porcnpj.loc[e.cnpj] if e.cnpj in porcnpj.index else None
    nm = nome(todos.loc[e.cnpj]) if e.cnpj in todos.index else titulo(re.sub(r'\s*-?\s*EM RECUPERA[ÇC][ÃA]O (JUDICIAL|EXTRAJUDICIAL)', '', str(_nomes_ev.get(e.cnpj, e.cnpj)), flags=re.I).strip(' -'))
    tk = r_.ticker if r_ is not None else (todos.loc[e.cnpj].ticker if e.cnpj in todos.index and isinstance(todos.loc[e.cnpj].ticker, str) else '--')
    L.append(f'{esc(nm)} & {tk} & {e.data_evento:%d/%m/%Y} & {rot_ev[e.tipo]} & {pl(r_.PD_RN) if r_ is not None else "--"} & {pl(r_.PD_RW) if r_ is not None else "--"} \\\\')
if not len(DEF12): L.append('\\multicolumn{6}{c}{Nenhum default nos últimos 12 meses.} \\\\')
L += ['\\bottomrule', '\\end{tabular}']
open(f'{OUT}/tex/tab_defaults12.tex', 'w', encoding='utf-8').write('\n'.join(L))

# quantidades corrigidas pelo Yahoo (e eventuais resíduos)
L = ['\\begin{tabular}{llrrrr}', '\\toprule', 'Companhia & Ticker & $E$ antes (R\\$ mi) & $E$ depois (R\\$ mi) & Razão antes & Razão depois \\\\', '\\midrule']
tab_c = pd.concat([corr, resid[~resid.corrigida]])
for e in tab_c.itertuples():
    L.append(f'{esc(e.nome)} & {e.ticker} & {n3(e.E_antes / 1e6)} & {n3(e.E / 1e6)} & {n3(e.razao_antes)} & {n3(e.razao_mkt)} \\\\')
if tab_c.empty: L.append('\\multicolumn{6}{c}{Nenhuma companhia} \\\\')
L += ['\\bottomrule', '\\end{tabular}']
open(f'{OUT}/tex/tab_incons.tex', 'w', encoding='utf-8').write('\n'.join(L))

# apêndice A: tabela completa; apêndice B: fichas (ordem: setor, nome)
B = A.sort_values(['setor_c', 'nome'])
L = ['\\begin{longtable}{llrrrrrrr}', '\\caption{Resultados por companhia (ordenados por setor e nome).}\\label{tab:completa}\\\\', '\\toprule',
     'Companhia & Ticker & $E$ & $DP$ & $V$ & $\\sigma_V$ & DD & PD$_{RN}$ (\\%) & Fig. \\\\', '\\midrule', '\\endfirsthead',
     '\\toprule', 'Companhia & Ticker & $E$ & $DP$ & $V$ & $\\sigma_V$ & DD & PD$_{RN}$ (\\%) & Fig. \\\\', '\\midrule', '\\endhead',
     '\\bottomrule', '\\multicolumn{9}{p{0.97\\linewidth}}{\\footnotesize $E$, $DP$ e $V$ em R\\$ milhões. $^{a}$ RJ, falência ou estresse conhecido. $^{b}$ Quantidade de ações substituída pela do Yahoo Finance ou ainda inconsistente com o mercado (Seção~\\ref{sec:limites}).}\\\\', '\\endfoot']
sec = None
for e in B.itertuples():
    if e.setor_c != sec:
        sec = e.setor_c; L.append(f'\\multicolumn{{9}}{{l}}{{\\textit{{{esc(sec)}}}}} \\\\')
    L.append(f'\\quad {esc(e.nome if len(e.nome) <= 40 else e.nome[:38].rstrip() + "...")}{mk_(e)} & {e.ticker} & {n3(e.E / 1e6)} & {n3(e.DP / 1e6)} & {n3(e.V / 1e6)} & {n3(e.sigma_V)} & {n3(e.DD)} & {pl(e.PD_RN)} & \\ref{{fig:{e.ticker}}} \\\\')
L += ['\\end{longtable}']
open(f'{OUT}/tex/tab_completa.tex', 'w', encoding='utf-8').write('\n'.join(L))

fdata = lambda s: f'{s[8:10]}/{s[5:7]}/{s[:4]}' if isinstance(s, str) else '--'
F = []; sec = None
for e in B.itertuples():
    if e.setor_c != sec:
        sec = e.setor_c; F.append(f'\\subsection*{{{esc(sec)}}}\\addcontentsline{{toc}}{{subsection}}{{{esc(sec)}}}')
    flags = '; '.join(rotf.get(re.sub(r'\s*\((\d+ pregões|\d{4}-\d{2}-\d{2})\)', '', x).strip(), esc(x)) for x in str(e.flags).split('; ') if x and x != 'nan')
    cap = (f'\\textbf{{{esc(e.nome)} ({e.ticker})}}, {esc(e.setor_c)}. '
           f'$E$ = R\\$ {n3(e.E / 1e6)} mi; $DP$ = R\\$ {n3(e.DP / 1e6)} mi; $V$ = R\\$ {n3(e.V / 1e6)} mi; $DP/V$ = {n3(e.alavancagem_DP_V)}; '
           f'$\\sigma_E$ = {n3(e.sigma_E)}; $\\sigma_V$ = {n3(e.sigma_V)}; $\\beta_V$ = {n3(e.beta_V)}. '
           f'DD$_{{RN}}$ = {n3(e.DD)}, {pd_eq("PD$_{RN}$", e.PD_RN)}; DD$_{{RW}}$ = {n3(e.DD_RW)}, {pd_eq("PD$_{RW}$", e.PD_RW)}. '
           f'Método: {e.metodo}; balanço de {fdata(e.data_balanco)}.' + (f' Marcadores: {flags}.' if flags else '')
           + (' \\textit{Quantidade de ações substituída pela do Yahoo Finance: ler com cautela.}' if e.corrigida else '')
           + (' \\textit{Quantidade de ações inconsistente com o mercado: ler com cautela.}' if e.inconsistente else ''))
    F.append(f'\\begin{{figure}}[H]\\centering\\includegraphics[width=\\linewidth]{{fig/emp/{e.ticker}.pdf}}\\caption{{{cap}}}\\label{{fig:{e.ticker}}}\\end{{figure}}')
open(f'{OUT}/tex/fichas.tex', 'w', encoding='utf-8').write('\n'.join(F))

# ------------------------------------------------------------------ figuras de resultados
K, G1, G2 = '0.0', '0.35', '0.7'
with plt.rc_context(comum.rc()):
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    dd = A.DD.clip(-4, 12)
    ax.hist(dd[~A.conhecido], bins=np.arange(-4, 12.5, 0.5), color=G2, label='Demais')
    ax.hist(dd[A.conhecido], bins=np.arange(-4, 12.5, 0.5), color=K, histtype='step', lw=1.0, label='RJ/estresse conhecido')
    ax.set_xlabel('Distância ao default (DD), truncada em [$-4$, 12]'); ax.set_ylabel('Companhias'); ax.legend(fontsize=7.5)
    fig.tight_layout(pad=.3); fig.savefig(f'{OUT}/fig/res_dd_hist.pdf'); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    mk = A.conhecido
    ax.scatter(A.alavancagem_DP_V[~mk], A.sigma_V[~mk], s=8, facecolors='none', edgecolors=G1, lw=.5, label='Demais')
    ax.scatter(A.alavancagem_DP_V[mk], A.sigma_V[mk], s=10, color=K, marker='x', lw=.7, label='RJ/estresse conhecido')
    ax.set_xlim(0, 4.5); ax.set_ylim(0, 1.2); ax.set_xlabel('Alavancagem $DP/V$'); ax.set_ylabel('$\\sigma_V$'); ax.legend(fontsize=7, loc='upper right')
    fig.tight_layout(pad=.3); fig.savefig(f'{OUT}/fig/res_scatter.pdf'); plt.close(fig)

    ordem = g5.groupby('setor_c').PD_RN.median().sort_values().index
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.boxplot([g5[g5.setor_c == s].PD_RN for s in ordem], vert=False, widths=.55, patch_artist=True,
               boxprops=dict(facecolor='0.88', lw=.6), medianprops=dict(color=K, lw=1.1), whiskerprops=dict(lw=.6), capprops=dict(lw=.6),
               flierprops=dict(marker='o', ms=2.5, mfc='none', mec=G1, mew=.5))
    ax.set_yticks(range(1, len(ordem) + 1), [f'{s} ($n$={len(g5[g5.setor_c == s])})' for s in ordem], fontsize=7.5)
    ax.set_xlabel('PD$_{RN}$ (%, horizonte de 1 ano)'); ax.xaxis.set_major_formatter(lambda v, _: formato.num(100 * v, 0))
    fig.tight_layout(pad=.3); fig.savefig(f'{OUT}/fig/res_pd_setor.pdf'); plt.close(fig)
print(f'tabelas.py: rodada {DATA}; {len(M)} macros; {len(A)} analisadas; AUC PD_RN {M["AucRn"]}; corrigidas {len(corr)}')
