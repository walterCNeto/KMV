"""Estudo da EDF v2 (nível e inclinação do mapa DD→EDF): variantes de ponto de default e de volatilidade, no painel trimestral. Não faz parte da rodada diária e não grava em saida/historico nem em src/.
    python tools/estudo_edf_v2.py contas     passivos operacionais por balanço, dos zips de DFP/ITR em raw/zips/  -> work/edf_v2/operacionais.parquet
    python tools/estudo_edf_v2.py dia        as seis variantes na data da última rodada  -> work/edf_v2/dia.parquet
    python tools/estudo_edf_v2.py painel     KMV trimestral nas seis variantes, uma companhia por vez (retomável)  -> work/edf_v2/painel/
Variantes: ponto de default 'atual' (PC + 0,5·PNC) ou 'oper' (o mesmo sem passivos operacionais) × σ 'bruta', 'robusta' (MAD) ou 'ewma' (λ = 0,97), com o estimador aplicado a σ_E e a σ_V.
Passivos operacionais: 2.01.01 (obrigações sociais e trabalhistas), 2.01.02 (fornecedores), 2.01.03 (obrigações fiscais) e, em 'Outros' (2.01.05.02 e 2.02.02.02), as linhas de fornecedores,
trabalhistas, fiscais e adiantamentos de clientes. Risco sacado, forfait, confirming e convênio ficam no ponto de default (dívida financeira), assim como tributos diferidos e provisões."""
import glob, os, sys, time, zipfile
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(BASE, 'src'))
import balancos, kmv_nucleo as nuc, kmv_painel as kp, merton

DIR = os.path.join(BASE, 'work', 'edf_v2'); OPER = os.path.join(DIR, 'operacionais.parquet'); PASTA = os.path.join(DIR, 'painel')
RE_FINANCEIRO = r'sacado|convenio|convenia|forfait|confirming|cessao de credito|fornecedor\w* - antecipac'
RE_OPERACIONAL = (r'fornecedor|trabalhist|salari|encargos sociais|obrigac\w+ sociais|adiantamento\w* (?:de |a |- )?clientes?|antecipac\w+ (?:de )?clientes?|clientes? - adiantamento'
                  r'|\bimpostos?\b|tributos?\b|tributari|\bfisca(?:l|is)\b|\bpis\b|cofins|\bicms\b|\brefis\b|parcelamento de tribut')
RE_FORA = r'diferid|14\.182|provis|arrendament|emprestimo|financiamento'      # linhas que citam um termo operacional mas não são passivo operacional corrente
DP_MIN = 0.01        # piso do ponto de default operacional, em fração do atual (evita DP nulo em quem só tem passivo operacional)
VARIANTES = {f'{d}_{s}': (d, s) for d in ('atual', 'oper') for s in ('bruta', 'robusta', 'ewma')}

def classifica(cd, ds):
    """'financeiro' (fica no DP), 'operacional' ou '' para as linhas de 5º nível; as de 3º nível 2.01.01 a 2.01.03 são operacionais por inteiro. Séries alinhadas."""
    fin = ds.str.contains(RE_FINANCEIRO, regex=True); outros = cd.str.match(r'^(?:2\.01\.05\.02|2\.02\.02\.02)\.\d\d$')
    op = cd.isin(['2.01.01', '2.01.02', '2.01.03']) | (outros & ds.str.contains(RE_OPERACIONAL, regex=True) & ~ds.str.contains(RE_FORA, regex=True) & ~fin)
    sac = cd.str.match(r'^2\.01\.02\.\d\d\.\d\d$') & fin
    return np.where(op, 'operacional', np.where(sac, 'financeiro', ''))

def soma_operacional(L):
    """L: cnpj, dt_refer, versao, tipo, cd, ds (normalizada), valor. Por balanço: OP_PC, OP_PNC (já sem o risco sacado de 2.01.02) e SACADO."""
    k = ['cnpj', 'dt_refer', 'versao', 'tipo']; L = L.assign(c=classifica(L.cd, L.ds)); L = L[L.c != '']
    L['g'] = np.where(L.c == 'financeiro', 'SACADO', np.where(L.cd.str.startswith('2.01'), 'OP_PC', 'OP_PNC'))
    W = L.pivot_table(index=k, columns='g', values='valor', aggfunc='sum').reindex(columns=['OP_PC', 'OP_PNC', 'SACADO']).fillna(0.0).reset_index()
    W['OP_PC'] -= W.SACADO; return W

def contas():
    R = []; cache = os.path.join(DIR, 'contas'); os.makedirs(cache, exist_ok=True)      # um parquet por zip: retomável
    for f in sorted(glob.glob(os.path.join(BASE, 'raw', 'zips', '???_cia_aberta_????.zip'))):
        n = os.path.basename(f); doc, ano = n[:3], n[-8:-4]
        if doc not in ('dfp', 'itr'): continue
        c = os.path.join(cache, n[:-4] + '.parquet')
        if os.path.exists(c) and os.path.getmtime(c) > os.path.getmtime(f): R.append(pd.read_parquet(c)); continue
        z = zipfile.ZipFile(f); t = time.time(); S = []
        for tipo in ('con', 'ind'):
            x = pd.read_csv(z.open(f'{doc}_cia_aberta_BPP_{tipo}_{ano}.csv'), sep=';', encoding='latin1', dtype=str, usecols=['CNPJ_CIA', 'DT_REFER', 'VERSAO', 'ESCALA_MOEDA', 'ORDEM_EXERC', 'CD_CONTA', 'DS_CONTA', 'VL_CONTA'])
            x = x[(x.ORDEM_EXERC == 'ÚLTIMO') & x.CD_CONTA.str.match(r'^2\.0[12]\.')]
            m = {d: balancos.norm(d) for d in x.DS_CONTA.unique()}
            L = pd.DataFrame(dict(cnpj=x.CNPJ_CIA, dt_refer=pd.to_datetime(x.DT_REFER), versao=x.VERSAO.astype(int), tipo=tipo, cd=x.CD_CONTA, ds=x.DS_CONTA.map(m).fillna(''), valor=x.VL_CONTA.astype(float) * x.ESCALA_MOEDA.map({'MIL': 1e3, 'UNIDADE': 1.0})))
            S.append(soma_operacional(L).assign(doc=doc.upper()))
        S = pd.concat(S, ignore_index=True); S.to_parquet(c, index=False); R.append(S)
        print(n, f'{time.time() - t:.0f} s', flush=True)
    W = pd.concat(R, ignore_index=True); W.to_parquet(OPER, index=False); return W

def junta(B, W):
    """Balanços com OP_PC, OP_PNC e SACADO (documento, versão e tipo idênticos), limitados a [0, PC] e [0, PNC]; `tem_oper` = False onde o documento não tem o detalhe (o DP fica o atual)."""
    X = B.merge(W, on=['cnpj', 'doc', 'dt_refer', 'versao', 'tipo'], how='left'); X['tem_oper'] = X.OP_PC.notna()
    X['OP_PC'] = np.clip(X.OP_PC.fillna(0), 0, X.PC.fillna(0).clip(lower=0)); X['OP_PNC'] = np.clip(X.OP_PNC.fillna(0), 0, X.PNC.fillna(0).clip(lower=0)); return X

def dp_atual(b): return (b.PC if pd.notna(b.PC) else 0.0) + 0.5 * (b.PNC if pd.notna(b.PNC) else 0.0)
def dp_oper(b): a = dp_atual(b); return max(a - b.OP_PC - 0.5 * b.OP_PNC, DP_MIN * a)
DPS = {'atual': dp_atual, 'oper': dp_oper}

def inv_V_newton(E, D, s, r, T=1.0, n=60):
    """Mesma raiz de merton.inv_V_vec (bisseção), por Newton a partir de V = E + D: call(V) é convexa e crescente, então a sequência desce até a raiz. Só acelera o estudo."""
    from scipy.special import ndtr
    V = E + D; q = s * np.sqrt(T); K = D * np.exp(-r * T)
    for _ in range(n):
        d1 = (np.log(V / D) + (r + 0.5 * s * s) * T) / q; N1 = ndtr(d1); p = (V * N1 - K * ndtr(d1 - q) - E) / N1; V = V - p
        if np.max(np.abs(p) / V) < 1e-13: break
    return V

VP = {k: (DPS[d], s) for k, (d, s) in VARIANTES.items() if k != 'atual_bruta'}      # a atual é a própria linha

def _prepara():
    """Só para este processo: raiz por Newton, CDI do cache (sem rede), balanços com os passivos operacionais e uma limpeza de preços por janela (as variantes repetem a mesma)."""
    merton.inv_V_vec = inv_V_newton
    kp.cdi_sgs4389 = lambda raw, ate: pd.read_csv(os.path.join(raw, 'cdi_4389.csv'), parse_dates=['data']).set_index('data').valor
    limpa = nuc.limpa_precos; memo = {}
    def limpa1(P):
        if memo.get('P') is not P: memo.update(P=P, r=limpa(P))
        a, b = memo['r']; return a.copy(), b
    nuc.limpa_precos = limpa1; uni = kp._universo; W = pd.read_parquet(OPER)
    kp._universo = lambda base: (lambda t: (junta(t[0], W),) + t[1:])(uni(base))

def painel(limite=None):
    os.makedirs(PASTA, exist_ok=True); _prepara()
    ctx = kp.carrega(BASE, kp.datas_trimestrais()); nome = lambda c: ''.join(ch for ch in c if ch.isdigit()) + '.parquet'
    pend = [c for c in ctx.cnpjs if not os.path.exists(os.path.join(PASTA, nome(c)))]; t0 = time.time(); print(len(ctx.cnpjs), 'companhias,', len(pend), 'a calcular', flush=True)
    for i, c in enumerate(pend[:limite], 1):
        df = kp.processa_empresa(ctx, c, variantes=VP); tmp = os.path.join(PASTA, nome(c)); df.to_parquet(tmp + '.tmp', index=False); os.replace(tmp + '.tmp', tmp)
        if i % 20 == 0: print(f'  {i}/{len(pend)} ({time.time() - t0:.0f} s)', flush=True)
    print('fim', f'{time.time() - t0:.0f} s')

def dia():
    """As seis variantes na data da última rodada, com os preços dela (provisao/painel_mensal.contexto) -> work/edf_v2/dia.parquet."""
    from provisao import painel_mensal as pm, pd as pdm
    _prepara(); db = pd.Timestamp(pdm.ultima(os.path.join(BASE, 'saida', 'historico'), 'resultado_{}.csv')); ctx = pm.contexto([db]); L = []
    for c in ctx.cnpjs: L.append(kp.processa_empresa(ctx, c, variantes=VP))
    D = pd.concat([x for x in L if len(x)], ignore_index=True); D.to_parquet(os.path.join(DIR, 'dia.parquet'), index=False); print(db.date(), D.status.value_counts().to_dict())

if __name__ == '__main__': {'contas': contas, 'painel': lambda: painel(int(sys.argv[2]) if len(sys.argv) > 2 else None), 'dia': dia}[sys.argv[1]]()
