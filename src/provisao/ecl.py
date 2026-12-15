"""Estágios (CMN 4.966 / IFRS 9) e perda esperada (ECL) por operação, com rastreabilidade (fonte da PD, motivo do estágio, piso aplicado).
Estágio 3: evento formal (degrau D, IPE, SND) ou dias_atraso > limite (90). Estágio 2: dias_atraso > 30, SICR (PD 12m atual vs originação: aumento relativo E absoluto) ou renegociada. Estágio 1: demais.
EAD = saldo + CCF × limite não utilizado. ECL: estágio 1 = PD(min(12m, prazo)) × LGD × EAD (sem desconto); estágio 2 = Σ_t [PD(t) − PD(t−1)] × LGD × EAD_t × (1 + taxa efetiva)^−t, com EAD_t o saldo
no início do período pela amortização (bullet, price ou sac) e o default no fim do período; estágio 3 = máx(LGD × EAD, piso da carteira BCB × EAD)."""
import os
import numpy as np, pandas as pd
from . import layout, pd as pdm

AQUI = os.path.dirname(os.path.abspath(__file__))
CAMINHO_PARAMS = os.path.join(AQUI, 'parametros_provisao.csv')
PASSO_MESES = 1
MES = 365.25 / 12

def carrega_params(df=None, caminho=CAMINHO_PARAMS):
    """Parâmetros em dict a partir do CSV (ou de um DataFrame com as mesmas colunas, p.ex. a aba Parametros do XLSX enviado). Levanta ValueError se faltar algo."""
    T = pd.read_csv(caminho, encoding='utf-8') if df is None else df.copy()
    T.columns = [str(c).strip().lower() for c in T.columns]
    falta = [c for c in ('grupo', 'chave', 'valor') if c not in T.columns]
    if falta: raise ValueError(f'parâmetros: faltam colunas {falta}')
    for c in ('faixa_min', 'faixa_max'):
        if c not in T.columns: T[c] = np.nan
    g = lambda grupo, chave: T[(T.grupo == grupo) & (T.chave == chave)].valor
    def um(grupo, chave, conv=float):
        v = g(grupo, chave)
        if not len(v) or pd.isna(v.iloc[0]): raise ValueError(f'parâmetros: falta {grupo}.{chave}')
        return conv(v.iloc[0])
    P = dict(sicr_rel=um('sicr', 'aumento_relativo_pd'), sicr_abs=um('sicr', 'aumento_absoluto_pd'), sicr_atraso=um('sicr', 'atraso_dias'), e3_atraso=um('estagio3', 'atraso_dias'),
             reneg_estagio=um('estagio3', 'renegociado_estagio_minimo', int), ccf=um('ccf', 'padrao'), carteira=um('carteira', 'padrao', str).strip().upper())
    P['lgd'] = {r.chave: float(r.valor) for r in T[T.grupo == 'lgd'].itertuples()}
    if 'sem_garantia' not in P['lgd']: raise ValueError('parâmetros: falta lgd.sem_garantia')
    pi = T[T.grupo == 'piso'].copy(); pi['faixa_min'] = pd.to_numeric(pi.faixa_min); pi['faixa_max'] = pd.to_numeric(pi.faixa_max).fillna(np.inf)
    P['piso'] = [(str(r.chave).strip().upper(), float(r.faixa_min), float(r.faixa_max), float(r.valor)) for r in pi.itertuples()]
    return P

def parametros_df(caminho=CAMINHO_PARAMS): return pd.read_csv(caminho, encoding='utf-8')

def piso_pct(carteira, atraso, P):
    """Piso (fração do EAD) da carteira para ativo inadimplido com `atraso` dias; 0 se nenhuma faixa cobre."""
    for c, lo, hi, v in P['piso']:
        if c == carteira and lo <= atraso <= hi: return v
    return 0.0

def lgd_operacao(op, ead, P):
    """(LGD, fonte): a informada; senão, a da garantia (ponderada pela cobertura valor_garantia / EAD, limitada a 1, com a LGD sem_garantia no descoberto)."""
    if pd.notna(op.lgd): return float(op.lgd), 'informada'
    g = P['lgd'].get(op.tipo_garantia, P['lgd']['sem_garantia']); s = P['lgd']['sem_garantia']
    if op.tipo_garantia != 'sem_garantia' and pd.notna(op.valor_garantia) and op.valor_garantia >= 0:
        cob = min(1.0, op.valor_garantia / ead); return cob * g + (1 - cob) * s, f'padrão {op.tipo_garantia} (cobertura {cob:.0%})'
    return g, f'padrão {op.tipo_garantia}'

def meses_restantes(venc, data_base): return max(1, int(round((pd.Timestamp(venc) - pd.Timestamp(data_base)).days / MES)))

def saldo_inicio(saldo, n_m, m0, tipo, taxa):
    """Saldo devedor no início do mês m0 (0-based) para as n_m parcelas mensais restantes."""
    if tipo == 'bullet': return saldo
    i = (1 + taxa) ** (1 / 12) - 1
    if tipo == 'sac' or abs(i) < 1e-12: return saldo * (1 - m0 / n_m)
    return saldo * ((1 + i) ** n_m - (1 + i) ** m0) / ((1 + i) ** n_m - 1)

def ecl_estagio2(saldo, n_m, tipo, taxa, extra, lgd, pd_acum, passo=PASSO_MESES):
    """Σ marginal × LGD × (saldo_t + extra) × desconto. pd_acum: função t(anos) -> PD acumulada (aceita arrays). `extra`: CCF × limite, constante."""
    m0 = np.arange(0, n_m, passo); m1 = np.minimum(m0 + passo, n_m); t0, t1 = m0 / 12, m1 / 12
    ead = np.array([saldo_inicio(saldo, n_m, int(m), tipo, taxa) for m in m0]) + extra
    marg = np.where(t0 > 0, pd_acum(np.maximum(t1, 1e-9)) - pd_acum(np.maximum(t0, 1e-9)), pd_acum(t1))
    return float(np.sum(marg * lgd * ead * (1 + taxa) ** (-t1)))

def estagios(ops, ref, pdo, base, P):
    """DataFrame (índice de ops): estagio, motivo_estagio, estagio_interno, sicr, sicr_mercado, evento_formal. SICR: aumento relativo E absoluto da PD 12m vs originação."""
    n = len(ops); c = pdm.cnpj14(ops.cnpj).values; at = ops.dias_atraso.values; reneg = ops.renegociado.values
    p12 = ref.pd12m.values; po = np.asarray(pdo, float)
    sicr = ~np.isnan(po) & (p12 / np.where(po > 0, po, np.nan) >= P['sicr_rel']) & ((p12 - po) >= P['sicr_abs'])
    sicr = np.where(np.isnan(po), False, sicr).astype(bool)
    pi = ref.pd_interna.values; pio = pd.to_numeric(ops.pd_originacao, errors='coerce').values
    sicr_i = ~np.isnan(pi) & ~np.isnan(pio) & (pi / np.where(pio > 0, pio, np.nan) >= P['sicr_rel']) & ((pi - pio) >= P['sicr_abs'])
    sicr_i = np.where(np.isnan(pi) | np.isnan(pio), False, sicr_i).astype(bool)
    ev = np.array([base.eventos.get(x, '') for x in c], dtype=object)
    est, mot = np.ones(n, int), np.array(['sem sinal de aumento de risco'] * n, dtype=object)
    sicr_mkt = sicr & ref.pd_mercado.notna().values
    for k in range(n):
        if ev[k]: est[k], mot[k] = 3, ev[k]
        elif at[k] > P['e3_atraso']: est[k], mot[k] = 3, f'atraso de {at[k]} dias (> {P["e3_atraso"]:g})'
        elif at[k] > P['sicr_atraso']: est[k], mot[k] = 2, f'atraso de {at[k]} dias (> {P["sicr_atraso"]:g})'
        elif sicr[k]: est[k], mot[k] = 2, f'SICR: PD 12m {p12[k]:.2%} vs {po[k]:.2%} na originação (' + ('mercado' if sicr_mkt[k] else 'PD interna/fallback') + ')'
        elif reneg[k] and P['reneg_estagio'] >= 2: est[k], mot[k] = P['reneg_estagio'], 'operação renegociada'
    # estágio pelo olhar interno: só atraso, renegociação e SICR pela PD interna (sem PD de mercado nem eventos externos)
    ei = np.where(at > P['e3_atraso'], 3, np.where((at > P['sicr_atraso']) | sicr_i | (reneg & (P['reneg_estagio'] >= 2)), 2, 1))
    return pd.DataFrame(dict(estagio=est, motivo_estagio=mot, estagio_interno=ei, sicr=sicr, sicr_mercado=sicr_mkt, evento_formal=ev), index=ops.index)

def calcula(ops, base, P=None, passo=PASSO_MESES):
    """Provisão por operação. ops: saída de layout.valida; base: pd.Base. Devolve DataFrame com uma linha por operação (rastreável)."""
    P = P or carrega_params(); data = pd.Timestamp(base.data) if base.data else pd.Timestamp.today().normalize()
    ref = pdm.pd_referencia(ops, base); po, po_fonte = pdm.pd_originacao(ops, base); E = estagios(ops, ref, po, base, P)
    L = []
    for k, op in enumerate(ops.itertuples()):
        ccf = P['ccf'] if pd.isna(op.ccf) else float(op.ccf); extra = ccf * float(op.limite_nao_utilizado); ead = float(op.saldo_devedor) + extra
        lgd, lgd_fonte = lgd_operacao(op, ead, P); n_m = meses_restantes(op.data_vencimento, data); cum = ref.cum.iloc[k]; est = int(E.estagio.iloc[k])
        pacum = lambda t, cum=cum: pdm.acumulada(t, cum)
        pd_h = float(pacum(min(1.0, n_m / 12))); e1 = pd_h * lgd * ead
        e2 = ecl_estagio2(float(op.saldo_devedor), n_m, op.tipo_amortizacao, float(op.taxa_efetiva_aa), extra, lgd, pacum, passo)
        cart = op.carteira_bcb or P['carteira']; pis = piso_pct(cart, op.dias_atraso, P); e3_lgd = lgd * ead; e3 = max(e3_lgd, pis * ead)
        ecl, flags = {1: e1, 2: max(e2, e1), 3: e3}[est], []                                       # lifetime nunca abaixo do 12m
        if ref.sem_pd_mercado.iloc[k]: flags.append('sem PD de mercado')
        if n_m == 1 and op.data_vencimento <= data: flags.append('operação vencida: horizonte de 1 mês')
        if est == 3 and not op.carteira_bcb: flags.append(f'carteira BCB assumida: {cart}')
        L.append(dict(id_operacao=op.id_operacao, cnpj=op.cnpj, razao_social=op.razao_social, saldo_devedor=float(op.saldo_devedor), ead=ead, estagio=est, motivo_estagio=E.motivo_estagio.iloc[k],
                      estagio_interno=int(E.estagio_interno.iloc[k]), estagio_atual=op.estagio_atual, dias_atraso=op.dias_atraso, pd12m=float(ref.pd12m.iloc[k]), fonte_pd=ref.fonte_pd.iloc[k],
                      pd_mercado=ref.pd_mercado.iloc[k], pd_interna=ref.pd_interna.iloc[k], pd_originacao=po[k], fonte_pd_originacao=po_fonte[k] or 'não informada', sicr=bool(E.sicr.iloc[k]),
                      sicr_antecipado_mercado=bool(est == 2 and E.sicr_mercado.iloc[k] and op.dias_atraso <= P['sicr_atraso'] and not op.renegociado),
                      lgd=lgd, lgd_fonte=lgd_fonte, prazo_meses=n_m, ecl_12m=e1, ecl_vida=max(e2, e1), carteira_bcb=cart if est == 3 else '', piso_pct=pis if est == 3 else np.nan,
                      piso_aplicado=bool(est == 3 and pis * ead > e3_lgd), provisao=ecl, cobertura=ecl / ead, alertas='; '.join(flags),
                      simulada=bool(getattr(op, 'simulada', False))))
    return pd.DataFrame(L)

def resumo_estagios(R):
    """Tabela por estágio: operações, EAD, provisão e cobertura (provisão / EAD), mais o total."""
    g = R.groupby('estagio').agg(operacoes=('id_operacao', 'size'), ead=('ead', 'sum'), provisao=('provisao', 'sum')).reindex([1, 2, 3], fill_value=0).reset_index()
    tot = pd.DataFrame(dict(estagio=['Total'], operacoes=[g.operacoes.sum()], ead=[g.ead.sum()], provisao=[g.provisao.sum()])); g['estagio'] = g.estagio.astype(str); g = pd.concat([g, tot], ignore_index=True)
    g['cobertura'] = np.where(g.ead > 0, g.provisao / g.ead, np.nan); return g

def divergencias(R, n=20):
    """Maiores divergências PD interna × EDF (|ln(interna/EDF)|), uma por companhia (a de maior saldo). Só onde há as duas."""
    D = R[R.pd_interna.notna() & R.pd_mercado.notna()].sort_values('saldo_devedor', ascending=False).drop_duplicates('cnpj').copy()
    D['razao_log'] = np.log(D.pd_interna / D.pd_mercado); D['divergencia_abs'] = D.razao_log.abs(); D['razao'] = D.pd_interna / D.pd_mercado
    return D.sort_values('divergencia_abs', ascending=False).head(n)[['cnpj', 'razao_social', 'pd_interna', 'pd_mercado', 'razao', 'estagio', 'estagio_interno', 'saldo_devedor', 'divergencia_abs']].reset_index(drop=True)

def xlsx_resultado(R, resumo, params_df, base_simulada=False):
    """Bytes do XLSX do resultado: Operacoes (uma linha por operação), Resumo, Divergencias e Leia-me (aviso, data do KMV). Em memória; nada vai a disco."""
    import io
    leia = pd.DataFrame(dict(aviso=['Ferramenta de apoio: não substitui o modelo do banco.', 'Pisos da Res. BCB 352/2023 e limiares de SICR são premissas da ferramenta: conferir contra o texto vigente.',
                                    'BASE SIMULADA: nenhuma operação é real.' if base_simulada else 'Base enviada pelo usuário.']))
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine='openpyxl') as xw:
        R.to_excel(xw, sheet_name='Operacoes', index=False); resumo.to_excel(xw, sheet_name='Resumo', index=False); divergencias(R, 50).to_excel(xw, sheet_name='Divergencias', index=False)
        params_df.to_excel(xw, sheet_name='Parametros', index=False); leia.to_excel(xw, sheet_name='Leia-me', index=False)
    return bio.getvalue()
