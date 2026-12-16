"""Estágios (CMN 4.966 / IFRS 9) e perda esperada (ECL) por operação, com rastreabilidade (casamento, PD usada e alternativa, motivo do estágio, piso do Anexo I).
Estágio 3: falência decretada, evento formal (degrau D, IPE, SND), dias_atraso > 90 (inadimplido) ou reestruturação por dificuldade financeira. Estágio 2: dias_atraso > 30 ou SICR (aumento relativo E absoluto entre duas
PDs da mesma série, ver pd.serie_sicr). prioridade_pd = interna: só o SICR pela PD interna muda o estágio; o de mercado é sinal de acompanhamento. prioridade_pd = mercado: SICR pela EDF relativa ao
setor, mantido em sicr_persistencia_meses observações mensais. Renegociação comercial não muda o estágio. Estágio 1: demais.
EAD = saldo + CCF × limite não utilizado. ECL: estágio 1 = PD(min(12m, prazo)) × LGD × EAD (sem desconto); estágio 2 = Σ_t [PD(t) − PD(t−1)] × LGD × EAD_t × (1 + taxa efetiva)^−t, com EAD_t o saldo
no início do período pela amortização (bullet, price ou sac) e o default no fim do período, nunca abaixo do 12m; estágio 3 = máx(LGD × EAD, piso × saldo_devedor), com o piso do Anexo I da Res. BCB 352/2023
por carteira e meses completos desde o inadimplemento (só ativos com atraso > 90 dias), sobre o saldo contábil bruto (sem o CCF do limite). Falência decretada do devedor (art. 77): piso de 100%."""
import hashlib, io, os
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
             persistencia=int(float(g('sicr', 'sicr_persistencia_meses').iloc[0])) if len(g('sicr', 'sicr_persistencia_meses')) else 2,
             ccf=um('ccf', 'padrao'), carteira=um('carteira', 'padrao', str).strip().upper())
    pr = g('pd', 'prioridade_pd'); P['prioridade_pd'] = str(pr.iloc[0]).strip().lower() if len(pr) and pd.notna(pr.iloc[0]) else 'interna'
    if P['prioridade_pd'] not in pdm.PRIORIDADES: raise ValueError(f'parâmetros: pd.prioridade_pd deve ser {" ou ".join(pdm.PRIORIDADES)}')
    P['lgd'] = {r.chave: float(r.valor) for r in T[T.grupo == 'lgd'].itertuples()}
    if 'sem_garantia' not in P['lgd']: raise ValueError('parâmetros: falta lgd.sem_garantia')
    pi = T[T.grupo == 'piso'].copy(); pi['faixa_min'] = pd.to_numeric(pi.faixa_min); pi['faixa_max'] = pd.to_numeric(pi.faixa_max).fillna(np.inf)
    P['piso'] = [(str(r.chave).strip().upper(), float(r.faixa_min), float(r.faixa_max), float(r.valor)) for r in pi.itertuples()]
    ini = [min((lo for k, lo, _, _ in P['piso'] if k == c), default=None) for c in layout.CARTEIRAS]
    if any(v != 0 for v in ini): raise ValueError('parâmetros: o piso é por MESES desde o inadimplemento e cada carteira C1..C5 precisa começar no mês 0 (o formato antigo, em dias de atraso, não vale mais)')
    if P['persistencia'] < 1: raise ValueError('parâmetros: sicr.sicr_persistencia_meses deve ser >= 1')
    refs = pi.referencia.dropna() if 'referencia' in pi.columns else []
    P['ref_piso'] = str(refs.iloc[0]) if len(refs) else 'referência não informada'
    return P

def parametros_df(caminho=CAMINHO_PARAMS): return pd.read_csv(caminho, encoding='utf-8')

def meses_inadimplemento(atraso, P):
    """Meses completos desde o inadimplemento (quando o atraso passou de 90 dias); None se o ativo não está inadimplido."""
    return int((atraso - P['e3_atraso']) // MES) if atraso > P['e3_atraso'] else None

def piso_pct(carteira, atraso, P):
    """Piso do Anexo I (fração) para ativo da carteira com `atraso` dias; 0 se não inadimplido."""
    m = meses_inadimplemento(atraso, P)
    if m is None: return 0.0
    for c, lo, hi, v in P['piso']:
        if c == carteira and lo <= m <= hi: return v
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

def falidos(ops, base):
    """(falência pelo campo do layout, falência total): o total soma a situação FALIDA no cadastro da CVM do próprio tomador (CNPJ ou raiz)."""
    inf = ops.falencia.values.astype(bool); raizes = {c[:8] for c in base.falidas}
    return inf, inf | np.array([bool(c) and c[:8] in raizes for c in pdm.cnpj14(ops.cnpj).values], dtype=bool)

def estagios(ops, ref, S, base, P):
    """DataFrame (índice de ops): estagio, motivo_estagio, estagio_interno, sicr (o que vale para o estágio), sicr_mercado (EDF relativa ao setor), sicr_persistente, persistencia_verificavel,
    sinal_mercado (modo interna), razao_absoluta, razao_relativa, falencia, evento_formal, evento_controladora. S: saída de pd.serie_sicr."""
    n = len(ops); c = pdm.cnpj14(ops.cnpj).values; at = ops.dias_atraso.values; reest = ops.reestruturado_dificuldade_financeira.values.astype(bool)
    po = S.pd_originacao.values.astype(float); p1 = S.pd_atual_sicr.values.astype(float); pos = S.po_setorial.values.astype(float); falencia_inf, falencia = falidos(ops, base)
    interna = P['prioridade_pd'] == 'interna'; edf = S.serie_sicr.values == 'EDF KMV'; N = P['persistencia']
    def aumento(atual, orig):
        with np.errstate(invalid='ignore', divide='ignore'): return (atual / np.where(orig > 0, orig, np.nan) >= P['sicr_rel']) & ((atual - orig) >= P['sicr_abs'])
    mercado = edf & aumento(p1, pos); persistente, verificavel = mercado.copy(), edf.copy()
    for k in range(1, N):
        obs = S[f'pd_obs_{k}'].values.astype(float); persistente &= aumento(obs, S[f'po_setorial_{k}'].values.astype(float)); verificavel &= ~np.isnan(obs)
    pi = ref.pd_interna.values.astype(float); pio = pd.to_numeric(ops.pd_originacao, errors='coerce').values.astype(float)
    sicr_i = aumento(pi, pio)
    sicr = sicr_i if interna else np.where(edf, persistente, sicr_i & (S.serie_sicr.values == 'PD interna'))
    ev_raiz = {}
    for k_, v in base.eventos.items(): ev_raiz.setdefault(k_[:8], v)
    ev = np.array([(base.eventos.get(x) or ev_raiz.get(x[:8], '')) if x else '' for x in c], dtype=object)      # do próprio tomador (CNPJ ou raiz)
    ev_ctrl = np.array([(base.eventos.get(k_, '') or ('falência (cadastro CVM)' if k_ in base.falidas else '')) if m == 'grupo' else '' for k_, m in zip(ref.cnpj_kmv, ref.casamento)], dtype=object)
    est, mot = np.ones(n, int), np.array(['sem sinal de aumento de risco'] * n, dtype=object)
    for k in range(n):
        if falencia[k]: est[k], mot[k] = 3, f'falência decretada do devedor ({"informada" if falencia_inf[k] else "cadastro CVM"}): provisão de 100% (art. 77)'
        elif ev[k]: est[k], mot[k] = 3, ev[k]
        elif at[k] > P['e3_atraso']: est[k], mot[k] = 3, f'atraso de {at[k]} dias (> {P["e3_atraso"]:g}): inadimplido'
        elif reest[k]: est[k], mot[k] = 3, 'reestruturação por dificuldade financeira: ativo com problema de recuperação de crédito'
        elif at[k] > P['sicr_atraso']: est[k], mot[k] = 2, f'atraso de {at[k]} dias (> {P["sicr_atraso"]:g})'
        elif sicr[k]:
            if not interna and edf[k]:
                quem = 'da controladora, suporte de grupo' if ref.casamento.iloc[k] == 'grupo' else 'da companhia'
                est[k], mot[k] = 2, (f'SICR de mercado: EDF {quem} {p1[k]:.2%}, {p1[k] / pos[k]:.1f}x a da originação corrigida pelo {S.referencia_setorial.iloc[k]} ({pos[k]:.2%}), '
                                     f'em {N} observação(ões) mensais')
            else: est[k], mot[k] = 2, f'SICR: PD interna 12m {pi[k]:.2%} vs {pio[k]:.2%} na originação'
    # estágio pelo olhar interno: atraso, reestruturação, falência informada e SICR pela PD interna (sem PD de mercado nem eventos externos)
    ei = np.where((at > P['e3_atraso']) | reest | falencia_inf, 3, np.where((at > P['sicr_atraso']) | sicr_i, 2, 1))
    with np.errstate(invalid='ignore', divide='ignore'): ra, rr = np.where(edf, p1 / po, np.nan), np.where(edf, p1 / pos, np.nan)
    return pd.DataFrame(dict(estagio=est, motivo_estagio=mot, estagio_interno=ei, sicr=sicr.astype(bool), sicr_mercado=mercado, sicr_persistente=persistente, persistencia_verificavel=verificavel,
                             sinal_mercado=interna & mercado & (est < 3), razao_absoluta=ra, razao_relativa=rr, falencia=falencia, evento_formal=ev, evento_controladora=ev_ctrl), index=ops.index)

def calcula(ops, base, P=None, passo=PASSO_MESES):
    """Provisão por operação (uma linha por operação, na ordem recebida). ops: saída de layout.valida; base: pd.Base."""
    P = P or carrega_params(); data = pd.Timestamp(base.data) if base.data else pd.Timestamp.today().normalize()
    ref = pdm.pd_referencia(ops, base, P['prioridade_pd']); S = pdm.serie_sicr(ops, base, P['persistencia']); E = estagios(ops, ref, S, base, P)
    cita = {c[:8] for c in base.cita_falencia}
    nome = lambda c: base.nomes.get(c, c)
    L = []
    for k, op in enumerate(ops.itertuples()):
        ccf = P['ccf'] if pd.isna(op.ccf) else float(op.ccf); extra = ccf * float(op.limite_nao_utilizado); ead = float(op.saldo_devedor) + extra
        lgd, lgd_fonte = lgd_operacao(op, ead, P); n_m = meses_restantes(op.data_vencimento, data); r = ref.iloc[k]; est = int(E.estagio.iloc[k])
        pacum = lambda t, cum=r.cum: pdm.acumulada(t, cum)
        e1 = float(pacum(min(1.0, n_m / 12))) * lgd * ead
        e2 = ecl_estagio2(float(op.saldo_devedor), n_m, op.tipo_amortizacao, float(op.taxa_efetiva_aa), extra, lgd, pacum, passo)
        cart = op.carteira_bcb or P['carteira']; meses = meses_inadimplemento(op.dias_atraso, P); pis = piso_pct(cart, op.dias_atraso, P)
        falido = bool(E.falencia.iloc[k])
        if falido: pis = 1.0                                                                       # art. 77
        piso_val = pis * float(op.saldo_devedor); e3_lgd = lgd * ead; e3 = max(e3_lgd, piso_val)   # piso sobre o saldo contábil bruto (sem CCF)
        ecl, flags = {1: e1, 2: max(e2, e1), 3: e3}[est], []                                       # lifetime nunca abaixo do 12m
        sem_id = not op.cnpj; grupo = r.casamento == 'grupo'
        if sem_id: flags.append('sem identificação do tomador')
        if r.casamento == 'raiz': flags.append(f'casado pela raiz do CNPJ com {nome(r.cnpj_kmv)}')
        if grupo: flags.append(f'suporte de grupo: a EDF da controladora {nome(r.cnpj_kmv)} é referência, não é PD do tomador ' + ('(PD usada)' if r.fonte_pd.startswith(pdm.FONTE_SUPORTE) else '(PD alternativa)') + ('; suporte moderado: 1 rating pior que a controladora' if r.suporte == 'moderado' else ''))
        if E.evento_controladora.iloc[k]: flags.append(f'controladora com {E.evento_controladora.iloc[k]}')
        if not falido and op.cnpj and op.cnpj[:8] in cita: flags.append('fato relevante cita falência: conferir se foi decretada e, se sim, informar falencia = 1')
        if E.sinal_mercado.iloc[k]: flags.append('SICR sinalizado pelo mercado (acompanhamento; não muda o estágio)')
        if P['prioridade_pd'] == 'mercado' and E.sicr_mercado.iloc[k] and not E.sicr_persistente.iloc[k] and est == 1:
            flags.append('SICR de mercado sem persistência' if E.persistencia_verificavel.iloc[k] else 'SICR de mercado: persistência não verificável (falta observação mensal)')
        if r.ultimo_recurso: flags.append('PD de último recurso')
        elif pd.isna(r.pd_mercado): flags.append('sem PD de mercado')
        if n_m == 1 and op.data_vencimento <= data: flags.append('operação vencida: horizonte de 1 mês')
        if meses is not None and not op.carteira_bcb: flags.append(f'carteira BCB assumida: {cart}')
        L.append(dict(id_operacao=op.id_operacao, cnpj=op.cnpj, razao_social=op.razao_social, casamento=r.casamento, cnpj_kmv=r.cnpj_kmv, saldo_devedor=float(op.saldo_devedor), ead=ead,
                      estagio=est, motivo_estagio=E.motivo_estagio.iloc[k], estagio_interno=int(E.estagio_interno.iloc[k]), estagio_atual=op.estagio_atual, dias_atraso=op.dias_atraso,
                      reestruturado_dificuldade_financeira=bool(op.reestruturado_dificuldade_financeira), renegociado_comercial=bool(op.renegociado_comercial),
                      pd_usada=float(r.pd_usada), fonte_pd=r.fonte_pd, pd_alternativa=float(r.pd_alternativa), fonte_pd_alternativa=r.fonte_pd_alternativa,
                      pd_mercado=float(r.pd_mercado), pd_interna=float(r.pd_interna), pd_originacao=float(S.pd_originacao.iloc[k]), fonte_pd_originacao=S.fonte_pd_originacao.iloc[k] or 'não informada',
                      pd_atual_sicr=float(S.pd_atual_sicr.iloc[k]), serie_sicr=S.serie_sicr.iloc[k] or 'sem comparação',
                      pd_originacao_interna=op.pd_originacao, razao_absoluta=float(E.razao_absoluta.iloc[k]), razao_relativa=float(E.razao_relativa.iloc[k]), referencia_setorial=S.referencia_setorial.iloc[k],
                      sicr_mercado=bool(E.sicr_mercado.iloc[k]), sicr_mercado_persistente=bool(E.sicr_persistente.iloc[k]), persistencia_verificavel=bool(E.persistencia_verificavel.iloc[k]),
                      sicr_mercado_sinalizado=bool(E.sinal_mercado.iloc[k]), suporte_nivel=r.suporte, falencia=falido,
                      suporte_grupo=grupo, sem_identificacao=sem_id, pd_ultimo_recurso=bool(r.ultimo_recurso),
                      sicr=bool(E.sicr.iloc[k]), sicr_antecipado_mercado=bool(P['prioridade_pd'] == 'mercado' and est == 2 and E.sicr_persistente.iloc[k] and E.sicr.iloc[k] and E.estagio_interno.iloc[k] == 1),
                      lgd=lgd, lgd_fonte=lgd_fonte, prazo_meses=n_m, ecl_12m=e1, ecl_vida=max(e2, e1), carteira_bcb=cart if est == 3 else '',
                      meses_inadimplencia=np.nan if meses is None else meses, piso_pct=np.nan if meses is None and not falido else pis, piso_aplicado=bool(est == 3 and piso_val > e3_lgd),
                      provisao=ecl, cobertura=ecl / ead, alertas='; '.join(flags), simulada=bool(getattr(op, 'simulada', False))))
    return pd.DataFrame(L)

def resumo_estagios(R):
    """Tabela por estágio: operações, EAD, provisão e cobertura (provisão / EAD), mais o total."""
    g = R.groupby('estagio').agg(operacoes=('id_operacao', 'size'), ead=('ead', 'sum'), provisao=('provisao', 'sum')).reindex([1, 2, 3], fill_value=0).reset_index()
    tot = pd.DataFrame(dict(estagio=['Total'], operacoes=[g.operacoes.sum()], ead=[g.ead.sum()], provisao=[g.provisao.sum()])); g['estagio'] = g.estagio.astype(str); g = pd.concat([g, tot], ignore_index=True)
    g['cobertura'] = np.where(g.ead > 0, g.provisao / g.ead, np.nan); return g

def divergencias(R, n=20):
    """Maiores divergências PD interna × EDF (|ln(interna/EDF)|), uma por companhia (a de maior saldo). Só onde há as duas e a EDF é do próprio tomador (sem suporte de grupo)."""
    D = R[R.pd_interna.notna() & R.pd_mercado.notna() & ~R.suporte_grupo].sort_values('saldo_devedor', ascending=False).drop_duplicates('cnpj').copy()
    D['razao_log'] = np.log(D.pd_interna / D.pd_mercado); D['divergencia_abs'] = D.razao_log.abs(); D['razao'] = D.pd_interna / D.pd_mercado
    return D.sort_values('divergencia_abs', ascending=False).head(n)[['cnpj', 'razao_social', 'pd_interna', 'pd_mercado', 'razao', 'estagio', 'estagio_interno', 'saldo_devedor', 'divergencia_abs']].reset_index(drop=True)

def acompanhamento_mercado(R):
    """Modo interna: operações com SICR sinalizado pelo mercado (não muda o estágio), pela razão relativa decrescente."""
    cols = ['id_operacao', 'razao_social', 'estagio', 'pd_originacao', 'pd_atual_sicr', 'razao_absoluta', 'razao_relativa', 'referencia_setorial', 'sicr_mercado_persistente', 'ead']
    return R[R.sicr_mercado_sinalizado][cols].sort_values('razao_relativa', ascending=False).reset_index(drop=True)

def diagnostico_estagio2(R):
    """Operações de estágio 2: prazo remanescente, ECL 12m, ECL lifetime (nunca abaixo do 12m) e a razão lifetime / 12m."""
    D = R[R.estagio == 2][['id_operacao', 'razao_social', 'prazo_meses', 'ecl_12m', 'ecl_vida']].copy(); D['razao_vida_12m'] = D.ecl_vida / D.ecl_12m.where(D.ecl_12m > 0)
    return D.reset_index(drop=True)

def contagens(R):
    """Contagens dos cartões da aba (e da aba Avisos do XLSX)."""
    return [('Operações', len(R)), *[(f'Estágio {k}: operações', int((R.estagio == k).sum())) for k in (1, 2, 3)], ('Falência decretada', int(R.falencia.sum())), ('PD de último recurso', int(R.pd_ultimo_recurso.sum())),
            ('Sem identificação do tomador', int(R.sem_identificacao.sum())), ('Suporte de grupo', int(R.suporte_grupo.sum())), ('SICR sinalizado pelo mercado', int(R.sicr_mercado_sinalizado.sum())), *[(f'Casamento {c}', int((R.casamento == c).sum())) for c in pdm.CASAMENTOS]]

def fora_da_carteira(R, base):
    """Companhias do KMV que não são tomadoras na base enviada (casamento exato ou raiz), por EDF decrescente, com a variação na semana. Informativo: fora da provisão."""
    dentro = set(R[R.casamento.isin(['exato', 'raiz'])].cnpj_kmv); ctrl = set(R[R.casamento == 'grupo'].cnpj_kmv)
    c = [x for x in base.edf.index if x not in dentro]; e = base.edf.loc[c].astype(float).values; a = base.edf_ant.reindex(c).astype(float).values
    D = pd.DataFrame(dict(cnpj=c, empresa=[base.nomes.get(x, '') for x in c], setor=base.setor.reindex(c).values, edf=e, edf_semana_anterior=a, variacao_semana_pp=(e - a) * 100,
                          controladora_de_tomador=[x in ctrl for x in c]))
    D['posicao_piora'] = D.variacao_semana_pp.where(D.variacao_semana_pp > 0).rank(ascending=False, method='min')
    return D.sort_values('edf', ascending=False).reset_index(drop=True)

def xlsx_resultado(R, resumo, params_df, base_simulada=False, *, data_kmv='', prioridade='interna', ref_piso='', avisos=(), fora=None, arquivo=None, semente=None):
    """Bytes do XLSX auditável: Operacoes (uma linha por operação da base), Resumo, Divergencias, Avisos, Fora_da_carteira, Parametros e Leia-me. Em memória; nada vai a disco."""
    origem = f'base simulada, semente {semente}' if base_simulada else ('SHA-256 do arquivo enviado: ' + hashlib.sha256(arquivo).hexdigest() if arquivo is not None else 'arquivo não informado')
    leia = pd.DataFrame([('Aviso', 'Ferramenta de apoio: não substitui o modelo do banco.'), ('Data-base do KMV', data_kmv), ('Regra prioridade_pd ativa', prioridade),
                         ('Pisos do estágio 3 (versão da Res. BCB 352)', ref_piso), ('Origem da base', ('BASE SIMULADA: nenhuma operação é real. ' if base_simulada else '') + origem),
                         ('Limiares de SICR, LGD e CCF padrão', 'premissas da ferramenta (aba Parametros)')], columns=['item', 'valor'])
    av = pd.DataFrame([('aviso', a, np.nan) for a in avisos] + [('contagem', k, v) for k, v in contagens(R)], columns=['tipo', 'descricao', 'valor'])
    sm = acompanhamento_mercado(R)
    if len(sm): av = pd.concat([av, pd.DataFrame(dict(tipo='SICR sinalizado pelo mercado', descricao=(sm.id_operacao + ' · ' + sm.razao_social).values, estagio=sm.estagio.values,
                                                      razao_absoluta=sm.razao_absoluta.values, razao_relativa=sm.razao_relativa.values))], ignore_index=True)
    if fora is None: fora = pd.DataFrame(columns=['cnpj', 'empresa', 'setor', 'edf', 'edf_semana_anterior', 'variacao_semana_pp', 'controladora_de_tomador', 'posicao_piora'])
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine='openpyxl') as xw:
        for nome, df in (('Operacoes', R), ('Resumo', resumo), ('Divergencias', divergencias(R, 50)), ('Avisos', av), ('Fora_da_carteira', fora), ('Parametros', params_df), ('Leia-me', leia)):
            df.to_excel(xw, sheet_name=nome, index=False)
    return bio.getvalue()
