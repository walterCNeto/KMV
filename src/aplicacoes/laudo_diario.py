"""Laudo diário de marcação (equivalente ao BTAR): saida/historico/laudos/laudo_AAAA-MM-DD.xlsx, com critério, fonte, dados usados, comparáveis, desvios, alertas e overrides de cada papel.
Overrides manuais em overrides_marcacao.csv (papel, data = data-base em que vale, pu, responsavel, justificativa): todos os campos são obrigatórios; o PU do critério fica no laudo."""
import io, os
import numpy as np, pandas as pd
from aplicacoes import marcacao as mc

AQUI = os.path.dirname(os.path.abspath(__file__))
OVERRIDES = os.path.join(AQUI, 'overrides_marcacao.csv')
CAMPOS_OVERRIDE = ['papel', 'data', 'pu', 'responsavel', 'justificativa']
PASTA = 'laudos'

def le_overrides(data, path=OVERRIDES):
    """Overrides da data-base. Linha sem responsável, data, justificativa ou PU válido, ou papel repetido na data, é erro: override sem trilha não entra."""
    vazio = pd.DataFrame(columns=CAMPOS_OVERRIDE)
    if not os.path.exists(path): return vazio
    x = pd.read_csv(path, dtype=str).dropna(how='all')
    if not len(x): return vazio
    ruins = x[CAMPOS_OVERRIDE].fillna('').apply(lambda s: s.str.strip() == '').any(axis=1) | pd.to_numeric(x.pu, errors='coerce').isna() | (pd.to_numeric(x.pu, errors='coerce') < 0)
    if ruins.any(): raise ValueError(f'overrides incompletos ou com PU inválido (exigem {", ".join(CAMPOS_OVERRIDE)}): {", ".join(x.papel[ruins].fillna("?"))}')
    x = x.assign(data=pd.to_datetime(x.data).dt.strftime('%Y-%m-%d'), pu=x.pu.astype(float))
    x = x[x.data == f'{pd.Timestamp(data):%Y-%m-%d}'][CAMPOS_OVERRIDE]
    if x.papel.duplicated().any(): raise ValueError(f'mais de um override na data para: {", ".join(x.papel[x.papel.duplicated()])}')
    return x.reset_index(drop=True)

def aplica_overrides(M, O, fluxos, curva):
    """Substitui o PU marcado pelo do override e recalcula % do par, taxa e spread; guarda o PU do critério em pu_sem_override. O PU informado à mão é insumo não observável: nível 3."""
    M = M.copy(); M['override'] = False; M['pu_sem_override'] = np.nan
    for c in ('override_responsavel', 'override_data', 'override_justificativa'): M[c] = ''
    for o in O.itertuples():
        for i in M.index[M.papel == o.papel]:
            x = M.loc[i]
            M.loc[i, ['override', 'pu_sem_override', 'pu']] = [True, x.pu, o.pu]
            M.loc[i, ['override_responsavel', 'override_data', 'override_justificativa']] = [o.responsavel, o.data, o.justificativa]
            M.loc[i, 'nivel_cpc46'] = 3
            M.loc[i, 'pct_par'] = 100 * o.pu / x.pu_par if x.pu_par > 0 else np.nan
            F = fluxos.get(o.papel); idx, dur = x.indexador, x.duration
            novos = dict.fromkeys(('taxa_pct', 'taxa_pct_di', 'taxa_di_mais', 'spread_bps'), np.nan)
            if F is not None and len(F) and idx in mc.IDX and dur > 0 and o.pu > 0 and x.degrau != 'D':
                novos = dict(taxa_pct=mc.taxa_de_pu(F, curva, idx, o.pu), taxa_pct_di=mc.pct_di_de_pu(F, curva, idx, o.pu), taxa_di_mais=mc.di_mais_de_pu(F, curva, idx, o.pu),
                             spread_bps=mc.spread_de_pu(F, curva, idx, o.pu, dur))
            for k, v in novos.items(): M.loc[i, k] = v
    return M

# ------------------------------------------------------------------ laudo
def _fonte(x):
    if x.override: return f'override manual de {x.override_responsavel}'
    g = str(x.degrau)
    if g == '1': return 'B3: negócios extragrupo do papel'
    if g == '2': return 'ANBIMA: taxa indicativa do papel'
    if g == '2b': return 'B3: negócios intragrupo do papel'
    if g == '3': return 'curva do emissor (outros papéis)'
    if g == '4': return 'comparáveis e modelo'
    if g == '5': return 'modelo (PD implícita + ℓ)'
    if g in ('6', '6g'): return 'curva de spread por rating/setor e duration'
    if g == 'D': return 'default: B3 ou recuperação (ver dados usados)'
    return 'sem marcação'

def _dados(x, a):
    g = str(x.degrau)
    n = lambda v, f: '-' if pd.isna(v) else format(v, f)
    if g in ('1', '2b'): return f'{int(x.n_negocios)} negócios na janela, volume R$ {n(x.volume_janela, ",.2f")}, {int(x.dias_com_negocio)} dia(s)'
    if g == '2': return f'taxa indicativa {n(a.get("taxa_indicativa", np.nan), ".4f")}%, PU ANBIMA {n(a.get("pu_anbima", np.nan), ".6f")}'
    if g == '3': return f'{int(x.n_emissor)} papéis do emissor'
    if g == '4': return f'{int(x.n_comparaveis)} comparáveis (peso {n(x.peso_comparaveis, ".2f")}), modelo (peso {n(x.peso_modelo, ".2f")})'
    if g == '5': return 'spread do modelo' + (f' com prêmio de isenção {x.premio_isencao_bps:+.1f} bps' if pd.notna(x.premio_isencao_bps) else '')
    if g in ('6', '6g'): return f'célula {x.celula_curva}, {int(x.n_celula)} papéis'
    if g == 'D': return str(x.default_evento)
    return str(x.metodo)

def _alertas(x):
    a = []
    if x.teto_resgate: a.append(f'teto_resgate (PU do critério {x.pu_sem_teto:.6f})')
    if getattr(x, 'callable_sem_preco', False) == True: a.append('callable sem preço de recompra: PU não limitado; informar em resgates_manual.csv')
    if x.iminencia_default: a.append(f'iminencia_default: {x.iminencia_motivo}; fator sugerido {"-" if pd.isna(x.fator_sugerido) else format(x.fator_sugerido, ".4f")}')
    if x.alerta_snd == True: a.append(f'alerta_snd: {x.alerta_snd_evento}')
    if x.flag_desvio_emissor == True: a.append('desvio do emissor acima do p90')
    if x.flag_emissao == True: a.append('emissão implícita diverge do cadastro')
    if str(x.degrau) == '6g': a.append('curva genérica (6g)')
    if isinstance(x.flags, str) and x.flags: a.append(x.flags)
    return '; '.join(a)

COLUNAS_LAUDO = ['papel', 'tipo', 'emissor', 'indexador', 'vencimento', 'duration', 'criterio', 'nivel_cpc46', 'fonte', 'dados_usados', 'comparaveis', 'pu', 'pct_par', 'taxa_pct', 'spread_bps',
                 'pu_min', 'pu_max', 'pu_modelo', 'dif_modelo_pu', 'dif_modelo_bps', 'desvio_emissor_bps', 'p90_emissor_bps', 'dif_emissao_pp', 'alertas',
                 'override', 'pu_sem_override', 'override_responsavel', 'override_data', 'override_justificativa', 'ordem_fontes']

def monta(M, P):
    """(laudo por papel, comparáveis). M: marcação da rodada; P: insumos (marcacao_rodada)."""
    from aplicacoes import marcacao_rodada as mr
    U = P[mr.universo_mask(P)]; insumos = {a['papel']: a for a in P.to_dict('records')}; comp, nomes = [], []
    for x in M.itertuples():
        a = insumos.get(x.papel, {}); usados = []
        if str(x.degrau) in ('3', '4'):
            e, c = mc.conjunto_comparaveis(U, a)
            grupo, rotulo = (e, 'mesmo emissor') if str(x.degrau) == '3' else (c, 'comparável')
            usados = sorted(grupo.papel)
            comp += [dict(papel=x.papel, uso=rotulo, comparavel=y.papel, grau=y.grau, duration=y.duration, spread_bps=y.spread_ind) for y in grupo.itertuples()]
        nomes.append(', '.join(usados))
    L = M.assign(criterio=M.metodo, comparaveis=nomes, fonte=[_fonte(x) for x in M.itertuples()], dados_usados=[_dados(x, insumos.get(x.papel, {})) for x in M.itertuples()],
                 alertas=[_alertas(x) for x in M.itertuples()])
    return L[COLUNAS_LAUDO], pd.DataFrame(comp, columns=['papel', 'uso', 'comparavel', 'grau', 'duration', 'spread_bps'])

def grava(hist, data, M, P, negocios, parametros):
    """Grava o XLSX do dia e devolve o caminho. Abas: Laudo, Comparaveis, Negocios (os da janela dos papéis marcados por negócios ou em default), Overrides e Parametros."""
    L, C = monta(M, P)
    N = negocios[negocios.papel.isin(set(M.papel[M.degrau.astype(str).isin(['1', '2b', 'D'])]))] if negocios is not None and len(negocios) else pd.DataFrame(columns=['papel', 'data'])
    if len(N): N = N[(N.data >= f'{mc.inicio_janela(data, mc.N_DIAS):%Y-%m-%d}') & (N.data <= data)]
    O = M[M.override][['papel', 'pu_sem_override', 'pu', 'override_responsavel', 'override_data', 'override_justificativa']]
    Q = pd.DataFrame([dict(parametro=k, valor=str(v)) for k, v in dict(data_base=data, **parametros).items()])
    pasta = os.path.join(hist, PASTA); os.makedirs(pasta, exist_ok=True); destino = os.path.join(pasta, f'laudo_{data}.xlsx')
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine='openpyxl') as xw:
        for nome, df in (('Laudo', L), ('Comparaveis', C), ('Negocios', N), ('Overrides', O), ('Parametros', Q)):
            df.to_excel(xw, sheet_name=nome, index=False)
    with open(destino, 'wb') as f: f.write(bio.getvalue())
    return destino
