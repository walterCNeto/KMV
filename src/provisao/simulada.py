"""Carteira corporate SIMULADA e reprodutível (semente fixa): 150 operações em companhias reais da amostra KMV (CNPJ exato, filiais e subsidiárias), em empresas fictícias sem ações e sem CNPJ.
Nenhuma operação é real: as exposições, taxas, atrasos e PDs internas são sorteados. Todas as linhas têm simulada=True.
PD interna ESTÁVEL (TTC): média da EDF do painel nos últimos 12 trimestres da companhia (mínimo 4), levada ao grau G1..G9 da escala mestra e devolvida como a PD do centro do grau (pd_ref), com o
rating_interno coerente; o ruído é só de ±1 grau, com probabilidade baixa, fixo por companhia. Empresas sem ações: grau sorteado. pd_originacao é a mesma PD interna na data da contratação
(mesma série); a originação de mercado o motor lê do painel.
Só os atrasos, a reestruturação e o evento formal são dosados (cerca de 5% no estágio 2 por atraso e 3% no estágio 3). As datas de contratação são uniformes entre 3 e 48 meses, sem escolha:
o SICR sai como o mercado mandar."""
import numpy as np, pandas as pd
import migracao
from . import layout, pd as pdm

SEMENTE = 4966
N_PADRAO = 150
SETORES_FICT = ['Energia Elétrica', 'Comércio (Atacado e Varejo)', 'Construção Civil, Mat. Constr. e Decoração', 'Metalurgia e Siderurgia', 'Têxtil e Vestuário', 'Serviços Transporte e Logística', 'Alimentos',
                'Agricultura (Açúcar, Álcool e Cana)']
TRIMESTRES_TTC, MIN_TRIMESTRES = 12, 4
P_RUIDO = 0.10          # probabilidade de o rating ficar um grau acima (e a mesma de ficar um grau abaixo)

def _cnpj_ficticio(i):
    """CNPJ de 14 dígitos com raiz 99… (fora da faixa de empresas reais da base) e sufixo de filial 0001; dígitos verificadores não são calculados (empresa fictícia)."""
    return f'99{i:06d}0001{i % 100:02d}'

def _n(k, n): return int(round(k * n / N_PADRAO))

def historico_edf(base):
    """cnpj -> (datas, EDF) do painel trimestral, em ordem."""
    return {c: (g.data.values.astype('datetime64[ns]'), g.EDF.values) for c, g in base.painel.sort_values('data').groupby('cnpj')} if len(base.painel) else {}

def indice_ttc(hist, c, data, esc):
    """Índice do grau (0 = G1) da média da EDF nos últimos TRIMESTRES_TTC trimestres da companhia até `data`; None com menos de MIN_TRIMESTRES."""
    d, v = hist.get(c, (np.array([], 'datetime64[ns]'), np.array([])))
    x = v[:np.searchsorted(d, np.datetime64(data, 'ns'), side='right')][-TRIMESTRES_TTC:]
    if len(x) < MIN_TRIMESTRES: return None
    return list(esc.grau).index(migracao.edf_para_grau(np.array([x.mean()]), esc)[0])

def gera(base, n=N_PADRAO, semente=SEMENTE, data_base=None):
    """DataFrame no layout (já com a coluna simulada=True). base: pd.Base com as companhias do KMV; data_base padrão = data da rodada."""
    rng = np.random.default_rng(semente); db = pd.Timestamp(data_base or base.data); esc = migracao.carrega_escala()
    eventos_raiz = {c[:8] for c in base.eventos}
    reais = sorted(c for c in base.edf[base.edf > 0].index if c[:8] not in eventos_raiz)
    em_evento = sorted(c for c in base.edf.index if c in base.eventos)
    raizes = {c[:8] for c in base.edf.index}; validas = set(reais)
    subs = sorted(e for e, c in base.controladores.items() if e[:8] not in raizes and c in validas and e[:8] not in eventos_raiz)
    hist = historico_edf(base); ruido = {}
    rng_r = np.random.default_rng([semente, 1])     # ratings em gerador próprio: não altera o sorteio da carteira
    def nota(chave, i):
        """(grau, PD do centro) do índice i com o ruído de ±1 grau da companhia."""
        if chave not in ruido: ruido[chave] = int(rng_r.choice([-1, 0, 1], p=[P_RUIDO, 1 - 2 * P_RUIDO, P_RUIDO]))
        j = int(np.clip(i + ruido[chave], 0, len(esc) - 1)); return str(esc.grau.iloc[j]), float(esc.pd_ref.iloc[j])
    sorteado = {}       # empresa sem ações: índice do grau, o mesmo em todas as operações dela

    n_fil, n_sub, n_sem, n_fic = (_n(8, n) if reais else 0), (_n(8, n) if subs else 0), _n(5, n), _n(38, n)
    n_ev = 1 if em_evento else 0; n_real = n - n_fil - n_sub - n_sem - n_fic - n_ev
    tipos = ['real'] * n_real + ['filial'] * n_fil + ['subsidiaria'] * n_sub + ['ficticia'] * n_fic + ['sem_cnpj'] * n_sem + ['evento'] * n_ev
    cn_f = [_cnpj_ficticio(int(k)) for k in rng.integers(1, 30, n_fic)]
    ficticias = {c: (f'Empresa Fictícia {i + 1:02d} S.A.', SETORES_FICT[i % len(SETORES_FICT)]) for i, c in enumerate(sorted(set(cn_f)))}
    L, i_fic, i_sem = [], 0, 0
    for k, tipo in enumerate(tipos):
        casada = tipo in ('real', 'filial', 'subsidiaria', 'evento')
        if casada:
            emissor = str(rng.choice(subs)) if tipo == 'subsidiaria' else None
            ck = base.controladores[emissor] if emissor else str(rng.choice(em_evento if tipo == 'evento' else reais))
            idade = int(rng.integers(3, 49)); i0, i1 = indice_ttc(hist, ck, db - pd.DateOffset(months=idade), esc), indice_ttc(hist, ck, db, esc)
            po = np.nan if i0 is None else nota(ck, i0)[1]; grau, pd_ttc = ('', np.nan) if i1 is None else nota(ck, i1)
            if tipo == 'subsidiaria': c, nome, setor = emissor, base.nomes_grupo.get(emissor) or f'Subsidiária {emissor}', base.setor.get(ck, '')
            else:
                c = ck[:8] + '0002' + f'{k % 100:02d}' if tipo == 'filial' else ck
                nome, setor = base.nomes.get(ck, f'Companhia KMV {ck}') + (' (filial)' if tipo == 'filial' else ''), base.setor.get(ck, '')
        else:
            if tipo == 'ficticia': c = cn_f[i_fic]; nome, setor = ficticias[c]; i_fic += 1
            else: c, nome, setor = '', f'Tomador não identificado {i_sem + 1:02d}', ''; i_sem += 1
            chave = c or nome; latente = float(np.clip(np.exp(rng.normal(np.log(0.03), 1.1)), 0.0007, 0.4))
            if chave not in sorteado: sorteado[chave] = list(esc.grau).index(migracao.edf_para_grau(np.array([latente]), esc)[0])
            grau, pd_ttc = str(esc.grau.iloc[sorteado[chave]]), float(esc.pd_ref.iloc[sorteado[chave]]); po = pd_ttc     # sem série: rating sorteado e estável
            idade = int(rng.integers(3, 49))
        saldo = float(np.round(np.exp(rng.normal(np.log(6e6), 1.0)), -3)); amort = str(rng.choice(layout.AMORTIZACOES, p=[.35, .35, .30]))
        prazo = int(rng.integers(max(idade + 3, 12), idade + 72)); contr = db - pd.DateOffset(months=idade); venc = contr + pd.DateOffset(months=prazo)
        mod = str(rng.choice(layout.MODALIDADES[:5], p=[.4, .3, .1, .1, .1])); gar = str(rng.choice(layout.GARANTIAS, p=[.30, .15, .20, .10, .15, .05, .05]))
        rng.normal()                                                      # posição mantida no sorteio (antes: ruído contínuo da PD interna)
        tem_int = rng.random() < (0.9 if casada else 0.6) and bool(grau); com_rating = rng.random() < (0.7 if casada else 0.8)
        if tipo == 'sem_cnpj': tem_int = i_sem > 2                                            # as duas primeiras ficam com PD de último recurso
        pd_int = pd_ttc if tem_int else np.nan
        if not tem_int and not com_rating: grau = ''                                          # sem PD interna, o rating às vezes também falta
        lim = float(np.round(saldo * rng.uniform(0.05, 0.4), -3)) if rng.random() < 0.3 else 0.0
        L.append(dict(id_operacao=f'SIM{k + 1:04d}', cnpj=c, razao_social=nome, setor=setor, modalidade=mod, data_contratacao=contr.normalize(), data_vencimento=venc.normalize(), tipo_amortizacao=amort,
                      saldo_devedor=saldo, taxa_efetiva_aa=float(np.round(rng.uniform(0.09, 0.26), 4)), limite_nao_utilizado=lim, ccf=np.nan, lgd=np.nan, tipo_garantia=gar,
                      valor_garantia=float(np.round(saldo * rng.uniform(0.3, 1.4), -3)) if gar != 'sem_garantia' else np.nan, dias_atraso=0,
                      reestruturado_dificuldade_financeira=False, renegociado_comercial=bool(rng.random() < 0.05), falencia=False,
                      carteira_bcb=str(rng.choice(layout.CARTEIRAS, p=[.1, .25, .35, .2, .1])), pd_interna_12m=pd_int, rating_interno=grau, pd_originacao=po, estagio_atual=np.nan, simulada=True))
    D = pd.DataFrame(L)
    livres = rng.permutation([k for k, t in enumerate(tipos) if t != 'evento']).tolist()      # sorteio independente do SICR
    def pega(valores):
        for v in valores: D.loc[livres.pop(), 'dias_atraso'] = v
    pega([95, 150, 400][:_n(3, n)])
    for _ in range(_n(1, n)): D.loc[livres.pop(), 'reestruturado_dificuldade_financeira'] = True
    pega(([35, 35, 45, 45, 60, 60, 75] * 2)[:_n(7, n)])
    pega(([5, 20] * n)[:_n(12, n)])                                                       # atrasos curtos, sem efeito no estágio
    D['estagio_atual'] = np.where((D.dias_atraso > 90) | D.reestruturado_dificuldade_financeira | D.falencia, 3, np.where(D.dias_atraso > 30, 2, 1)).astype(float)   # contabilização do banco simulada
    return D
