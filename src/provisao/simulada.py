"""Carteira corporate SIMULADA e reprodutível (semente fixa): 150 operações em companhias reais da amostra KMV (CNPJ exato, filiais e subsidiárias), em empresas fictícias sem ações e sem CNPJ.
Nenhuma operação é real: as exposições, taxas, atrasos e PDs internas são sorteados. Todas as linhas têm simulada=True.
PD na originação = EDF histórica do KMV (painel trimestral) na data_contratacao, sem ruído; PD interna = EDF atual com ruído, para a comparação.
Incidência calibrada: estágio 2 ≈ 12% (SICR + atraso) e estágio 3 ≈ 3% (atraso, reestruturação e evento formal). O SICR é calibrado pela ESCOLHA da data de contratação: a proporção
natural (EDF atual / EDF histórica) é bem maior, então esta base não serve de evidência sobre a frequência de SICR no mercado."""
import numpy as np, pandas as pd
import migracao
from . import layout, pd as pdm, ecl

SEMENTE = 4966
N_PADRAO = 150
SETORES_FICT = ['Energia Elétrica', 'Comércio (Atacado e Varejo)', 'Construção Civil, Mat. Constr. e Decoração', 'Metalurgia e Siderurgia', 'Têxtil e Vestuário', 'Serviços Transporte e Logística', 'Alimentos',
                'Agricultura (Açúcar, Álcool e Cana)']

def _cnpj_ficticio(i):
    """CNPJ de 14 dígitos com raiz 99… (fora da faixa de empresas reais da base) e sufixo de filial 0001; dígitos verificadores não são calculados (empresa fictícia)."""
    return f'99{i:06d}0001{i % 100:02d}'

def _n(k, n): return int(round(k * n / N_PADRAO))

def gera(base, n=N_PADRAO, semente=SEMENTE, data_base=None):
    """DataFrame no layout (já com a coluna simulada=True). base: pd.Base com as companhias do KMV; data_base padrão = data da rodada."""
    rng = np.random.default_rng(semente); db = pd.Timestamp(data_base or base.data); P = ecl.carrega_params(); esc = migracao.carrega_escala()
    eventos_raiz = {c[:8] for c in base.eventos}
    reais = sorted(c for c in base.edf[base.edf > 0].index if c[:8] not in eventos_raiz)
    em_evento = sorted(c for c in base.edf.index if c in base.eventos)
    raizes = {c[:8] for c in base.edf.index}; validas = set(reais)
    subs = sorted(e for e, c in base.controladores.items() if e[:8] not in raizes and c in validas and e[:8] not in eventos_raiz)
    hist = {c: (g.data.values.astype('datetime64[ns]'), g.EDF.values) for c, g in base.painel.sort_values('data').groupby('cnpj')} if len(base.painel) else {}
    idades = range(3, 49); datas = {m: db - pd.DateOffset(months=m) for m in idades}; cache = {}

    def opcoes(c):
        """idade em meses -> (EDF do painel na contratação ou NaN, é SICR?)."""
        if c not in cache:
            atual, o = pdm.pd_mercado(c, base)[0], {}
            d, v = hist.get(c, (np.array([], 'datetime64[ns]'), np.array([])))
            for m in idades:
                i = np.searchsorted(d, np.datetime64(datas[m], 'ns'), side='right') - 1
                po = float(v[i]) if i >= 0 and (datas[m] - pd.Timestamp(d[i])).days <= 200 else np.nan
                o[m] = (po, bool(po > 0 and atual / po >= P['sicr_rel'] and atual - po >= P['sicr_abs']))
            cache[c] = o
        return cache[c]

    n_fil, n_sub, n_sem, n_fic = (_n(8, n) if reais else 0), (_n(8, n) if subs else 0), _n(5, n), _n(38, n)
    n_ev = 1 if em_evento else 0; n_real = n - n_fil - n_sub - n_sem - n_fic - n_ev
    tipos = ['real'] * n_real + ['filial'] * n_fil + ['subsidiaria'] * n_sub + ['ficticia'] * n_fic + ['sem_cnpj'] * n_sem + ['evento'] * n_ev
    casadas = [k for k, t in enumerate(tipos) if t in ('real', 'filial', 'subsidiaria')]
    quer_sicr = set(rng.choice(casadas, min(_n(11, n), len(casadas)), replace=False).tolist())
    cn_f = [_cnpj_ficticio(int(k)) for k in rng.integers(1, 30, n_fic)]
    ficticias = {c: (f'Empresa Fictícia {i + 1:02d} S.A.', SETORES_FICT[i % len(SETORES_FICT)]) for i, c in enumerate(sorted(set(cn_f)))}
    L, i_fic, i_sem = [], 0, 0
    for k, tipo in enumerate(tipos):
        casada = tipo in ('real', 'filial', 'subsidiaria', 'evento')
        if casada:
            for _ in range(500):
                emissor = str(rng.choice(subs)) if tipo == 'subsidiaria' else None
                ck = base.controladores[emissor] if emissor else str(rng.choice(em_evento if tipo == 'evento' else reais))
                o = opcoes(ck); alvo = k in quer_sicr
                serve = [m for m in idades if o[m][1] == alvo and not np.isnan(o[m][0])]
                if not serve and not alvo and all(np.isnan(v[0]) for v in o.values()): serve = list(idades)     # companhia sem painel
                if serve or tipo == 'evento': break
            idade = int(rng.choice(serve or list(idades))); po = o[idade][0]; edf = pdm.pd_mercado(ck, base)[0]
            if tipo == 'subsidiaria': c, nome, setor = emissor, base.nomes_grupo.get(emissor) or f'Subsidiária {emissor}', base.setor.get(ck, '')
            else:
                c = ck[:8] + '0002' + f'{k % 100:02d}' if tipo == 'filial' else ck
                nome, setor = base.nomes.get(ck, f'Companhia KMV {ck}') + (' (filial)' if tipo == 'filial' else ''), base.setor.get(ck, '')
        else:
            edf = float(np.clip(np.exp(rng.normal(np.log(0.03), 1.1)), 0.0007, 0.4)); po = edf
            if tipo == 'ficticia': c = cn_f[i_fic]; nome, setor = ficticias[c]; i_fic += 1
            else: c, nome, setor = '', f'Tomador não identificado {i_sem + 1:02d}', ''; i_sem += 1
            idade = int(rng.integers(3, 49))
        saldo = float(np.round(np.exp(rng.normal(np.log(6e6), 1.0)), -3)); amort = str(rng.choice(layout.AMORTIZACOES, p=[.35, .35, .30]))
        prazo = int(rng.integers(max(idade + 3, 12), idade + 72)); contr = db - pd.DateOffset(months=idade); venc = contr + pd.DateOffset(months=prazo)
        mod = str(rng.choice(layout.MODALIDADES[:5], p=[.4, .3, .1, .1, .1])); gar = str(rng.choice(layout.GARANTIAS, p=[.30, .15, .20, .10, .15, .05, .05]))
        ruido = float(rng.normal(0.0, 0.5)); tem_int = rng.random() < (0.9 if casada else 0.6)
        if not casada: ruido = min(ruido, float(np.log(0.95 * P['sicr_rel'])))                # sem EDF, o ruído não pode fabricar SICR
        if tipo == 'sem_cnpj': tem_int = i_sem > 2                                            # as duas primeiras ficam com PD de último recurso
        pd_int = float(np.clip(edf * np.exp(ruido), 0.0005, 0.9)) if tem_int else np.nan
        grau = str(migracao.edf_para_grau(np.array([pd_int if tem_int else edf]), esc)[0]) if rng.random() < (0.7 if casada else 0.8) else ''
        lim = float(np.round(saldo * rng.uniform(0.05, 0.4), -3)) if rng.random() < 0.3 else 0.0
        L.append(dict(id_operacao=f'SIM{k + 1:04d}', cnpj=c, razao_social=nome, setor=setor, modalidade=mod, data_contratacao=contr.normalize(), data_vencimento=venc.normalize(), tipo_amortizacao=amort,
                      saldo_devedor=saldo, taxa_efetiva_aa=float(np.round(rng.uniform(0.09, 0.26), 4)), limite_nao_utilizado=lim, ccf=np.nan, lgd=np.nan, tipo_garantia=gar,
                      valor_garantia=float(np.round(saldo * rng.uniform(0.3, 1.4), -3)) if gar != 'sem_garantia' else np.nan, dias_atraso=0,
                      reestruturado_dificuldade_financeira=False, renegociado_comercial=bool(rng.random() < 0.05),
                      carteira_bcb=str(rng.choice(layout.CARTEIRAS, p=[.1, .25, .35, .2, .1])), pd_interna_12m=pd_int, rating_interno=grau, pd_originacao=po, estagio_atual=np.nan, simulada=True))
    D = pd.DataFrame(L)
    # atrasos e reestruturação só em operações que não são SICR nem de companhia em evento
    livres = rng.permutation([k for k, t in enumerate(tipos) if k not in quer_sicr and t != 'evento']).tolist()
    def pega(valores):
        for v in valores: D.loc[livres.pop(), 'dias_atraso'] = v
    pega([95, 150, 400][:_n(3, n)])
    for _ in range(_n(1, n)): D.loc[livres.pop(), 'reestruturado_dificuldade_financeira'] = True
    pega(([35, 35, 45, 45, 60, 60, 75] * 2)[:_n(7, n)])
    pega(([5, 20] * n)[:_n(12, n)])                                                       # atrasos curtos, sem efeito no estágio
    D['estagio_atual'] = np.where((D.dias_atraso > 90) | D.reestruturado_dificuldade_financeira, 3, np.where(D.dias_atraso > 30, 2, 1)).astype(float)   # contabilização do banco simulada
    return D
