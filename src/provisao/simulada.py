"""Carteira corporate SIMULADA e reprodutível (semente fixa): ~150 operações, 70% em companhias reais da amostra KMV e 30% em empresas fictícias sem ações.
Nenhuma operação é real: as exposições, taxas, atrasos e PDs internas são sorteados. Todas as linhas têm simulada=True."""
import numpy as np, pandas as pd
import migracao
from . import layout, pd as pdm

SEMENTE = 4966
N_PADRAO = 150
SETORES_FICT = ['Energia Elétrica', 'Comércio (Atacado e Varejo)', 'Construção Civil, Mat. Constr. e Decoração', 'Metalurgia e Siderurgia', 'Têxtil e Vestuário', 'Serviços Transporte e Logística', 'Alimentos',
                'Agricultura (Açúcar, Álcool e Cana)']

def _cnpj_ficticio(i):
    """CNPJ de 14 dígitos com raiz 99… (fora da faixa de empresas reais da base) e sufixo de filial 0001; dígitos verificadores não são calculados (empresa fictícia)."""
    return f'99{i:06d}0001{i % 100:02d}'

def gera(base, n=N_PADRAO, semente=SEMENTE, data_base=None):
    """DataFrame no layout (já com a coluna simulada=True). base: pd.Base com as companhias do KMV; data_base padrão = data da rodada."""
    rng = np.random.default_rng(semente); db = pd.Timestamp(data_base or base.data)
    reais = base.edf[(base.edf > 0)].index.to_numpy(); n_real = int(round(0.7 * n)); n_fic = n - n_real
    cn = rng.choice(reais, n_real, replace=True) if len(reais) else np.array([], dtype=str)
    cn_f = np.array([_cnpj_ficticio(int(k)) for k in rng.integers(1, 46, n_fic)])
    ficticias = {c: (f'Empresa Fictícia {i + 1:02d} S.A.', SETORES_FICT[i % len(SETORES_FICT)]) for i, c in enumerate(sorted(set(cn_f)))}
    esc = migracao.carrega_escala()
    L = []
    for k in range(n):
        real = k < n_real; c = cn[k] if real else cn_f[k - n_real]
        nome, setor = (base.nomes.get(c, f'Companhia KMV {c}'), base.setor.get(c, '')) if real else ficticias[c]
        edf = float(base.edf[c]) if real else float(np.clip(np.exp(rng.normal(np.log(0.03), 1.1)), 0.0007, 0.4))
        saldo = float(np.round(np.exp(rng.normal(np.log(6e6), 1.0)), -3)); amort = rng.choice(layout.AMORTIZACOES, p=[.35, .35, .30])
        idade = int(rng.integers(3, 49)); prazo = int(rng.integers(max(idade + 3, 12), idade + 72))
        contr = db - pd.DateOffset(months=idade); venc = contr + pd.DateOffset(months=prazo)
        mod = rng.choice(layout.MODALIDADES[:5], p=[.4, .3, .1, .1, .1]); gar = rng.choice(layout.GARANTIAS, p=[.30, .15, .20, .10, .15, .05, .05])
        atraso = int(rng.choice([0, 5, 20, 35, 60, 95, 150, 400], p=[.78, .05, .04, .04, .03, .03, .02, .01]))
        pd_int = float(np.clip(edf * np.exp(rng.normal(0.0, 0.7)), 0.0005, 0.9)) if rng.random() < (0.9 if real else 0.6) else np.nan
        pd_ori = float(np.clip(edf * np.exp(rng.normal(-0.2, 0.6)), 0.0005, 0.9)) if (not real or rng.random() < 0.5) else np.nan
        grau = migracao.edf_para_grau(np.array([pd_int if not np.isnan(pd_int) else edf]), esc)[0] if rng.random() < (0.8 if not real else 0.7) else ''
        lim = float(np.round(saldo * rng.uniform(0.05, 0.4), -3)) if rng.random() < 0.3 else 0.0
        L.append(dict(id_operacao=f'SIM{k + 1:04d}', cnpj=c, razao_social=nome, setor=setor, modalidade=mod, data_contratacao=contr.normalize(), data_vencimento=venc.normalize(), tipo_amortizacao=amort,
                      saldo_devedor=saldo, taxa_efetiva_aa=float(np.round(rng.uniform(0.09, 0.26), 4)), limite_nao_utilizado=lim, ccf=np.nan, lgd=np.nan, tipo_garantia=gar,
                      valor_garantia=float(np.round(saldo * rng.uniform(0.3, 1.4), -3)) if gar != 'sem_garantia' else np.nan, dias_atraso=atraso, renegociado=bool(rng.random() < 0.05),
                      carteira_bcb=rng.choice(layout.CARTEIRAS, p=[.1, .25, .35, .2, .1]), pd_interna_12m=pd_int, rating_interno=grau, pd_originacao=pd_ori, estagio_atual=np.nan, simulada=True))
    D = pd.DataFrame(L)
    D['estagio_atual'] = np.where(D.dias_atraso > 90, 3, np.where(D.dias_atraso > 30, 2, 1)).astype(float)       # contabilização do banco simulada: só pelo atraso
    return D
