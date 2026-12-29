"""Planilha de resultados analíticos de uma rodada (papéis marcados e companhias analisadas), com valores crus.
Usada pelo botão do topo do app: xlsx_bytes(hist, data) devolve os bytes do XLSX; sem nenhuma formatação de exibição."""
import glob, io, os, re
import numpy as np, pandas as pd
import migracao, versao_edf

COL_PAPEIS = [('papel', 'papel'), ('emissor', 'emissor'), ('tipo', 'tipo'), ('indexador', 'indexador'), ('vencimento', 'vencimento'), ('duration', 'duration_anos'),
              ('degrau', 'degrau'), ('nivel_cpc46', 'nivel_cpc46'), ('taxa_pct', 'taxa_mercado_pct'), ('spread_bps', 'spread_bps'), ('pu', 'pu'), ('pct_par', 'pct_pu_par'),
              ('p90_bps', 'faixa_bps'), ('flag_default', 'flag_default_D'), ('alerta_snd', 'flag_alerta_snd'), ('flag_desvio_emissor', 'flag_desvio_emissor'), ('flag_6g', 'flag_6g'), ('flag_isento', 'flag_isento'), ('teto_resgate', 'flag_teto_resgate'), ('iminencia_default', 'flag_iminencia_default'), ('fator_sugerido', 'fator_sugerido_pd12m')]


def rodada_anterior(hist, data):
    """Última rodada anterior a `data` com a coluna EDF (None se não houver)."""
    ds = sorted(re.search(r'resultado_(\d{4}-\d{2}-\d{2})\.csv$', f).group(1) for f in glob.glob(os.path.join(hist, 'resultado_????-??-??.csv')) if not os.path.basename(f).startswith('ref_'))
    for d in reversed([d for d in ds if d < data]):
        if 'EDF' in pd.read_csv(os.path.join(hist, f'resultado_{d}.csv'), nrows=1).columns: return d
    return None


def papeis(hist, data):
    M = pd.read_csv(os.path.join(hist, f'marcacao_{data}.csv'), dtype={'cnpj': str})
    M = M[~M.metodo.astype(str).str.startswith('sem marcação')].copy()
    M['flag_default'] = M.degrau.astype(str).eq('D'); M['flag_6g'] = M.degrau.astype(str).eq('6g'); M['flag_isento'] = M.classe.astype(str).eq('isento')
    for c in ('teto_resgate', 'iminencia_default'):
        M[c] = M[c].eq(True) if c in M else False      # rodadas anteriores à coluna
    if 'fator_sugerido' not in M: M['fator_sugerido'] = np.nan
    return M[[a for a, _ in COL_PAPEIS]].rename(columns=dict(COL_PAPEIS)), M


def companhias(hist, data, M):
    R = pd.read_csv(os.path.join(hist, f'resultado_{data}.csv'), dtype={'cnpj': str}); R = R[R.status == 'analisada'].drop_duplicates('cnpj').copy()
    esc = migracao.carrega_escala(); R['grau'] = migracao.edf_para_grau(R.EDF.values, esc)
    ant = rodada_anterior(hist, data)
    Ra = pd.read_csv(os.path.join(hist, f'resultado_{ant}.csv'), dtype={'cnpj': str}) if ant else None
    if ant and versao_edf.de(Ra) == versao_edf.de(R):      # troca de versão da EDF: sem variação
        Ra = Ra.drop_duplicates('cnpj').set_index('cnpj').EDF
        R['variacao_edf_pp'] = 100 * (R.EDF - pd.to_numeric(R.cnpj.map(Ra), errors='coerce')); R['rodada_comparada'] = ant
    else: R['variacao_edf_pp'] = np.nan; R['rodada_comparada'] = ''
    R['n_papeis_marcados'] = pd.to_numeric(R.cnpj.map(M.cnpj.value_counts()), errors='coerce').fillna(0).astype(int)
    cols = [('ticker', 'ticker'), ('empresa', 'empresa'), ('setor', 'setor'), ('grau', 'grau'), ('DD', 'DD'), ('EDF', 'EDF'), ('PD_RW', 'PD_real'), ('PD_RN', 'PD_neutra_ao_risco'),
            ('variacao_edf_pp', 'variacao_EDF_pp'), ('rodada_comparada', 'rodada_comparada'), ('n_papeis_marcados', 'n_papeis_marcados')]
    return R[[a for a, _ in cols]].rename(columns=dict(cols)).sort_values('EDF', ascending=False)


LEIA_ME = [
    ('Papeis', 'papel', 'Código do papel (debênture, CRI ou CRA).'), ('Papeis', 'emissor / tipo / indexador / vencimento', 'Emissor, tipo de papel, indexador (%DI, DI+, IPCA+, PRE) e vencimento.'),
    ('Papeis', 'duration_anos', 'Duration em anos.'), ('Papeis', 'degrau', 'Critério da hierarquia de marcação (1, 2, 2b, 3, 4, 5, 6, 6g, D).'),
    ('Papeis', 'nivel_cpc46', 'Nível de valor justo do CPC 46 / IFRS 13 (1, 2 ou 3).'), ('Papeis', 'taxa_mercado_pct', 'Taxa de marcação, em % ao ano, na forma do indexador do papel (% do DI, spread sobre o DI, spread ou taxa real, taxa pré).'),
    ('Papeis', 'spread_bps', 'Spread equivalente sobre a curva do indexador, em pontos-base.'), ('Papeis', 'pu', 'Preço unitário de marcação, em R$.'),
    ('Papeis', 'pct_pu_par', 'PU de marcação em % do PU par.'), ('Papeis', 'faixa_bps', 'Percentil 90 do erro absoluto da hierarquia no critério, em pontos-base (meia-largura da faixa de confiança).'),
    ('Papeis', 'flag_default_D', 'Verdadeiro para papel no critério D (default formal por evento do IPE e/ou não pagamento no SND com confirmação de preço).'),
    ('Papeis', 'flag_alerta_snd', 'Verdadeiro para parcela não liquidada no SND sem as condições de default formal.'),
    ('Papeis', 'flag_desvio_emissor', 'Verdadeiro quando o desvio contra a curva do emissor supera o percentil 90 do erro do critério 3.'),
    ('Papeis', 'flag_6g', 'Verdadeiro para papel marcado pela curva genérica (só duration), sem rating nem setor do emissor.'), ('Papeis', 'flag_isento', 'Verdadeiro para papel incentivado (isento).'),
    ('Papeis', 'flag_iminencia_default', 'Verdadeiro para papel fora de default com alerta_snd, pedido de RJ em estudo no IPE ou EDF >= 20%.'),
    ('Papeis', 'fator_sugerido_pd12m', 'PD de 12 meses sugerida como fator de ajuste nos papéis com flag_iminencia_default, para revisão; não altera o PU.'),
    ('Papeis', 'flag_teto_resgate', 'Verdadeiro quando o PU foi limitado ao PU de resgate (resgate antecipado facultativo no SND: PU par + prêmio do cadastro; sem prêmio, PU par).'),
    ('Companhias', 'grau', f'Rating ({migracao.carrega_escala().grau.iloc[0]} a {migracao.carrega_escala().grau.iloc[-1]}) pela faixa de EDF.'), ('Companhias', 'DD', 'Distância ao default do modelo de Merton/KMV, horizonte de um ano.'),
    ('Companhias', 'EDF', 'Frequência esperada de default, probabilidade de referência (calibragem empírica da DD), em fração.'),
    ('Companhias', 'PD_real / PD_neutra_ao_risco', 'Probabilidades do modelo de Merton sob a medida do mundo real e neutra ao risco, em fração.'),
    ('Companhias', 'variacao_EDF_pp', 'EDF atual menos a da rodada comparada (a anterior mais recente com EDF), em pontos percentuais.'),
    ('Companhias', 'n_papeis_marcados', 'Número de papéis marcados do emissor.')]


def xlsx_bytes(hist, data):
    P, M = papeis(hist, data); C = companhias(hist, data, M)
    L = pd.DataFrame([('Data-base', data, ''), ('Fonte', 'saida/historico (rodada mais recente)', ''), ('Valores', 'crus, sem formatação de exibição', '')], columns=['aba', 'coluna', 'definição'])
    L = pd.concat([L, pd.DataFrame(LEIA_ME, columns=['aba', 'coluna', 'definição'])], ignore_index=True)
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine='openpyxl') as xw:
        P.to_excel(xw, sheet_name='Papeis', index=False); C.to_excel(xw, sheet_name='Companhias', index=False); L.to_excel(xw, sheet_name='Leia-me', index=False)
    return bio.getvalue()
