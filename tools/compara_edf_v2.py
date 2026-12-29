"""Efeito da EDF v2 na última rodada: compara duas cópias de saida/historico da mesma data-base, uma por versão (atual e v2), já com as aplicações rodadas sobre cada uma. Só lê.
A carteira da provisão e a base de tomadores dos alertas são as simuladas, geradas UMA vez com a versão atual e avaliadas nas duas (só o dado de mercado muda).
As cópias são do repositório inteiro (src/ e saida/historico).
Uso: python tools/compara_edf_v2.py <historico_atual> <historico_v2> [data]  -> work/edf_v2/impacto_{graus,emissores,sinais,provisao}.csv e impacto_resumo.json"""
import json, os, sys
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(BASE, 'src'))
import migracao as mg, versao_edf
from provisao import ecl, layout as prov_layout, pd as pdm, simulada as prov_sim
from alertas import layout as al_layout, simulada as al_sim, sinais

DIR = os.path.join(BASE, 'work', 'edf_v2'); DESTAQUES = ('GMAT3', 'ENEV3', 'CSNA3', 'CMIN3')

def main(ha, hv, data=None):
    data = data or pdm.ultima(ha, 'resultado_{}.csv'); pd.set_option('display.width', 220); esc = mg.carrega_escala(); graus = list(esc.grau)
    le = lambda h, n, **k: pd.read_csv(os.path.join(h, f'{n}_{data}.csv'), dtype={'cnpj': str, 'degrau': str}, **k)
    A, V = le(ha, 'resultado'), le(hv, 'resultado'); assert (versao_edf.de(A), versao_edf.de(V)) == ('atual', 'v2')
    m = A[A.status == 'analisada'][['cnpj', 'ticker', 'empresa', 'setor', 'DP', 'DD', 'EDF']].merge(V[V.status == 'analisada'][['cnpj', 'DP', 'DD', 'EDF']], on='cnpj', suffixes=('', '_v2'))
    for s in ('', '_v2'): m['grau' + s] = mg.edf_para_grau(m['EDF' + s].values, esc)
    m['dEDF_pp'] = 100 * (m.EDF_v2 - m.EDF); m['notches'] = m.grau_v2.map(graus.index) - m.grau.map(graus.index)
    G = pd.crosstab(m.grau, m.grau_v2).reindex(index=graus, columns=graus, fill_value=0); D = pd.DataFrame(dict(atual=m.grau.value_counts(), v2=m.grau_v2.value_counts())).reindex(graus).fillna(0).astype(int)
    print(f'== {data}: {len(m)} companhias; EDF mediana {100 * m.EDF.median():.3f}% -> {100 * m.EDF_v2.median():.3f}%; DP v2/atual mediano {(m.DP_v2 / m.DP).median():.3f}'); print(D.T.to_string()); print(G.to_string())
    print('mudam de grau:', int((m.notches != 0).sum()), '| por notches', m.notches.value_counts().sort_index().to_dict())
    D.join(G.add_prefix('de_linha_para_')).to_csv(os.path.join(DIR, 'impacto_graus.csv')); m.sort_values('dEDF_pp').to_csv(os.path.join(DIR, 'impacto_emissores.csv'), index=False)
    ver = ['ticker', 'DP', 'DP_v2', 'DD', 'DD_v2', 'EDF', 'EDF_v2', 'grau', 'grau_v2', 'dEDF_pp']; f = lambda x: x[ver].assign(DP=x.DP / 1e9, DP_v2=x.DP_v2 / 1e9, EDF=100 * x.EDF, EDF_v2=100 * x.EDF_v2).round(3).to_string(index=False)
    print('destaques'); print(f(m[m.ticker.isin(DESTAQUES)])); print('10 maiores movimentos'); print(f(m.reindex(m.dEDF_pp.abs().nlargest(10).index)))

    # marcação: pd_grau (EDF de 12 meses do emissor nos insumos) e PU
    I = [pd.read_parquet(os.path.join(h, f'marcacao_insumos_{data}.parquet')).drop_duplicates('papel').set_index('papel') for h in (ha, hv)]; j = I[0][['pd_grau']].join(I[1][['pd_grau']], rsuffix='_v2').dropna()
    print(f'pd_grau: {len(j)} papéis; mediana {100 * j.pd_grau.median():.3f}% -> {100 * j.pd_grau_v2.median():.3f}%; mudança mediana {100 * (j.pd_grau_v2 - j.pd_grau).median():.3f} pp')
    M = [le(h, 'marcacao').drop_duplicates('papel').set_index('papel') for h in (ha, hv)]; c = ['degrau', 'spread_bps', 'pu']; x = M[0][c].join(M[1][c], rsuffix='_v2', how='inner'); r = 100 * (x.pu_v2 / x.pu - 1); ds = x.spread_bps_v2 - x.spread_bps
    print(f'marcação: {len(x)} papéis; mudam de critério {int((x.degrau.fillna('') != x.degrau_v2.fillna('')).sum())}; |ΔPU| > 0,001%: {int((r.abs() > 1e-3).sum())}; ΔPU % p1/mediana/p99 {r.quantile(.01):.3f} {r.median():.3f} {r.quantile(.99):.3f}; máx |ΔPU| {r.abs().max():.3f}%; Δspread bps entre os que mudam: mediana {ds[ds.abs() > 1e-6].median():.3f}')
    print(pd.DataFrame(dict(papeis=x.groupby('degrau').size(), mudam=(r.abs() > 1e-3).groupby(x.degrau).sum(), dPU_abs_mediana=r.abs().groupby(x.degrau).median(), dPU_abs_max=r.abs().groupby(x.degrau).max())).round(3).to_string())

    # sinais S2, S3 e S4 na mesma base de tomadores
    def base(h):      # o ℓ do S4 depende da EDF: cada cópia usa a sua calibragem de spread
        sinais.ARQ_CALIBRAGEM = os.path.join(h, '..', '..', 'src', 'aplicacoes', 'calibragem_spread.json'); return sinais.carrega_base(h, data)
    BA, BV = base(ha), base(hv); print('avisos', BA.avisos, BV.avisos); par = al_layout.carrega_params(); T = al_sim.gera(BA); T = al_layout.valida(T, BA.data)[0]
    S = [sinais.avalia(T, b, par)[0] for b in (BA, BV)]; tem = lambda R, s: R.sinais.fillna('').astype(str).str.contains(s); ch = 'razao_social'
    L = [dict(sinal=s, atual=int(tem(S[0], s).sum()), v2=int(tem(S[1], s).sum()), entram=len(set(S[1][tem(S[1], s)][ch]) - set(S[0][tem(S[0], s)][ch])), saem=len(set(S[0][tem(S[0], s)][ch]) - set(S[1][tem(S[1], s)][ch]))) for s in sinais.CODIGOS]
    L = pd.DataFrame(L); L.to_csv(os.path.join(DIR, 'impacto_sinais.csv'), index=False); print(f'sinais, {len(T)} tomadores simulados'); print(L.to_string(index=False))
    print(pd.DataFrame({k: R.severidade.value_counts() for k, R in zip(('atual', 'v2'), S)}).reindex(sinais.SEVERIDADES).fillna(0).astype(int).T.to_string())

    # provisão na mesma carteira, com a PD interna primeiro (padrão) e com a de mercado primeiro
    ops = prov_layout.valida(prov_sim.gera(BA), BA.data)[0]; L = []
    for prio in pdm.PRIORIDADES:
        P = dict(ecl.carrega_params(), prioridade_pd=prio)
        for nome, b in (('atual', BA), ('v2', BV)):
            R = ecl.calcula(ops, b, P); g = ecl.resumo_estagios(R).set_index('estagio')
            L.append(dict(prioridade_pd=prio, versao=nome, provisao_mi=g.provisao['Total'] / 1e6, cobertura_pct=100 * g.cobertura['Total'], **{f'n_estagio{e}': int(g.operacoes[e]) for e in '123'}, **{f'provisao{e}_mi': g.provisao[e] / 1e6 for e in '123'}, sicr_sinalizado=int(R.sicr_mercado_sinalizado.sum())))
    L = pd.DataFrame(L); L.to_csv(os.path.join(DIR, 'impacto_provisao.csv'), index=False); print('provisão'); print(L.round(3).to_string(index=False))
    pv = L.set_index(['prioridade_pd', 'versao']).provisao_mi; mexe = r.abs() > 1e-3
    json.dump(dict(data=data, companhias=len(m), edf_mediana_pct=100 * m.EDF.median(), edf_mediana_v2_pct=100 * m.EDF_v2.median(), sobem=int((m.dEDF_pp > 1e-9).sum()), mudam_grau=int((m.notches != 0).sum()), melhoram=int((m.notches < 0).sum()),
                   um_grau=int((m.notches.abs() == 1).sum()), pd_grau_pct=100 * j.pd_grau.median(), pd_grau_v2_pct=100 * j.pd_grau_v2.median(), papeis_pu=int(mexe.sum()), criterios_pu=sorted(x.degrau[mexe].unique()), pu_max_pct=r.abs().max(),
                   **{f'provisao_{p}_{v}_mi': pv[p, v] for p in pdm.PRIORIDADES for v in ('atual', 'v2')}), open(os.path.join(DIR, 'impacto_resumo.json'), 'w'), indent=1)

if __name__ == '__main__': main(*sys.argv[1:4])
