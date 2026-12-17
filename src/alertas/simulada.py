"""Base de tomadores FICTÍCIA e determinística para os sinais de alerta: companhias da amostra KMV (CNPJ exato, filiais e subsidiárias), empresas fictícias sem ações e tomadores sem CNPJ.
Só os campos internos são inventados. A PD interna é a média TTC da EDF com ruído; alguns tomadores têm os campos internos escolhidos para que cada sinal S1..S6 apareça, sempre sobre
companhias cujo dado de mercado já sustenta o sinal. Sem candidato na data-base, o sinal fica de fora e isso vai para os avisos (D.attrs['avisos'])."""
import numpy as np, pandas as pd
import migracao
from provisao import pd as pdm, simulada as prov_sim
from . import layout, sinais

SEMENTE = 4966
N_PADRAO = 120
POR_SINAL = 3          # tomadores preparados para cada sinal, quando há candidatos

def gera(base, n=N_PADRAO, semente=SEMENTE, data_base=None):
    """DataFrame no layout, com a coluna simulada=True. base: sinais.Base; data_base padrão = data da rodada."""
    rng = np.random.default_rng(semente); db = pd.Timestamp(data_base or base.data); esc = migracao.carrega_escala(); par = layout.carrega_params()
    pd_ref = esc.pd_ref.values.astype(float); ultimo = len(esc) - 1
    hist = prov_sim.historico_edf(base); avisos = []
    eventos_raiz = {c[:8] for c in base.eventos}
    reais = sorted(c for c in base.edf.index if c[:8] not in eventos_raiz)
    subs = sorted(e for e, c in base.controladores.items() if e[:8] not in {x[:8] for x in base.edf.index} and c in set(reais) and e[:8] not in eventos_raiz)
    grau = lambda p: sinais.indice_grau(p, esc)

    def ttc(c):
        x = hist.get(c, (None, np.array([])))[1][-prov_sim.TRIMESTRES_TTC:]
        return float(x.mean()) if len(x) >= prov_sim.MIN_TRIMESTRES else float(base.edf[c])

    nomes_base = {c[:8]: v for c, v in base.nomes.items()}
    def linha(c, nome, setor, p, **kw):
        p = float(np.round(np.clip(p, 0.0005, 0.6), 6))
        d = dict(cnpj=c, razao_social=nome, setor=setor or '', grupo_economico='', rating_interno=f'R{grau(p) + 1}', pd_interna_12m=p, ead_total=float(np.round(np.exp(rng.normal(np.log(8e6), 1.0)), -3)),
                 data_ultima_revisao_rating=(db - pd.DateOffset(days=int(rng.integers(20, 540)))).normalize(), dias_atraso_max=int(rng.choice([0, 0, 0, 0, 0, 0, 5, 20, 45])), em_default_interno=False, simulada=True)
        muda = rng.random() < 0.3
        ant = float(np.round(np.clip(p * np.exp(rng.normal(0, 0.6)), 0.0005, 0.6), 6)) if muda else p
        d['pd_interna_anterior'] = ant; d['rating_interno_anterior'] = f'R{grau(ant) + 1}'
        d.update(kw); return d

    def de_companhia(c, p, **kw):
        return linha(c, base.nomes.get(c, f'Companhia KMV {c}'), base.setor.get(c, ''), p, **kw)

    L, usados = [], set()
    def planta(codigo, candidatos, faz):
        livres = [c for c in candidatos if c[:8] not in usados]
        if not livres: avisos.append(f'Base simulada sem candidato real para o sinal {codigo} na data-base, ele não foi preparado.'); return
        for c in rng.choice(livres, size=min(POR_SINAL, len(livres)), replace=False):
            c = str(c); usados.add(c[:8]); L.append(faz(c))

    # S1: companhia com evento formal que o banco ainda não marcou como default
    def faz_s1(c):
        p = float(rng.uniform(0.02, 0.06))
        return linha(c, base.nomes.get(c) or nomes_base.get(c[:8]) or f'Companhia com evento formal {c[:8]}', base.setores.get(c, ''), p)
    planta('S1', sorted(c for c in base.eventos if len(c) == 14), faz_s1)

    # candidatos de mercado, medidos com uma PD interna neutra (a própria EDF)
    neutro = pd.DataFrame([dict(cnpj=c, razao_social='', setor='', rating_interno='x', pd_interna_12m=min(max(float(base.edf[c]), 0.0005), 1.0), ead_total=0.0,
                                data_ultima_revisao_rating=db - pd.DateOffset(months=18), rating_interno_anterior='x', em_default_interno=False) for c in reais])
    N, _ = sinais.avalia(neutro, base, par) if len(neutro) else (pd.DataFrame(columns=sinais.COLUNAS_SAIDA), [])
    com = lambda k: sorted(N.cnpj[N.sinais.str.split(';').map(lambda x: k in x)])

    # S3: EDF em alta e rating parado há muito tempo (PD interna perto da EDF de antes)
    def faz_s3(c):
        x = N.set_index('cnpj').loc[c]; antiga = float(x.edf / x.edf_variacao_janela)
        d = de_companhia(c, antiga, data_ultima_revisao_rating=(db - pd.DateOffset(months=par['janela_deterioracao_meses'] + 6)).normalize())
        d['rating_interno_anterior'], d['pd_interna_anterior'] = d['rating_interno'], d['pd_interna_12m']; return d
    planta('S3', com('S3'), faz_s3)

    # S4: spread implícito pior que o rating interno
    implicito = {r.cnpj: grau(r.pd_implicita_spread) for r in N.itertuples() if np.isfinite(r.pd_implicita_spread)}
    f = par['folga_spread_notches']
    planta('S4', sorted(c for c, g in implicito.items() if g >= f + 1), lambda c: de_companhia(c, pd_ref[max(implicito[c] - f - 1, 0)]))

    # S5: queda de zona no escore contábil (nenhum campo interno precisa mudar)
    planta('S5', com('S5'), lambda c: de_companhia(c, ttc(c)))

    # S2 e S6: PD interna bem melhor (ou pior) que o mercado nas datas exigidas pela persistência
    def graus_mercado(c):
        d, v = hist_mensal.get(c, (np.array([], 'datetime64[ns]'), np.array([])))
        out = [grau(base.edf[c])]
        for k in range(1, par['persistencia_meses']):
            x, _ = sinais._observacao((d, v), db - pd.DateOffset(months=k))
            if not np.isfinite(x): return None
            out.append(grau(x))
        return out
    hist_mensal = {c: (g.data.values.astype('datetime64[ns]'), g.EDF.values) for c, g in pdm._observacoes(base).groupby('cnpj')}
    G = {c: graus_mercado(c) for c in reais}; G = {c: g for c, g in G.items() if g}
    folga2, folga6 = par['notches_divergencia'] + 1, par['notches_inversa'] + 1
    planta('S2', sorted(c for c, g in G.items() if min(g) >= folga2), lambda c: de_companhia(c, pd_ref[min(G[c]) - folga2]))
    planta('S6', sorted(c for c, g in G.items() if max(g) <= ultimo - folga6), lambda c: de_companhia(c, pd_ref[max(G[c]) + folga6]))

    # restante da carteira
    resto = max(n - len(L), 0)
    n_fil, n_sub, n_sem, n_fic = int(round(resto * .08)), min(int(round(resto * .08)), len(subs)), int(round(resto * .05)), int(round(resto * .20))
    livres = [c for c in reais if c[:8] not in usados]
    n_real = min(resto - n_fil - n_sub - n_sem - n_fic, max(len(livres) - n_fil, 0))
    escolhidos = [str(c) for c in rng.choice(livres, size=min(n_real + n_fil, len(livres)), replace=False)] if livres else []
    ruido = lambda p: p * float(np.exp(rng.normal(0, 0.35)))
    for c in escolhidos[:n_real]: L.append(de_companhia(c, ruido(ttc(c))))
    for j, c in enumerate(escolhidos[n_real:]):
        d = de_companhia(c, ruido(ttc(c))); d['cnpj'] = c[:8] + '0002' + f'{j % 100:02d}'; d['razao_social'] += ' (filial)'; L.append(d)
    for e in [str(x) for x in rng.choice(subs, size=n_sub, replace=False)] if n_sub else []:
        ck = base.controladores[e]; L.append(linha(e, base.nomes_grupo.get(e) or f'Subsidiária {e}', base.setor.get(ck, ''), ruido(ttc(ck))))
    latente = lambda: float(np.exp(rng.normal(np.log(0.02), 1.0)))
    n_fic = max(n - len(L) - n_sem, 0)
    for j in range(n_fic):
        L.append(linha(prov_sim._cnpj_ficticio(j + 1), f'Empresa Fictícia {j + 1:02d} S.A.', prov_sim.SETORES_FICT[j % len(prov_sim.SETORES_FICT)], latente()))
    for j in range(n_sem): L.append(linha('', f'Tomador não identificado {j + 1:02d}', '', latente()))
    D = pd.DataFrame(L)[layout.NOMES + ['simulada']]
    D.attrs['avisos'] = avisos
    return D
