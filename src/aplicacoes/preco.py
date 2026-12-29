"""Precificação por fluxo de caixa (base 252). Fluxo projetado pelos termos de emissão (SND) sobre o saldo (VNA) da data: DI pelos termos a termo da curva prefixada, IPCA em termos reais
(VNA de hoje), prefixado nominal. Duas descontagens do mesmo fluxo:
  mercado (convenção da taxa indicativa ANBIMA): DI+ (1 + pré)(1 + y); %DI (1 + y·DI diário); IPCA+ e prefixado (1 + y);
  modelo: DF livre de risco do indexador × exp(−ℓ·t) × (1 − Q(t))^LGD, Q = PD implícita de mercado (convenção LGD: recuperação do valor de mercado, a mesma forma da calibragem, s = ℓ + LGD·h).
Riscos por unidade: duration, DV01 de juros (+1 bp na curva livre de risco), CS01 (+1 bp no spread de crédito) e JTD = max(LGD × EAD − ganho de marcação, 0), EAD = PU par."""
import numpy as np, pandas as pd
from dateutil.easter import easter
from scipy.optimize import brentq
from aplicacoes import juros

BP = 1e-4

def feriados(a0=2000, a1=2080):
    """Feriados bancários nacionais: fixos (Consciência Negra a partir de 2024), Carnaval, Sexta-feira Santa e Corpus Christi."""
    D = []
    for a in range(a0, a1 + 1):
        p = np.datetime64(easter(a))
        D += [np.datetime64(f'{a}-{m}') for m in ('01-01', '04-21', '05-01', '09-07', '10-12', '11-02', '11-15', '12-25')]
        if a >= 2024: D.append(np.datetime64(f'{a}-11-20'))
        D += [p + np.timedelta64(k, 'D') for k in (-48, -47, -2, 60)]
    return np.sort(np.array(D, dtype='datetime64[D]'))

FERIADOS = feriados()

def _d(x): return np.asarray(pd.to_datetime(x), dtype='datetime64[D]') if np.ndim(x) else np.datetime64(pd.Timestamp(x).date())
def du(d0, d1):
    """Dias úteis em [d0, d1)."""
    return np.busday_count(_d(d0), _d(d1), holidays=FERIADOS)

def familia(indexador): return 'DI' if indexador in ('DI+', '%DI') else indexador

def taxa_rf(curva, fam, t):
    f = curva.ipca if fam == 'IPCA+' else curva.pre
    return np.asarray(f(np.asarray(t, float)), float) * np.ones(np.shape(t))

def df_rf(curva, fam, t): return (1 + taxa_rf(curva, fam, t)) ** -np.asarray(t, float)

def deslocada(curva, d=BP):
    """Curva com deslocamento paralelo d nas duas pontas (pré e IPCA)."""
    return juros.Curva(lambda t: curva.pre(t) + d, None if curva.ipca is None else (lambda t: curva.ipca(t) + d), curva.fonte, curva.flag)

# ------------------------------------------------------------------ fluxo
def fator_periodo(curva, fam, t0, t1, p, c):
    """Fator de juros entre t0 e t1 (anos): DI = (1 + p·DI diário a termo)^du × (1 + c)^Δt; demais = (1 + c)^Δt."""
    dt = t1 - t0
    if dt <= 0: return 1.0
    if fam != 'DI': return float((1 + c) ** dt)
    n = dt * 252; f = float(df_rf(curva, 'DI', t0) / df_rf(curva, 'DI', t1)) if t0 > 0 else float(1 / df_rf(curva, 'DI', t1))
    return float((1 + p * (f ** (1 / n) - 1)) ** n * (1 + c) ** dt)

def fluxos(inst, data, curva):
    """inst: indexador, saldo (VNA por unidade na data), acumulado (fator de juros já corrido do período em curso), p (percentual do DI, decimal), c (taxa de emissão, decimal),
    vne (nominal de emissão; base de amortizações sobre o nominal de emissão), eventos: DataFrame(data, juros, amort (fração), base 'VNA'|'VNE', vencimento). Só datas após `data`."""
    E = inst['eventos']; E = E[E.data > pd.Timestamp(data)].sort_values('data')
    fam = familia(inst['indexador']); saldo = float(inst['saldo']); acum = float(inst.get('acumulado', 1.0)); t0 = 0.0; linhas = []
    fim = E.data[E.vencimento].max() if E.vencimento.any() else E.data.max()
    for x in E[E.data <= fim].itertuples():
        t = float(du(data, x.data)) / 252
        ultimo = x.data == fim
        j = 0.0
        if getattr(x, 'incorpora', False) and not ultimo:
            saldo *= fator_periodo(curva, fam, t0, t, inst.get('p', 1.0), inst.get('c', 0.0)) * acum; t0 = t; acum = 1.0
        if x.juros or ultimo:
            j = saldo * (fator_periodo(curva, fam, t0, t, inst.get('p', 1.0), inst.get('c', 0.0)) * acum - 1); t0 = t; acum = 1.0
        if ultimo: a = saldo
        elif x.amort > 0: a = min(x.amort * (inst.get('vne', saldo) if x.base == 'VNE' else saldo), saldo)
        else: a = 0.0
        linhas.append((x.data, t, saldo, j, a, j + a)); saldo -= a
        if saldo <= 1e-12: break
    return pd.DataFrame(linhas, columns=['data', 't', 'saldo_antes', 'juros', 'amortizacao', 'total'])

# ------------------------------------------------------------------ descontos e preços
def df_mercado(curva, indexador, y, t):
    """Fator de desconto na convenção da taxa indicativa (y em decimal; no %DI, o percentual)."""
    t = np.asarray(t, float)
    if indexador == 'DI+': return df_rf(curva, 'DI', t) * (1 + y) ** -t
    if indexador == '%DI':
        f = (1 + taxa_rf(curva, 'DI', t)) ** (1 / 252) - 1
        return (1 + y * f) ** -(t * 252)
    return (1 + y) ** -t

def pv_mercado(F, curva, indexador, y): return float(np.sum(F.total.values * df_mercado(curva, indexador, y, F.t.values)))

def fatores_modelo(F, curva, indexador, l, Q, lgd):
    """DF do modelo em cada fluxo. l: prêmio não crédito (contínuo). Q: função t -> PD acumulada implícita."""
    t = F.t.values
    return df_rf(curva, familia(indexador), t) * np.exp(-l * t) * (1 - np.clip(Q(t), 0, 1 - 1e-12)) ** lgd

def taxa_implicita(F, curva, indexador, pv):
    """Taxa na convenção de mercado que reproduz pv (nan se fora do intervalo de busca)."""
    lo, hi = (1e-4, 20.0) if indexador == '%DI' else (-0.3, 5.0)
    try: return float(brentq(lambda y: pv_mercado(F, curva, indexador, y) - pv, lo, hi, xtol=1e-12))
    except ValueError: return float('nan')

def precifica(inst, data, curva, l, Q, lgd, taxa_mercado=None):
    """Preço de modelo e riscos por unidade. taxa_mercado (decimal): acrescenta pu_taxa_mercado = o fluxo descontado na taxa indicativa (conferência com o PU da ANBIMA)."""
    idx = inst['indexador']; proj = lambda c_: inst['fluxo'] if 'fluxo' in inst else fluxos(inst, data, c_); F = proj(curva)
    if not len(F): return None, F
    ead = float(inst['saldo'] * inst.get('acumulado', 1.0))
    D = fatores_modelo(F, curva, idx, l, Q, lgd); vp = F.total.values * D; pv = float(vp.sum()); t = F.t.values
    cs01 = pv - float(np.sum(vp * np.exp(-BP * t)))
    c2 = deslocada(curva); F2 = proj(c2); dv01 = pv - float(np.sum(F2.total.values * fatores_modelo(F2, c2, idx, l, Q, lgd)))
    r = dict(pu_modelo=pv, ead=ead, pu_livre_risco=float(np.sum(F.total.values * df_rf(curva, familia(idx), t))), duration=float(np.sum(t * vp) / pv), cs01=cs01, dv01=dv01,
             jtd=max(pv - (1 - lgd) * ead, 0.0), taxa_modelo=taxa_implicita(F, curva, idx, pv))
    if taxa_mercado is not None and np.isfinite(taxa_mercado): r['pu_taxa_mercado'] = pv_mercado(F, curva, idx, taxa_mercado)
    F = F.assign(df_modelo=D, vp_modelo=vp, df_livre_risco=df_rf(curva, familia(idx), t))
    return r, F

# ------------------------------------------------------------------ termos do SND -> instrumento
PERIODOS_MESES = (1, 3, 6, 12)      # mensal, trimestral, semestral, anual

def periodicidade_agenda(agenda):
    """Periodicidade dos juros (meses) pelo intervalo modal entre as datas de juros da agenda; None com menos de duas datas ou fora de PERIODOS_MESES."""
    d = np.unique(agenda.data[agenda.evento.str.upper().str.startswith('JUROS')].values.astype('datetime64[D]'))
    if len(d) < 2: return None
    v, n = np.unique(np.round(np.diff(d).astype(int) / 30.44).astype(int), return_counts=True)
    m = int(v[n == n.max()].min())
    return m if m in PERIODOS_MESES else None

def data_cupom_anterior(proximo, cada, unidade, inicio, carencia):
    if pd.isna(inicio): inicio = None
    if (pd.notna(carencia) and proximo <= carencia) or not (cada and cada > 0): return inicio
    ant = proximo - (pd.DateOffset(months=int(cada)) if str(unidade).upper().startswith('MES') else pd.DateOffset(days=int(cada)))
    return ant if inicio is None else max(ant, inicio)

def _trunca(x, casas): return np.floor(x * 10 ** casas + 1e-6) / 10 ** casas

def fator_di(cdi, t0, data, p=1.0):
    """Fator DI realizado em [t0, data), regras da ANBIMA/B3: TDI diária = (1 + DI)^(1/252) − 1 arredondada na 8ª casa; produto dos (1 + p·TDI) truncado na 16ª casa a cada dia
    e arredondado na 8ª."""
    x = cdi[(cdi.index >= t0) & (cdi.index < pd.Timestamp(data))] / 100
    x = x[np.is_busday(x.index.values.astype('datetime64[D]'), holidays=FERIADOS)]      # um fator por dia útil
    f = 1.0
    for tdi in np.round((1 + x.values) ** (1 / 252) - 1, 8): f = float(_trunca(f * (1 + _trunca(tdi * p, 16)), 16))
    return round(f, 8)

def acumulado_no_periodo(indexador, t0, data, p, c, cdi, arredonda=True):
    """Fator de juros corrido de t0 até a data. cdi: série % a.a. (base 252) indexada por data."""
    if t0 is None or t0 >= pd.Timestamp(data): return 1.0
    n = int(du(t0, data))
    if familia(indexador) != 'DI': return float((1 + c) ** (n / 252))
    if not arredonda:
        x = cdi[(cdi.index >= t0) & (cdi.index < pd.Timestamp(data))] / 100
        return float(np.prod(1 + p * ((1 + x) ** (1 / 252) - 1).values) * (1 + c) ** (n / 252))
    return round(fator_di(cdi, t0, data, p) * round(float((1 + c) ** (n / 252)), 9), 9)

def eventos_do_papel(agenda, vencimento):
    """Agenda do SND (linhas de um papel) -> eventos por data: juros, fração amortizada, base (VNA ou VNE) e vencimento."""
    a = agenda.assign(ev=agenda.evento.str.upper().str[:5])
    am = a[a.ev.str.startswith('AMORT') & ~a.evento.str.upper().str.contains('EXTRAORD')]
    inc = set(a.data[a.ev == 'INCOR'])
    E = pd.DataFrame(index=pd.DatetimeIndex(sorted(set(a.data[a.ev.isin(['JUROS', 'VENCI', 'INCOR']) | a.index.isin(am.index)])), name='data'))
    E['juros'] = E.index.isin(set(a.data[a.ev == 'JUROS']))
    E['amort'] = (am.groupby('data').valor.sum() / 100).reindex(E.index).fillna(0.0)
    E['base'] = np.where(E.index.isin(set(am.data[am.tipo.str.startswith('VNE')])), 'VNE', 'VNA')
    venc = set(a.data[a.ev == 'VENCI'])
    if not venc and pd.notna(vencimento):
        if vencimento not in E.index: E.loc[vencimento] = [True, 0.0, 'VNA']
        venc = {vencimento}
    E['vencimento'] = E.index.isin(venc)
    E['incorpora'] = E.index.isin(inc) & ~E.juros & ~E.vencimento
    return E.reset_index().sort_values('data').reset_index(drop=True)

AJUSTES = frozenset(('arred', 'incorp', 'ipca', 'vna', 'taxa_agenda', 'vne', 'repac', 'periodicidade'))      # correções desligáveis, para medir antes × depois
TOL_PAR = 1e-4      # divergência relativa (1 bp) entre o PU par calculado e o da ANBIMA a partir da qual o VNA do SND é considerado desatualizado

def aniversarios(data, dia=15):
    """(aniversário anterior ou igual, próximo) do índice de preços."""
    d = pd.Timestamp(data); a = d.replace(day=dia)
    if a > d: a -= pd.DateOffset(months=1)
    return a, a + pd.DateOffset(months=1)

def fator_ipca(d0, d1, var_mes, ipca=None, dia=15):
    """Correção pelo IPCA entre d0 e d1: em cada período entre aniversários, (1 + variação do mês anterior ao do aniversário final)^(du no intervalo / du do período). ipca: Series
    mensal (% no mês, índice no 1º dia do mês); meses sem número fechado usam var_mes (decimal; o índice ou a projeção vigente da ANBIMA)."""
    d0, d1 = pd.Timestamp(d0), pd.Timestamp(d1); f = 1.0
    ini, fim = aniversarios(d0, dia)
    while ini < d1:
        mes = (fim - pd.DateOffset(months=1)).replace(day=1)
        v = float(ipca[mes]) / 100 if ipca is not None and mes in ipca.index else var_mes
        a, b = max(d0, ini), min(d1, fim)
        if b > a: f *= (1 + v) ** (int(du(a, b)) / int(du(ini, fim)))
        ini, fim = fim, fim + pd.DateOffset(months=1)
    return f

def instrumento(s, agenda, indexador, data, curva, cdi, ipca=None, var_ipca=None, par_anbima=None, repactuacao=None, ajustes=AJUSTES):
    """Instrumento a partir de uma linha do SND (s) e da sua agenda; levanta ValueError se faltar dado para o fluxo. ipca: série mensal (SGS 433); var_ipca: variação do período
    corrente (decimal, do arquivo de VNA da ANBIMA; sem ela, a inflação implícita da curva). par_anbima: PU par publicado; se o PU par calculado divergir mais que TOL_PAR, o VNA
    passa a ser o implícito nele (flag em inst['vna_fonte']). repactuacao: data até a qual a ANBIMA precifica."""
    data = pd.Timestamp(data)
    if not (np.isfinite(s.vna) and s.vna > 0): raise ValueError('sem VNA no SND')
    if not len(agenda): raise ValueError('sem agenda de eventos')
    E = eventos_do_papel(agenda, s.data_vencimento)
    fam = familia(indexador)
    p = (s.percentual_indice / 100 if np.isfinite(s.percentual_indice) and s.percentual_indice > 0 else 1.0) if fam == 'DI' else 1.0
    c = s.juros_taxa / 100 if np.isfinite(s.juros_taxa) else 0.0
    antigo = getattr(s, 'juros_antigo', np.nan)
    if 'taxa_agenda' in ajustes and c == 0 and indexador != '%DI' and np.isfinite(antigo) and antigo > 0: c = antigo / 100      # taxa em branco no critério novo: a do critério antigo do SND
    elif 'taxa_agenda' in ajustes and c == 0 and indexador != '%DI':      # sem ela, a dos eventos de juros da agenda
        v = agenda.valor[agenda.evento.str.upper().str.startswith('JUROS') & (agenda.valor > 0)]
        if len(v): c = float(v.iloc[0]) / 100
    if 'incorp' not in ajustes: E = E.assign(incorpora=False)
    saldo = float(s.vna)
    if var_ipca is None and fam == 'IPCA+': var_ipca = float((1 + curva.pre(0.5)) / (1 + curva.ipca(0.5))) ** (1 / 12) - 1
    if pd.notna(s.data_vna) and s.data_vna > data:      # o VNA do SND é o do dia do download: desfaz amortizações e correção entre a data-base e ele
        for x in E[(E.data > data) & (E.data <= s.data_vna) & (E.amort > 0)].itertuples(): saldo /= max(1 - x.amort, 1e-6)
        if fam == 'IPCA+':
            if 'ipca' in ajustes: saldo /= fator_ipca(data, s.data_vna, var_ipca, ipca)
            else: saldo /= float((1 + curva.pre(0.5)) / (1 + curva.ipca(0.5))) ** (int(du(data, s.data_vna)) / 252)
    prox = E.data[(E.data > data) & (E.juros | E.vencimento)].min()
    if pd.isna(prox): raise ValueError('sem eventos futuros')
    incorp = E.data[(E.data > data) & E.incorpora & (E.data <= prox)]
    cada, unidade, inferida = s.juros_cada, s.juros_unidade, None
    if 'periodicidade' in ajustes and not (pd.notna(cada) and cada > 0):      # SND sem periodicidade: a da agenda, se o cupom anterior que ela implica já passou
        m = periodicidade_agenda(agenda)
        if m and prox - pd.DateOffset(months=m) <= data: cada, unidade, inferida = m, 'MES', m
    if len(incorp): t0 = s.inicio_rentabilidade if pd.notna(s.inicio_rentabilidade) else None      # juros da carência ainda não capitalizados: correm desde o início
    else: t0 = data_cupom_anterior(prox, cada, unidade, s.inicio_rentabilidade, s.juros_carencia)
    acum = acumulado_no_periodo(indexador, t0, data, p, c, cdi, 'arred' in ajustes)
    fonte = 'SND'
    if par_anbima is not None and np.isfinite(par_anbima) and par_anbima > 0:
        erro = saldo * acum / par_anbima - 1
        if 'vna' in ajustes and abs(erro) > TOL_PAR: saldo = par_anbima / acum; fonte = 'PU par ANBIMA'
    else: erro = float('nan')
    vne = float(s.vne) if np.isfinite(s.vne) and s.vne > 0 else saldo
    if 'vne' in ajustes and fam == 'IPCA+' and ((E.amort > 0) & (E.base == 'VNE')).any() and pd.notna(s.inicio_rentabilidade) and s.inicio_rentabilidade < data:      # amortização sobre o nominal de emissão corrigido
        vne = max(vne * fator_ipca(s.inicio_rentabilidade, data, var_ipca, ipca), saldo)
    if 'repac' in ajustes and repactuacao is not None and pd.notna(repactuacao) and repactuacao > data and repactuacao < E.data[E.vencimento].max():      # a ANBIMA precifica até a repactuação
        E = E[E.data < repactuacao]
        E = pd.concat([E, pd.DataFrame([dict(data=repactuacao, juros=True, amort=0.0, base='VNA', vencimento=True, incorpora=False)])], ignore_index=True)
        repac = True
    else: repac = False
    return dict(indexador=indexador, saldo=saldo, acumulado=acum, p=p, c=c, vne=vne, eventos=E, cupom_anterior=t0, vna_fonte=fonte, erro_par=erro, repactuacao=repac,
                periodicidade_inferida=None if len(incorp) else inferida)

def bullet(pu, duration, indexador, data, curva, y_mercado):
    """Fluxo equivalente de um papel sem cronograma público (CRI/CRA): um pagamento na duration (anos) cujo valor na taxa indicativa é o PU."""
    n = max(int(round(duration * 252)), 1)
    d = pd.Timestamp(np.busday_offset(_d(data), n, roll='forward', holidays=FERIADOS))
    f = pu / float(df_mercado(curva, indexador, y_mercado, n / 252))
    return pd.DataFrame([(d, n / 252, pu, f - pu, pu, f)], columns=['data', 't', 'saldo_antes', 'juros', 'amortizacao', 'total'])
