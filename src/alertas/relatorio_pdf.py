"""Relatório PDF dos sinais de alerta, montado inteiro em memória (reportlab e figuras matplotlib em BytesIO, sem arquivo temporário).
A4 monocromático. Corpo com os resultados da rodada, apêndice A com o método (metodo.paragrafos) e apêndice B com o referencial teórico."""
import datetime, io, os, re
from xml.sax.saxutils import escape
import matplotlib
import numpy as np, pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, LongTable, NextPageTemplate, PageBreak, PageTemplate, Paragraph, Spacer, TableStyle
import formato as fmt
import migracao
from provisao import pd as pdm
from . import layout, metodo, sinais

N_MODERADOS, N_INFORMATIVOS = 30, 10
RODAPE_SIMULADA = 'BASE SIMULADA, nenhuma operação é real'
FONTE, NEGRITO, ITALICO = 'STIXGeneral', 'STIXGeneral-Bold', 'STIXGeneral-Italic'
CINZA_LINHA, CINZA_FUNDO = colors.Color(.72, .72, .72), colors.Color(.92, .92, .92)
RETRATO, PAISAGEM = A4, landscape(A4)
MARGEM, MARGEM_P = 20 * mm, 12 * mm
LARGURA = RETRATO[0] - 2 * MARGEM
LARGURA_P = PAISAGEM[0] - 2 * MARGEM_P

def _registra_fontes():
    if FONTE in pdfmetrics.getRegisteredFontNames(): return
    d = os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf')          # só leitura
    for nome, arq in ((FONTE, 'STIXGeneral.ttf'), (NEGRITO, 'STIXGeneralBol.ttf'), (ITALICO, 'STIXGeneralItalic.ttf'), (FONTE + '-BoldItalic', 'STIXGeneralBolIta.ttf')):
        pdfmetrics.registerFont(TTFont(nome, os.path.join(d, arq)))
    pdfmetrics.registerFontFamily(FONTE, normal=FONTE, bold=NEGRITO, italic=ITALICO, boldItalic=FONTE + '-BoldItalic')

def _estilo(nome, **kw):
    d = dict(fontName=FONTE, fontSize=10.5, leading=13.5, textColor=colors.black); d.update(kw); return ParagraphStyle(nome, **d)

TXT = _estilo('txt', spaceAfter=6, alignment=4)
TIT = _estilo('tit', fontName=NEGRITO, fontSize=17, leading=21)
SUB = _estilo('sub', fontSize=13, leading=17, spaceAfter=4)
META = _estilo('meta', fontSize=9.5, leading=12.5)
H1 = _estilo('h1', fontName=NEGRITO, fontSize=13, leading=16, spaceBefore=10, spaceAfter=6, keepWithNext=1)
H2 = _estilo('h2', fontName=NEGRITO, fontSize=11, leading=14, spaceBefore=6, spaceAfter=4, keepWithNext=1)
CEL = _estilo('cel', fontSize=8.5, leading=10.5)
CEL_D = _estilo('cel_d', fontSize=8.5, leading=10.5, alignment=2)
CAB = _estilo('cab', fontName=NEGRITO, fontSize=8.5, leading=10.5)
MIN = _estilo('min', fontSize=7, leading=8.4)
MIN_D = _estilo('min_d', fontSize=7, leading=8.4, alignment=2)
MIN_CAB = _estilo('min_cab', fontName=NEGRITO, fontSize=7, leading=8.4)
LEG = _estilo('leg', fontSize=8.5, leading=10.5, spaceAfter=8)
REF = _estilo('ref', fontSize=9.5, leading=12, leftIndent=14, firstLineIndent=-14, spaceAfter=3)

# ------------------------------------------------------------------ formatação
def _num(x): return fmt.num(x)
def _pct(p): return fmt.VAZIO if pd.isna(p) else fmt.num(100 * float(p)) + '%'      # sem os rótulos de extremo de fmt.pct: PD de 100% aparece como 100,00%
def _razao(x): return fmt.razao(x)
def _rs(x): return 'R$ ' + fmt.num(x)
def _cnpj(c): return f'{c[:2]}.{c[2:5]}.{c[5:8]}/{c[8:12]}-{c[12:]}' if len(str(c)) == 14 else (str(c) or fmt.VAZIO)
def _p(texto, estilo=TXT): return Paragraph(escape(str(texto)), estilo)
def _parte(a, b): return a / b if b else np.nan

def _tabela(cabecalho, linhas, larguras, direita=(), pequena=False, negrito_ultima=False):
    """Tabela com cabeçalho repetido entre páginas e quebra de linha nas células. linhas: textos já formatados."""
    e, ed, ec = (MIN, MIN_D, MIN_CAB) if pequena else (CEL, CEL_D, CAB)
    cab = [Paragraph(escape(c), ParagraphStyle('c', parent=ec, alignment=2 if j in direita else 0)) for j, c in enumerate(cabecalho)]
    corpo = [[v if isinstance(v, Paragraph) else _p(v, ed if j in direita else e) for j, v in enumerate(l)] for l in linhas]
    T = LongTable([cab, *corpo], colWidths=larguras, repeatRows=1, hAlign='LEFT')
    estilo = [('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), 2), ('RIGHTPADDING', (0, 0), (-1, -1), 2), ('TOPPADDING', (0, 0), (-1, -1), 2), ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
              ('LINEABOVE', (0, 0), (-1, 0), 1, colors.black), ('LINEBELOW', (0, 0), (-1, 0), .6, colors.black), ('BACKGROUND', (0, 0), (-1, 0), CINZA_FUNDO),
              ('LINEBELOW', (0, 1), (-1, -2), .25, CINZA_LINHA), ('LINEBELOW', (0, -1), (-1, -1), 1, colors.black)]
    if negrito_ultima: estilo.append(('LINEABOVE', (0, -1), (-1, -1), .6, colors.black))
    T.setStyle(TableStyle(estilo))
    return T

def _tabela_alertas(A):
    cab = ['Razão social', 'CNPJ', 'Sinais', 'Rating interno', 'Equiv. interno', 'Rating de mercado', 'PD interna', 'EDF', 'PD no spread (faixa)', 'Razão relativa', 'EAD (R$)', 'Motivos']
    larg = [32, 27, 11, 12, 13, 13, 13, 13, 24, 13, 20]; larg = [x * mm for x in larg]; larg.append(LARGURA_P - sum(larg))
    linhas = []
    for r in A.itertuples():
        motivos = '<br/>'.join(escape(m) for m in re.split(r'; (?=S\d |rating sem revisão)', r.motivos))
        nome = escape(str(r.razao_social or fmt.VAZIO)) + (f'<br/><i>{escape(r.flag_mercado)}</i>' if r.flag_mercado else '')
        sp = fmt.VAZIO
        if np.isfinite(r.pd_implicita_spread):
            sp = Paragraph(escape(f'{_pct(r.pd_implicita_spread)} ({_pct(r.pd_implicita_inf)} a {_pct(r.pd_implicita_sup)})') + (f'<br/><i>{escape(r.flags_spread)}</i>' if r.flags_spread else ''), MIN)
        linhas.append([Paragraph(nome, MIN), _cnpj(r.cnpj), r.sinais.replace(';', ', '), r.rating_interno, r.rating_equivalente_interno, r.rating_mercado or fmt.VAZIO, _pct(r.pd_interna_12m), _pct(r.edf), sp,
                       _razao(r.razao_relativa), _num(r.ead_total), Paragraph(motivos, MIN)])
    return _tabela(cab, linhas, larg, direita=(6, 7, 9, 10), pequena=True)

# ------------------------------------------------------------------ figuras
_RC = {'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6, 'axes.grid': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
       'text.color': 'black', 'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black', 'axes.edgecolor': 'black', 'text.usetex': False}

def _virgula(v, _=None): return fmt.num(v, 0 if float(v).is_integer() else 2)

def _figura(largura_mm, altura_mm, desenha):
    """Image do reportlab com a figura desenhada por `desenha(fig, ax)`, sempre em memória."""
    with matplotlib.rc_context(_RC):
        fig = Figure(figsize=(largura_mm / 25.4, altura_mm / 25.4), layout='constrained'); FigureCanvasAgg(fig)
        desenha(fig, fig.add_subplot())
        bio = io.BytesIO(); fig.savefig(bio, format='png', dpi=220)
    bio.seek(0)
    return Image(bio, width=largura_mm * mm, height=altura_mm * mm)

def _barras(contagem):
    def desenha(fig, ax):
        b = ax.bar(list(sinais.CODIGOS), contagem, color='0.6', edgecolor='black', linewidth=.6)
        ax.bar_label(b, padding=2); ax.set_ylabel('Tomadores'); ax.margins(y=.12); ax.spines[['top', 'right']].set_visible(False)
        ax.yaxis.get_major_locator().set_params(integer=True)
    return _figura(150, 65, desenha)

def _heatmap(C, P, sem_rating=None):
    def desenha(fig, ax):
        F = np.nan_to_num(P.values.astype(float))
        im = ax.imshow(F, cmap='Greys', vmin=0, vmax=1, aspect='auto')
        k = len(C.columns)
        if sem_rating is not None:
            ax.axvspan(k - .5, k + .5, color='0.9', zorder=0); ax.axvline(k - .5, color='black', linewidth=.8)
            for i, g in enumerate(C.index):
                n = int(sem_rating.get(g, 0))
                if n: ax.text(k, i, str(n), ha='center', va='center', color='0.3', style='italic')
            ax.set_xlim(-.5, k + .5)
        ax.set_xticks(range(k + (sem_rating is not None)), list(C.columns) + (['Sem\nrating'] if sem_rating is not None else [])); ax.set_yticks(range(len(C.index)), list(C.index))
        ax.set_xlabel('Rating de mercado (EDF)'); ax.set_ylabel('Equivalente interno (PD do banco)')
        for i in range(C.shape[0]):
            for j in range(C.shape[1]):
                if C.values[i, j]: ax.text(j, i, str(int(C.values[i, j])), ha='center', va='center', color='white' if F[i, j] > .5 else 'black')
        cb = fig.colorbar(im, ax=ax, label='Fração da linha'); cb.ax.yaxis.set_major_formatter(lambda v, _: f'{100 * v:.0f}%')
    return _figura(150, 95, desenha)

_MARCAS = {'crítico': dict(marker='X', s=52, facecolors='black', edgecolors='black'), 'alto': dict(marker='^', s=38, facecolors='black', edgecolors='black'),
           'moderado': dict(marker='s', s=24, facecolors='0.55', edgecolors='black'), 'informativo': dict(marker='D', s=26, facecolors='white', edgecolors='black'),
           'sem alerta': dict(marker='o', s=14, facecolors='none', edgecolors='0.55'), 'não avaliado': dict(marker='.', s=8, facecolors='0.7', edgecolors='0.7')}

def _dispersao(X, rz):
    def desenha(fig, ax):
        x, y = X.pd_interna_12m.astype(float), X.edf.astype(float).clip(lower=1e-5)
        lo, hi = min(x.min(), y.min()) / 1.6, max(x.max(), y.max()) * 1.6; t = np.array([lo, hi])
        ax.plot(t, t, color='black', linewidth=.8, label='EDF = PD interna')
        ax.plot(t, rz * t, color='black', linewidth=.7, linestyle='--', label=f'EDF = {_num(rz)} × PD e PD ÷ {_num(rz)}')
        ax.plot(t, t / rz, color='black', linewidth=.7, linestyle='--')
        for s in reversed(sinais.SEVERIDADES):
            m = (X.severidade == s).values
            if m.any(): ax.scatter(x[m], y[m], linewidths=.7, label=s, **_MARCAS[s])
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        rotulo = lambda v, _: fmt.num(100 * v, max(0, -int(np.floor(np.log10(100 * v))))) + '%'
        for eixo in (ax.xaxis, ax.yaxis): eixo.set_major_formatter(rotulo); eixo.set_minor_formatter(lambda v, _: '')
        ax.set_xlabel('PD interna de 12 meses'); ax.set_ylabel('EDF de 12 meses'); fig.legend(loc='outside right upper', frameon=False, fontsize=8)
    return _figura(170, 115, desenha)

# ------------------------------------------------------------------ seções
def _cabecalho(data_base, gerado, origem, simulada):
    db = f'{datetime.datetime.strptime(str(data_base), "%Y-%m-%d"):%d/%m/%Y}'
    return [_p('Risco de Crédito — Visão de Mercado', TIT), _p('Sinais de alerta da carteira de crédito PJ', SUB), _p(f'Data-base da rodada do KMV, {db}', META), _p(f'Gerado em {gerado:%d/%m/%Y} às {gerado:%H:%M}', META),
            _p('Origem, BASE SIMULADA' if simulada else f'Origem, Base enviada, SHA-256 {origem}', META), Spacer(1, 4 * mm)]

def _resumo(R):
    n = len(R); ead = float(R.ead_total.sum()); sev = R.severidade.value_counts(); cas = R.casamento.value_counts()
    alerta = R[R.severidade.isin(['crítico', 'alto', 'moderado'])]; ead_al = float(alerta.ead_total.sum()); casados = n - int(cas.get('nenhum', 0))
    k = lambda s: int(sev.get(s, 0))
    texto = (f'A carteira tem {n} tomadores e EAD total de {_rs(ead)}. Estão em alerta (crítico, alto ou moderado) {len(alerta)} tomadores, com EAD de {_rs(ead_al)}, o equivalente a {_pct(_parte(ead_al, ead))} do total. '
             f'São {k("crítico")} críticos, {k("alto")} altos e {k("moderado")} moderados, além de {k("informativo")} informativos. O cruzamento com o mercado pelo CNPJ alcança {casados} tomadores ({_pct(_parte(casados, n))} da carteira).')
    casamento = [[c.capitalize(), str(int(cas.get(c, 0))), _pct(_parte(int(cas.get(c, 0)), n))] for c in pdm.CASAMENTOS] + [['Total de tomadores', str(n), _pct(_parte(n, n))]]
    L = []
    for s in sinais.SEVERIDADES:
        e = float(R[R.severidade == s].ead_total.sum()); L.append([s.capitalize(), str(k(s)), _num(e), _pct(_parte(e, ead))])
    L.append(['Em alerta (crítico, alto e moderado)', str(len(alerta)), _num(ead_al), _pct(_parte(ead_al, ead))])
    sem = int((R.severidade == 'não avaliado').sum()); e_sem = float(R[R.severidade == 'não avaliado'].ead_total.sum())
    if sem: texto += (f' Outros {sem} tomadores, com EAD de {_rs(e_sem)} ({_pct(_parte(e_sem, ead))} do total), não têm rating de mercado e aparecem como não avaliados. Neles só o evento formal (S1) e o escore contábil (S5) podem ser testados, '
                      'e a ausência de alerta não indica concordância com a PD interna.')
    return [_p('1 Resumo', H1), _p(texto), _tabela(['Casamento', 'Tomadores', '% dos tomadores'], casamento, [70 * mm, 35 * mm, 35 * mm], direita=(1, 2), negrito_ultima=True), Spacer(1, 5 * mm),
            _tabela(['Severidade', 'Tomadores', 'EAD (R$)', '% do EAD total'], L, [70 * mm, 30 * mm, 40 * mm, 30 * mm], direita=(1, 2, 3), negrito_ultima=True)]

def _alertas(R):
    por_ead = lambda s: R[R.severidade == s].sort_values('ead_total', ascending=False, kind='stable')
    F = [_p('2 Alertas críticos e altos', H1)]
    graves = R[R.severidade.isin(['crítico', 'alto'])]
    if len(graves):
        n_cr = int((graves.severidade == 'crítico').sum())
        F += [_p(f'{len(graves)} tomadores, {n_cr} críticos e {len(graves) - n_cr} altos, ordenados por severidade e EAD.'), _tabela_alertas(graves)]
    else: F.append(_p('Nenhum tomador com severidade crítica ou alta nesta rodada.'))
    for titulo, s, nmax, nome in (('3 Alertas moderados', 'moderado', N_MODERADOS, 'moderados'), ('Informativos (S6)', 'informativo', N_INFORMATIVOS, 'informativos')):
        X = por_ead(s); F += [CondPageBreak(45 * mm), _p(titulo, H1 if s == 'moderado' else H2)]
        if not len(X): F.append(_p(f'Nenhum tomador com alerta {s} nesta rodada.')); continue
        fora = len(X) - nmax
        frase = (f'Os {nmax} de maior EAD entre os {len(X)} {nome}. Ficaram de fora {fora}, que constam no XLSX do resultado.' if fora > 0 else f'Todos os {len(X)} {nome}, por EAD. Nenhum ficou de fora.')
        F += [_p(frase), _tabela_alertas(X.head(nmax))]
    return F

def _secao_cotacao(R):
    """Tomadores cuja EDF vem de preço defasado ou congelado, com ou sem alerta."""
    X = R[R.flag_mercado != ''].sort_values('ead_total', ascending=False, kind='stable')
    if not len(X): return []
    linhas = [[r.razao_social or fmt.VAZIO, _cnpj(r.cnpj), r.severidade, _pct(r.edf), r.flag_mercado] for r in X.itertuples()]
    return [CondPageBreak(45 * mm), _p('Preço defasado e EDF congelada', H2),
            _p('Em preco_defasado a ação não negocia há mais de 10 pregões. Em edf_congelada não há cotação para o cálculo do dia, e os sinais usam a última EDF válida.'),
            _tabela(['Razão social', 'CNPJ', 'Severidade', 'EDF', 'Situação da cotação'], linhas, [50 * mm, 32 * mm, 20 * mm, 16 * mm, LARGURA_P - 118 * mm], direita=(3,), pequena=True)]

def _secao_sinais(R):
    listas = R.sinais.str.split(';'); L, contagem = [], []
    for k in sinais.CODIGOS:
        m = listas.map(lambda x: k in x); contagem.append(int(m.sum())); L.append([f'{k} {sinais.NOMES_SINAIS[k]}', str(int(m.sum())), _num(float(R[m].ead_total.sum()))])
    return [_p('4 Sinais', H1), _p('Um tomador pode ter mais de um sinal, e por isso as linhas não somam o total da carteira.'),
            _tabela(['Sinal', 'Tomadores', 'EAD (R$)'], L, [80 * mm, 30 * mm, 40 * mm], direita=(1, 2)), Spacer(1, 4 * mm), _barras(contagem)]

def _secao_concordancia(C, P, resumo):
    F = [CondPageBreak(150 * mm), _p('5 Concordância entre o rating interno e o de mercado', H1)]
    if not resumo['tomadores']: return F + [_p('Nenhum tomador tem rating de mercado.')]
    L = [['Na diagonal (mesmo rating)', _pct(resumo['diagonal'])], ['A 2 notches ou mais, em qualquer direção', _pct(resumo['dois_ou_mais'])], ['Mercado pior que o interno', _pct(resumo['mercado_pior'])],
         ['Mercado melhor que o interno', _pct(resumo['mercado_melhor'])], ['Assimetria (pior menos melhor)', _pct(resumo['assimetria'])]]
    cob = (f'{resumo["tomadores"]} de {resumo["total"]} tomadores têm rating de mercado ({_pct(resumo["cobertura"])} dos tomadores e {_pct(resumo["cobertura_ead"])} da EAD). As medidas abaixo usam só esses tomadores. '
           f'A coluna "Sem rating" mostra, por rating interno, os {resumo["sem_rating_mercado"]} que não puderam ser comparados com o mercado. ' if 'total' in resumo else f'{resumo["tomadores"]} tomadores têm rating de mercado. ')
    return F + [_p(cob + 'Os números das células são contagens e o tom é a fração da linha.'), _heatmap(C, P, resumo.get('sem_rating')), Spacer(1, 3 * mm),
                _tabela(['Medida', 'Valor'], L, [90 * mm, 30 * mm], direita=(1,))]

def _secao_dispersao(R, params):
    F = [CondPageBreak(150 * mm), _p('6 PD interna e EDF', H1)]
    X = R[R.edf.notna() & (R.pd_interna_12m > 0)]
    if not len(X): return F + [_p('Nenhum tomador tem EDF.')]
    rz = params['razao_divergencia']
    return F + [_p(f'{len(X)} tomadores com EDF, em escala logarítmica nos dois eixos.'), _dispersao(X, rz),
                _p(f'A linha contínua é a igualdade entre EDF e PD interna. As tracejadas marcam as razões brutas de {_num(rz)} e de 1/{_num(rz)}. Os sinais S2 e S6 usam a razão relativa à mediana do setor, '
                   'e por isso um ponto fora da faixa pode não ter sinal, e um ponto dentro dela pode ter.', LEG)]

def _avisos(avisos):
    F = [_p('7 Avisos da rodada', H1)]
    if not avisos: return F + [_p('Nenhum aviso nesta rodada.')]
    return F + [Paragraph(escape(str(a)), _estilo('av', leftIndent=10, spaceAfter=3), bulletText='•') for a in avisos]

def _valor_parametro(k, v):
    if isinstance(v, (tuple, list)): return ', '.join(v)
    if k == 'alta_edf_pp': return _pct(v)
    return str(v) if isinstance(v, (int, np.integer)) else _num(v)

def _apendice_metodo(params):
    F = [_p('Apêndice A Método', H1)]
    for titulo, texto in metodo.paragrafos(params): F += [_p(titulo, H2), _p(texto)]
    desc = dict(zip(layout.parametros_df().parametro, layout.parametros_df().descricao))
    L = [[k, _valor_parametro(k, v), desc.get(k, '')] for k, v in params.items()]
    return F + [_p('Parâmetros usados nesta rodada', H2), _tabela(['Parâmetro', 'Valor', 'Descrição'], L, [45 * mm, 22 * mm, LARGURA - 67 * mm], direita=(1,))]

_TEORIA = [
    ('Merton, KMV e distância até o default',
     'Merton (1974) trata o patrimônio líquido como uma opção de compra sobre os ativos da firma, com preço de exercício igual ao valor da dívida. O default ocorre quando o valor dos ativos fica abaixo do que é devido, e o preço e a volatilidade das ações permitem inferir o valor e a volatilidade dos ativos, que não são observados. Crosbie e Bohn (2003) descrevem a implementação da KMV, que resume a posição da firma na distância até o default, o número de desvios-padrão que separa o valor dos ativos do ponto de default. Löffler e Posch (2011) apresentam a implementação passo a passo desses modelos.'),
    ('Calibragem empírica da EDF',
     'A probabilidade normal N(−DD) supõe retornos gaussianos e subestima a cauda. A alternativa é a calibragem empírica, que associa a cada distância até o default a frequência de default de fato observada em 12 meses (Crosbie e Bohn, 2003). Neste framework a relação é uma regressão logística estimada no painel da amostra. Kealhofer (2003) mostra evidência de que a medida obtida do preço das ações antecipa o default melhor que os ratings de agência.'),
    ('PIT, TTC e o gap relativo ao setor',
     'A EDF é uma medida no ponto do tempo (PIT), que se move com o mercado. Sistemas internos de rating costumam se aproximar de uma medida ao longo do ciclo (TTC), mais estável. O BCBS (2005) discute essa distinção e seus efeitos sobre a validação. Comparar diretamente as duas medidas mistura diferença de filosofia, choque comum e informação específica do tomador. Ao descontar a mediana do setor, o gap relativo retém a parte que distingue o tomador dos seus pares.'),
    ('Fundamentos e o Z″-EM',
     'Altman (2005) propõe o Z″-EM para empresas de mercados emergentes, igual a 3,25 + 6,56 X1 + 3,26 X2 + 6,72 X3 + 1,05 X4, em que X1 é o capital de giro sobre o ativo, X2 os lucros retidos sobre o ativo, X3 o resultado operacional sobre o ativo e X4 o patrimônio líquido contábil sobre o passivo. Neste framework, escores abaixo de 4,15 ficam na zona de distress e acima de 5,85 na zona segura. Por vir do balanço, é uma fonte independente do preço das ações.'),
    ('Do spread à probabilidade real de default',
     'Nos modelos de forma reduzida, o spread de um título com risco de crédito é aproximadamente o produto da intensidade de default neutra ao risco pela perda dado o default (Duffie e Singleton, 1999). A probabilidade assim extraída embute o prêmio pelo risco e costuma superar em muito a frequência histórica (Hull, Predescu e White, 2005). Por isso o sinal S4 desconta do spread o prêmio ℓ, divide o restante pela perda dado o default e compara a probabilidade neutra ao risco assim obtida, sem conversão, como um teto da probabilidade real.'),
    ('Aumento significativo do risco de crédito e informação prospectiva',
     'A IFRS 9, na seção 5.5, adota a perda esperada e exige identificar o aumento significativo do risco de crédito desde o reconhecimento inicial (SICR), com informação razoável e sustentável, inclusive prospectiva. Entre os exemplos de informação relevante, o parágrafo B5.5.17 lista indicadores externos de mercado, como spreads de crédito e preços de ações do devedor. No Brasil, a Resolução CMN 4.966/2021 introduziu essa abordagem para as instituições financeiras, e a Resolução BCB 352/2023 detalhou procedimentos. Os sinais deste relatório são informação de mercado que pode apoiar essa avaliação, sem classificar o estágio por si.'),
    ('Comparação com referência externa',
     'Os sinais funcionam como um controle de segunda linha, que confronta o modelo interno com uma referência externa e seleciona os tomadores a revisar, com registro da conclusão. O BCBS (2005) trata a comparação com fontes externas (benchmarking) como um dos instrumentos de validação de sistemas internos de rating, ao lado dos testes com a própria experiência de default.'),
]

_REFERENCIAS = [
    'Altman, E. I. (2005). An emerging market credit scoring system for corporate bonds. <i>Emerging Markets Review</i>, 6(4), 311–323.',
    'BCBS, Basel Committee on Banking Supervision (2005). <i>Studies on the validation of internal rating systems</i>. Working Paper 14. Basel, Bank for International Settlements.',
    'Conselho Monetário Nacional (2021). <i>Resolução CMN 4.966</i>. Brasília.',
    'Banco Central do Brasil (2023). <i>Resolução BCB 352</i>. Brasília.',
    'Crosbie, P.; Bohn, J. (2003). <i>Modeling default risk</i>. San Francisco, Moody\'s KMV.',
    'Duffie, D.; Singleton, K. J. (1999). Modeling term structures of defaultable bonds. <i>Review of Financial Studies</i>, 12(4), 687–720.',
    'Hull, J.; Predescu, M.; White, A. (2005). Bond prices, default probabilities and risk premiums. <i>Journal of Credit Risk</i>, 1(2), 53–60.',
    'IASB, International Accounting Standards Board. <i>IFRS 9 Financial Instruments</i>, seção 5.5 e parágrafo B5.5.17.',
    'Kealhofer, S. (2003). Quantifying credit risk I: default prediction. <i>Financial Analysts Journal</i>, 59(1), 30–44.',
    'Löffler, G.; Posch, P. N. (2011). <i>Credit risk modeling using Excel and VBA</i>. 2. ed. Chichester, Wiley.',
    'Merton, R. C. (1974). On the pricing of corporate debt: the risk structure of interest rates. <i>Journal of Finance</i>, 29(2), 449–470.',
]

def _apendice_teoria():
    F = [_p('Apêndice B Referencial teórico', H1)]
    for titulo, texto in _TEORIA: F += [_p(titulo, H2), Paragraph(escape(texto).replace('⁻¹', '<super>−1</super>'), TXT)]      # a STIXGeneral não tem o sinal de menos sobrescrito
    F.append(_p('Referências', H2))
    return F + [Paragraph(r, REF) for r in sorted(_REFERENCIAS, key=str.lower)]

# ------------------------------------------------------------------ documento
def gera(resultado, concordancia, resumo, params, origem, data_base, avisos, simulada, gerado=None):
    """Bytes do PDF. concordancia: (contagens, % por linha); params: dict de layout.carrega_params; origem: SHA-256 do arquivo enviado ou 'BASE SIMULADA'."""
    _registra_fontes()
    gerado = gerado or datetime.datetime.now(); R = resultado; C, P = concordancia
    bio = io.BytesIO()

    def rodape(canvas, doc):
        larg = canvas._pagesize[0]; canvas.saveState(); canvas.setFont(FONTE, 8.5)
        margem = MARGEM_P if larg > RETRATO[0] else MARGEM
        if simulada: canvas.drawString(margem, 9 * mm, RODAPE_SIMULADA)
        canvas.drawRightString(larg - margem, 9 * mm, str(doc.page)); canvas.restoreState()

    def pagina(nome, tamanho, margem):
        q = Frame(margem, 15 * mm, tamanho[0] - 2 * margem, tamanho[1] - 29 * mm, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        return PageTemplate(id=nome, frames=[q], onPage=rodape, pagesize=tamanho)

    doc = BaseDocTemplate(bio, pagesize=RETRATO, title=f'Sinais de alerta, data-base {data_base}', author='Risco de Crédito — Visão de Mercado')
    doc.addPageTemplates([pagina('retrato', RETRATO, MARGEM), pagina('paisagem', PAISAGEM, MARGEM_P)])
    story = [*_cabecalho(data_base, gerado, origem, simulada), *_resumo(R),
             NextPageTemplate('paisagem'), PageBreak(), *_alertas(R), *_secao_cotacao(R),
             NextPageTemplate('retrato'), PageBreak(), *_secao_sinais(R), *_secao_concordancia(C, P, resumo), *_secao_dispersao(R, params), *_avisos(avisos),
             PageBreak(), *_apendice_metodo(params), PageBreak(), *_apendice_teoria()]
    doc.build(story)
    return bio.getvalue()
