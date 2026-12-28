"""Texto do método dos sinais de alerta, fonte única do app ("Como ler os sinais") e do apêndice do relatório PDF. Os valores vêm de `par` (layout.carrega_params)."""
import formato as fmt
from provisao import pd as pdm
from . import sinais

TITULOS_REGUA = ('Régua comum', 'Gap e gap relativo')
TITULOS_SINAIS = ('S1 evento formal', 'S2 divergência de nível', 'S3 deterioração sem reação', 'S4 spread implícito', 'S5 fundamentos', 'S6 divergência inversa (informativo)')

def paragrafos(par):
    """Lista de (título, texto), em texto puro, na ordem do relatório."""
    n, rz = fmt.num, par['razao_divergencia']
    s1, s2, s3, s4, s5, s6 = TITULOS_SINAIS
    regua, gap = TITULOS_REGUA
    return [
        (regua, 'A régua comum são os cortes da escala de rating, que levam a EDF ao rating de mercado e a PD interna ao equivalente interno.'),
        (gap, f'O gap é a distância em notches entre os dois (positivo quando o mercado está pior). O gap relativo desconta a mediana do gap no setor dentro da carteira (ou na carteira toda, com menos de {pdm.MIN_PARES} tomadores casados no setor), o que retira o viés PIT × TTC e o choque sistêmico.'),
        ('Razão EDF/PD interna relativa ao setor', f'Ao lado dos notches, a razão EDF/PD interna de cada tomador é dividida pela mediana dessa razão no setor (calculada em log, com a mesma regra de mínimo de pares do gap). A medida é contínua e não satura no último rating da escala. Vale como divergência a razão relativa de {n(rz)}x ou mais (S2) ou de 1/{n(rz)} ou menos (S6), desde que a EDF esteja de fato acima (S2) ou abaixo (S6) da PD interna.'),
        (s1, 'RJ, RE, falência, vencimento antecipado ou não liquidação no SND do tomador ou da sua raiz de CNPJ, sem default interno.'),
        (s2, f'Mercado pior que a PD interna, com gap relativo de pelo menos {par["notches_divergencia"]} notches ou razão EDF/PD interna {n(rz)}x acima da mediana do setor (a razão não satura no último rating), em {par["persistencia_meses"]} observações mensais seguidas. Sem histórico, aparece como "{sinais.SEM_PERSISTENCIA}" e conta como moderado.'),
        (s3, f'EDF de pelo menos {n(par["razao_edf"])}x a de {par["janela_deterioracao_meses"]} meses antes, já descontado o movimento do setor, com alta de ao menos {fmt.pct(par["alta_edf_pp"])}, e rating sem revisão desde antes da janela ou mantido.'),
        (s4, f'A PD implícita nos papéis do emissor fica mais de {par["folga_spread_notches"]} {"notch" if par["folga_spread_notches"] == 1 else "notches"} acima do equivalente interno. '
             'Para cada papel, spread de crédito = ln(1 + spread de mercado − prêmio de isenção) − ℓ, e PD de 12 meses = 1 − exp(−spread de crédito / LGD), com a LGD por espécie. '
             'O isento usa o ℓ das incentivadas, que já embute a isenção; só sem esse ℓ no indexador usa o ℓ dos tributados e o prêmio de isenção. A faixa refaz a conta com o ℓ no p10 e no p90 do ℓ implícito papel a papel da calibragem. '
             'Spread de crédito nulo ou negativo leva a PD ao piso da escala. A PD do emissor é a mediana dos papéis ponderada pelo volume da janela; só entram papéis marcados com spread observado no mercado. '
             'Com 2 papéis ou mais, sai da mediana o papel discrepante: PD acima de 3 vezes a mediana dos demais e pelo menos 1 ponto percentual acima dela, ou PU abaixo de 70% do par sem evento de default registrado; o motivo cita o papel excluído e a maior PD excluída. Com um papel só, ele fica e leva a flag papel_unico. '
             'Essa PD é neutra ao risco, e por isso é um teto da PD real: se nem ela supera a PD interna, não há alerta de spread. A conversão pelos parâmetros α e β da calibragem é registrada à parte, só como informação, '
             'porque hoje ela eleva a probabilidade (o mercado aparece abaixo do modelo P), o que pode indicar que o nível da EDF está alto. No último grau, faixa aberta, o grau é escrito com o seu piso de EDF. '
             'Flags: isento, ilíquido (menos negócios ou dias com negócio que o mínimo da marcação), subsidiária (ligada ao mercado pelo grupo), CRI/CRA, spread_sem_ell (ℓ sem calibragem para a célula), piso, papel_unico e papel_discrepante.'),
        (s5, f'Queda de pelo menos {par["queda_escore_faixas"]} zona no Z″-EM (segura, cinzenta, distress) entre os dois últimos balanços.'),
        (s6, f'Mercado melhor que a PD interna, com gap relativo de {-par["notches_inversa"]} ou menos ou razão relativa de 1/{n(rz)} ou menos, persistente.'),
        ('Persistência', f'S2 e S6 exigem a condição em {par["persistencia_meses"]} observações mensais consecutivas, contando a atual. As observações anteriores comparam a EDF daquele mês com a PD interna atual, porque o banco informa uma só PD vigente. Quando falta observação, o S2 é registrado com a marca de persistência não verificável e o S6 não dispara. Rating sem revisão há mais de {par["meses_sem_revisao"]} meses é mencionado nos motivos de quem já tem sinal, sem disparar sinal próprio.'),
        ('Severidade', 'Crítico com S1. Alto com S2 ou S3 junto de S4 ou S5. Moderado com qualquer um de S2 a S5 sem essa combinação. Informativo com apenas S6. Um S2 sem persistência verificável não eleva a severidade para alto.'),
        ('Casamento', 'O tomador é ligado ao mercado pelo CNPJ, nesta ordem. Exato, quando o próprio CNPJ é de companhia com ações na amostra do KMV. Raiz, quando os oito primeiros dígitos coincidem (filiais). Grupo, quando o tomador é subsidiária de companhia da amostra, com a EDF ajustada pelo suporte do grupo: no núcleo (50% ou mais do ativo ou da receita do grupo) e no suporte forte vale a do controlador; no moderado, 1 rating pior. Nenhum, nos demais casos, em que só S1 e S5 podem ser avaliados.'),
        ('Limitações de cobertura', 'Os sinais de mercado só alcançam companhias abertas ou emissoras de dívida e o que se liga a elas por raiz de CNPJ ou controle. Instituições financeiras ficam fora do KMV. A ausência de alerta num tomador sem casamento não é evidência de que o risco esteja adequado.'),
        ('Limitações de medida', 'Um choque de volatilidade eleva a EDF de muitas companhias ao mesmo tempo, e o desconto da mediana do setor retira apenas a parte comum do movimento. O S4 depende do preço dos papéis, e nos ilíquidos a marcação pode estar defasada ou refletir prêmio de liquidez. A EDF responde ao momento do mercado (PIT) e a PD interna tende a uma média ao longo do ciclo (TTC), diferença que o gap relativo atenua sem eliminar.'),
    ]

def markdown_app(par):
    """Markdown do expander "Como ler os sinais" do app."""
    P = dict(paragrafos(par))
    abre = ' '.join(P[t] for t in TITULOS_REGUA)
    lista = '\n'.join(f'- **{t}.** {P[t]}' for t in TITULOS_SINAIS)
    return f'{abre}\n\n{lista}\n\n**Severidade.** {P["Severidade"]}'
