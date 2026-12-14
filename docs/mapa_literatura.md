# Mapa da literatura: capítulos de Löffler & Posch no KMV

Pacote do curso: `credrisk` (repo `walterCNeto/Posch`). Ponte: `src/literatura.py` (adaptadores finos, sem lógica nova). Blocos I0 a I5 = etapas do banco de risco do KMV.

| Cap. | Tema | Uso no banco | Módulo KMV | Bloco | API do curso usada | Fórmula central |
|---|---|---|---|---|---|---|
| 1 | Logit de escore | Calibragem DD→EDF | `edf.py` (próprio), `literatura.logit` | I2 | `scoring.logit.ajustar` | P(y=1) = 1/(1+e^−(a+b·DD)) |
| 2 | Merton | DD e PD de cada companhia | `merton.py`, `kmv_nucleo.py`, `literatura.merton_*` | I1 | `structural.merton.estimar_iterativo`, `distancia_ao_default`, `pd_merton` | E = VΦ(d1) − Le^−rTΦ(d2); σ_E·E = Φ(d1)σ_V·V; DD = (ln(V/L)+(μ−σ²/2)T)/(σ√T); PD = Φ(−DD) |
| 3 | Transição | Escala mestra e migração por EDF | `migracao.py`, `escala_mestra.csv`, `literatura.matriz_cohort/gerador` | I3 | `transition.matrizes.matriz_cohort`, `gerador_duracao`, `matriz_do_gerador`, `pd_por_horizonte` | censura à direita; P_ij = N_ij/N_i; q_ij = N_ij/T_i; P(t) = exp(Qt); PD_h = (P^h)_{i,D}, coluna D = PD do grau (PAV; grau sem default: máx(Pluto-Tasche 50%, 0,05%)) |
| 6 | Correlação de default | ρ de ativos a partir do painel | `literatura.correlacao_default` | I4 | `correlation.vasicek.estimar_ml`, `estimar_momentos` | p(X) = Φ((Φ⁻¹(PD) − √ρ·X)/√(1−ρ)) |
| 7 | Carteira | Perda e capital simulados com a EDF | `literatura.simular_carteira` | I4 | `portfolio.montecarlo.simular_perdas` | Z_i = √ρ·X + √(1−ρ)·ε_i; default se Z_i < Φ⁻¹(PD_i); L = Σ EAD·LGD·1{default} |
| 8 | Validação | AUC, Brier, binomial, Hosmer-Lemeshow das EDFs e escores | `matrizes.py`, `edf.py`, `literatura.validacao` | I2, I5 | `validation.rating.auc`, `razao_de_acuracia`, `curva_cap`, `brier`, `teste_binomial_por_grade`, `hosmer_lemeshow` | AUC = P(s_default > s_não default); AR = 2·AUC − 1; B = média (p − y)² |
| 10 | CDS | Curvas de crédito: spread ↔ hazard | `aplicacoes/curvas.py`, `run_aplicacoes.py`, `literatura.hazard_de_cds`, `literatura.spread_cds` | I5 | `pricing.cds.bootstrap_hazards`, `spread_justo` | s ≈ h·(1−R); Q(t) = e^−∫h |
| 11 | Tranche | Perda de tranche com a EDF média | `literatura.tranches_gaussiana` | I5 | `structured.cdo.tabela_tranches` | EL_tranche = E[min(max(L−a,0), d−a)]/(d−a), cópula gaussiana de um fator |
| 12 | Basileia IRB | Capital regulatório por grau da escala | `literatura.irb` | I5 | `regcap.irb.requerimento_capital`, `correlacao_prescrita` | K = LGD·[Φ((Φ⁻¹(PD)+√R·Φ⁻¹(0,999))/√(1−R)) − PD]·ajuste de maturidade |

Conferência cruzada (`tests/test_literatura.py`): Merton (cap. 2), logística (cap. 1), AUC (cap. 8) e Wilson (referência scipy). Divergências: `docs/errata_loffler_posch.md`.
Instalação: local `pip install -e <pasta curso-risco-credito>`; nuvem: linha `git+https://github.com/walterCNeto/Posch.git@v1.1.0` no `requirements.txt` (a pasta do pacote é a raiz do repo; sem `subdirectory`).

## PD dos graus sem default (Pluto e Tasche, 2005)

Pluto, K. e Tasche, D. (2005), *Estimating Probabilities of Default for Low Default Portfolios*. O estimador "mais prudente" toma como PD de um grau sem default o limite superior, na confiança γ, de uma carteira que junta o grau e os piores: sem defaults, 1 − (1−γ)^(1/n). No KMV: γ = 50%, piso de 0,05%, aplicado depois do PAV, e n soma apenas os graus sem default (o grau e os piores ainda sem default). **Adaptação:** o método original soma todos os graus piores, com os seus defaults, e aqui só entram os graus sem default (G1–G2); aqui isso daria a G1 a taxa média da carteira (≈ 1,7%), acima da observada em G3 a G7.

## Curva de crédito por emissor: forma híbrida e platô do Merton (cap. 2, 3 e 10)

Curva de produção em P: CPD(T) = 1 − (1 − CPD_mig,g(T))^f, com g o grau da EDF, CPD_mig,g(T) = exp(T·G*)[g, D] e f = ln(1 − EDF)/ln(1 − pd_g). Equivale a multiplicar o hazard do grau por f: CPD(1) = EDF, curva monótona e PD marginal positiva em todo prazo. Em Q: ver abaixo.

O Merton ancorado (cap. 2) fica como diagnóstico. Razão do platô: o ponto de default é fixo e a deriva do ativo (μ − σ²/2) é positiva, então a distância ao default cresce com √T e, depois de poucos anos, quase nenhum caminho novo termina abaixo da dívida; a PD acumulada para de subir e o spread longo vai a zero. Na data-base de 10/12/2026, 226 das 255 companhias têm platô. A migração não tem esse efeito porque o grau da empresa muda ao longo do tempo.

## Quanto do spread é default

Decomposição (em taxa contínua): s_mercado = ℓ(indexador, faixa de duration) + LGD·h_Q + resíduo, com ℓ ≥ 0 e h_Q = −ln(1 − CPD_Q(T))/T.

- Huang, J.-Z. e Huang, M. (2012), *How Much of the Corporate-Treasury Yield Spread Is Due to Credit Risk?*, Review of Asset Pricing Studies 2(2). Na versão de trabalho de outubro de 2002 (Tabela 2, modelo de Longstaff e Schwartz calibrado às perdas históricas), a parcela do spread devida a crédito é, a 4 anos: Aaa 2,1%, Aa 9,2%, A 10,3%, Baa 20,3%, Ba 53,9%, B 94,8%; a 10 anos: 15,8%, 15,6%, 19,0%, 29,1%, 60,1%, 82,5%. Os números da versão publicada não foram conferidos.
- Longstaff, F., Mithal, S. e Neis, E. (2005), *Corporate Yield Spreads: Default Risk or Liquidity?*, Journal of Finance 60(5). Usando prêmios de CDS, o default é a maior parte do spread. Pelo resumo do CFA Digest (fevereiro de 2006), a parcela média vai de 50% a pelo menos 83%, conforme o rating e a curva livre de risco. Os valores por rating do artigo não foram conferidos.

No KMV (10/12/2026, PD implícita de mercado), a razão entre o crédito médio e o spread médio de mercado cresce do grau bom para o ruim: G1 1,2%, G2 2,7%, G3 6,5%, G4 12,6%, G5 35,3%, G6 51,6%, G7 74,0%, G8 45,3%, G9 56,4%; no total, 45,1%. A ordem de grandeza nos graus altos é parecida com a de Huang e Huang para grau especulativo. A comparação é limitada: não há correspondência entre a escala mestra e os ratings, e o nível depende de ℓ e α, que são pouco separáveis.

## PD implícita de mercado (convenção LGD)

É a PD neutra ao risco que os preços implicam **dada a LGD por senioridade** (antes chamada de Q implícita): muda a LGD, muda a PD. 
N⁻¹(CQDF(T)) = α + β·N⁻¹(CPD_P,efetiva(T)) + κ·(μ − r)/σ_V·√T. A forma principal faz κ = 0 e estima α e β nas debêntures, junto com ℓ ≥ 0; a forma κ é α = 0, β = 1. A ideia do deslocamento em probit é a do cap. 2 (PD neutra ao risco do Merton); a inclinação β livre é uma extensão do projeto, sem contrapartida no livro.

Em 10/12/2026: α = 0,104 e β = 1,349. O mercado **não comprime** a escala da EDF: expande. Com esses valores, Q < P sempre que a PD de 1 ano está abaixo de 38,3%, isto é, em todas as 255 companhias. Sob a teoria, com prêmio de risco positivo, Q ≥ P; o resultado diz que a P do modelo está acima do que os preços comportam, que o mercado espera perder menos do que a LGD usada ou as duas coisas. A LGD não é identificada: trocar a LGD quirografária de 0,70 para 0,60 ou 0,45 muda sobretudo α (0,104; 0,198; 0,388) e quase nada em β, ℓ e no erro. Base documentada: 0,70.

## Usos de P e de Q

| Uso | Medida |
|---|---|
| Capital (caps. 7 e 12), provisão (Res. CMN 4.966), RAROC, limites | P do modelo |
| Marcação a mercado e CVA | PD implícita de mercado (convenção LGD) |
| Sinal por emissor | resíduo médio mercado − modelo (bps) e gap entre a PD implícita e a P do modelo (`sinal_emissor_<data>.csv`) |

A P de capital e de provisão não é a Q: a Q embute o preço do dia. Com suporte de grupo, a P efetiva entra no lugar da própria.

## Suporte de grupo

`src/aplicacoes/grupos.csv` (cnpj_emissor, cnpj_controlador, suporte, fonte). Forte: curva do controlador; moderado: média em probit; nenhum: própria. Os candidatos vêm da posição acionária do FRE da CVM (acionista controlador). O FRE informa controle, não garantia: o nível de suporte é julgamento e precisa de revisão.

## Histórico da ANBIMA

A rodada diária (`run_all.py`) acumula as taxas indicativas de debêntures e a ETTJ em `saida/historico/anbima_debentures.parquet` e `anbima_ettj.parquet`, sem calibrar; a ANBIMA só mantém cerca de 5 dias úteis no acesso público. A estabilidade de `run_aplicacoes.py` usa os últimos 20 dias desse histórico, ou os que houver.
