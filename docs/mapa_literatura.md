# Mapa da literatura: capítulos de Löffler & Posch no KMV

Pacote do curso: `credrisk` (repo `walterCNeto/Posch`). Ponte: `src/literatura.py` (adaptadores finos, sem lógica nova). Blocos I0 a I5 = etapas do banco de risco do KMV.

| Cap. | Tema | Uso no banco | Módulo KMV | Bloco | API do curso usada | Fórmula central |
|---|---|---|---|---|---|---|
| 1 | Logit de escore | Calibragem DD→EDF | `edf.py` (próprio), `literatura.logit` | I2 | `scoring.logit.ajustar` | P(y=1) = 1/(1+e^−(a+b·DD)) |
| 2 | Merton | DD e PD de cada companhia | `merton.py`, `kmv_nucleo.py`, `literatura.merton_*` | I1 | `structural.merton.estimar_iterativo`, `distancia_ao_default`, `pd_merton` | E = VΦ(d1) − Le^−rTΦ(d2); σ_E·E = Φ(d1)σ_V·V; DD = (ln(V/L)+(μ−σ²/2)T)/(σ√T); PD = Φ(−DD) |
| 3 | Transição | Escala mestra e migração por EDF | `migracao.py`, `escala_mestra.csv`, `literatura.matriz_cohort/gerador` | I3 | `transition.matrizes.matriz_cohort`, `gerador_duracao`, `matriz_do_gerador`, `pd_por_horizonte` | P_ij = N_ij/N_i; q_ij = N_ij/T_i; P(t) = exp(Qt); PD_h = (P^h)_{i,D} |
| 6 | Correlação de default | ρ de ativos a partir do painel | `literatura.correlacao_default` | I4 | `correlation.vasicek.estimar_ml`, `estimar_momentos` | p(X) = Φ((Φ⁻¹(PD) − √ρ·X)/√(1−ρ)) |
| 7 | Carteira | Perda e capital simulados com a EDF | `literatura.simular_carteira` | I4 | `portfolio.montecarlo.simular_perdas` | Z_i = √ρ·X + √(1−ρ)·ε_i; default se Z_i < Φ⁻¹(PD_i); L = Σ EAD·LGD·1{default} |
| 8 | Validação | AUC, Brier, binomial, Hosmer-Lemeshow das EDFs e escores | `matrizes.py`, `edf.py`, `literatura.validacao` | I2, I5 | `validation.rating.auc`, `razao_de_acuracia`, `curva_cap`, `brier`, `teste_binomial_por_grade`, `hosmer_lemeshow` | AUC = P(s_default > s_não default); AR = 2·AUC − 1; B = média (p − y)² |
| 10 | CDS | PD neutra ao risco de mercado × EDF | `literatura.hazard_de_cds` | I5 | `pricing.cds.bootstrap_hazards` | s ≈ h·(1−R); Q(t) = e^−∫h |
| 11 | Tranche | Perda de tranche com a EDF média | `literatura.tranches_gaussiana` | I5 | `structured.cdo.tabela_tranches` | EL_tranche = E[min(max(L−a,0), d−a)]/(d−a), cópula gaussiana de um fator |
| 12 | Basileia IRB | Capital regulatório por grau da escala | `literatura.irb` | I5 | `regcap.irb.requerimento_capital`, `correlacao_prescrita` | K = LGD·[Φ((Φ⁻¹(PD)+√R·Φ⁻¹(0,999))/√(1−R)) − PD]·ajuste de maturidade |

Conferência cruzada (`tests/test_literatura.py`): Merton (cap. 2), logística (cap. 1), AUC (cap. 8) e Wilson (referência scipy). Divergências: `docs/errata_loffler_posch.md`.
Instalação: local `pip install -e <pasta curso-risco-credito>`; nuvem: linha `git+https://github.com/walterCNeto/Posch.git@<commit>` no `requirements.txt` (a pasta do pacote é a raiz do repo; sem `subdirectory`).
