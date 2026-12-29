# Merton/KMV — companhias abertas B3 (horizonte 1 ano)

```
pip install -r requirements.txt
python run_all.py
```
Testes: `pytest` (o teste ponta a ponta de `tests/test_qualidade.py`, que roda o pipeline inteiro com `KMV_SIMULA_SEM_PRECO`, é lento e só executa com `KMV_TESTE_LENTO=1`, por exemplo `KMV_TESTE_LENTO=1 pytest tests/test_qualidade.py`; sem a variável ele é pulado).

Saída: `saida/KMV_B3_<último pregão>.xlsx`, com as abas Resultado, Excluídas, Top 30 PD, Setores, Exclusões e flags, Consistência RJ-estresse e Parâmetros.

**ITR/DFP sempre atuais:** a cada rodada, `src/cvm_zip.py` rebaixa os zips de ITR e DFP do ano corrente e do anterior para `raw/zips/` quando o arquivo local tem mais de 1 dia ou quando o tamanho/Last-Modified do servidor mudou (consulta HEAD); só o ITR do ano corrente e a DFP do ano anterior são extraídos para o KMV, e os escores leem o mesmo zip (anos antigos ficam em cache em `raw/escores/` e só são baixados se faltarem).

**Dados:** CVM (FCA valor_mobiliario, ITR do ano corrente → DFP do ano anterior, BPP consolidado → individual, composição de capital sem tesouraria, cad_cia_aberta), yfinance `.SA` (260 pregões até D-1) e BCB SGS 4389 (CDI, convertido para taxa contínua).

**Fonte dos preços (`fonte_precos`):** `"yahoo"` (padrão) ou `"cotahist"`, em `src/precos/config.json` (a variável de ambiente `KMV_FONTE_PRECOS` tem prioridade). Vale para a rodada diária; o painel trimestral, o Ibovespa, as ações em circulação e os splits continuam no Yahoo. Com `cotahist` (`src/precos/cotahist.py`): arquivos anuais e diários da B3 em `data/cotahist/raw/` (fora do git), mercado à vista (TPMERC 010), CODBDI 02, 05–09 e 11, preço por ação = PREULT/100/FATCOT, séries do universo em `data/cotahist/series/` (fora do git). Troca de código emenda pelo ISIN (CODISI) e, na falta, por `src/precos/depara_tickers.csv` (`fator` = multiplicador da quantidade na troca; 1 se não há grupamento). Pregão sem arquivo da B3 entra pelo Yahoo (`fonte = yahoo` na linha) e é substituído numa rodada seguinte. Desdobramentos, grupamentos e bonificações ajustam os preços anteriores (o último é o de tela); os eventos detectados ficam em `data/cotahist/eventos.csv` (`flag = fator_estimado` quando o fator saiu só do preço). **Bonificação paga em outra classe** (uma classe nova da mesma raiz estreia no dia ex, como AXIA7, CYRE4 e RENT4): fator 1 na classe que não recebeu, porque a quantidade dela não muda; a queda do preço fica na série. Decisões revisadas à mão ficam em `src/precos/eventos_manuais.csv` e prevalecem sobre a detecção. Antes de trocar o padrão, `python tools/compara_fontes_precos.py` roda o motor com as duas fontes nas datas-base gravadas (precisa de `work/` e `data/cotahist/raw/`) e grava em `saida/compara_fontes/`. No critério de preço a B3 é a referência: ficam de fora as divergências explicadas (degrau de evento registrado, data com erro identificado do Yahoo, série do Yahoo corrompida) e exige-se 99% nos demais pares.

**Liquidez** (`src/parametros_liquidez.csv`, vale para qualquer fonte): o critério é alguma classe da empresa ter negociado. Até 10 pregões sem negócio, normal; de 11 a 60, analisada com a flag `preco_defasado` e a data do último negócio; acima de 60, `sem cotação`, fora do cálculo do dia, com a última EDF válida dos últimos 12 meses (`edf_ultima`, `data_edf_ultima`, flag `edf_congelada`), que segue valendo nos sinais de alerta e na proteção contra rodada degradada; ticker de σ_E com negócio em menos de 60% dos últimos 252 pregões recebe a flag `sigmaE_pouco_confiavel`. No painel trimestral (backtest e calibragem) ninguém é excluído: só as flags.

**Modelo:**
- E = Σ qtd × preço por classe (ON, PN); as units não entram em E, mas podem ser a classe mais líquida usada para σ_E.
- **Preço via unit:** `build_cvm.py` interpreta `Composicao_BDR_Unit` do FCA (`qtd_on_unit`, `qtd_pn_unit`; NaN se não interpretável). Quando falta a cotação de ON ou PN e há unit cotada, o preço é derivado dia a dia: com uma classe cotada, P_falta = (P_unit − a·P_outra)/b; sem nenhuma, P_ON = P_PN = P_unit/(a+b). Flag `preço derivado da unit`; vale antes do fallback "ON sem cotação: preço PN".
- DP = PC + 0,5 × PNC (na EDF v2, sem os passivos operacionais; ver "EDF v2").
- V e σ_V pelo KMV iterativo sobre a série diária de E (fallback: sistema de 2 equações).
- DD; PD_RN = N(−DD); PD_RW com μ via CAPM.

**Exclusões:** financeiras (setores CVM financeiros + Itaúsa), registro cancelado, sem balanço, sem cotação, DP nulo.
**Flags:** ilíquido (< 80% dos pregões), RJ/falência (CVM), classe sem cotação, várias classes PN, preço defasado, preço derivado da unit, ticker remapeado, mais as flags manuais de `src/overrides.csv`.

**Overrides manuais** (`src/overrides.csv`: `raiz,flag,observacao`): a flag é acrescentada às empresas cuja raiz de ticker (4 letras) está no arquivo, e a aba de consistência as trata como caso conhecido.

**Tickers desatualizados:** em `run_all.py`, ticker do FCA sem preço no yfinance é testado com a mesma raiz e sufixos 3, 4, 5, 6 e 11 (aceito se ≥ 20 pregões nos últimos 60 dias corridos); depois aplica-se o mapa manual `src/ticker_map.csv` (`antigo,novo,observacao`, só com mapeamentos verificados no yfinance). O resultado fica em `work/ticker_map_auto.csv`; a classe vem do sufixo (3 = ON, 4/5/6 = PN, 11 = UNIT) e a empresa recebe a flag `ticker remapeado`.

**μ real-world (CAPM):** `run_all.py` baixa o ^BVSP; β_V = MQO dos excessos de retorno diários de V_t (r_d = (1+CDI)^(1/252) − 1) contra o Ibovespa, truncado em [0; 3] (sem série de V_t: β do equity × E/V). μ = CDI + β_V × PREMIO (PREMIO = 0,05, em `run_all.py` e `kmv.py`), m = ln(1+μ), DD_RW = (ln(V/DP) + m − σ_V²/2)/σ_V. Colunas `beta_V`, `mu_CAPM`, `m_CAPM`. Funções em `src/merton.py` (testes em `tests/`).

**Nomes:** `DENOM_COMERC`/`DENOM_SOCIAL` com acentuação quebrada ("Ã" + caractere fora de A–Z) são corrigidos por `encode('latin1').decode('utf8')`; se falhar, usa-se o nome do FCA.

**Histórico:** a cada rodada, `saida/historico/resultado_<último pregão>.csv` (resultado completo, inclusive excluídas) e `saida/historico/precos_<último pregão>.parquet` (só os tickers usados em σ_E e no preço); arquivos da mesma data são sobrescritos.

`src/build_cvm.py` → `src/kmv.py` → `src/relatorio.py`

**Limpeza de preços:** só pregões com volume > 0; descarta close ≤ 0,01 e aplica Hampel em duas passadas sobre ln(close) (mediana centrada de 11 pregões, limite 1,0; e, nos pregões de baixo volume financeiro < 5% da mediana, mediana de 21, limite 0,5), repetindo até estabilizar. E_t usa forward-fill do último preço válido; σ_E usa só pregões negociados.

**Escala da composição de capital:** a CVM não informa a escala (algumas companhias reportam em milhares). `src/shares_yahoo.py` grava `work/shares_yahoo.csv`; para o ITR mais recente escolhe-se k ∈ {0, 3, 6} que aproxima q·10^k das ações do Yahoo (resíduo < ln 3); senão P/B em [0,05; 50]; senão k = 0 com flag `qtd sem validação externa`. Trimestres anteriores são alinhados ao mais recente; resíduo > ln 1000 descarta o trimestre.

**Eventos societários:** entre datas consecutivas, |ln(q_novo/q_antigo)| > ln 1,2 é evento. Grupamento/desdobramento: soma de até 5 log-retornos consecutivos com |Σlr| > 0,3 e |Σlr + ln(q_novo/q_antigo)| < 0,3. Emissão/conversão: degrau de quantidade só se o preço confirmar (|lr| > 0,3 no trimestre); senão quantidade constante. Se |ln| > ln 1,5 e |lr| > 0,3, a série do KMV recomeça após o evento (≥ 60 pregões). σ_E = desvio-padrão do valor de mercado q(t)·P (sem o dia de emissão/conversão).

**Guardas:** quebra estrutural em V_t (|Δln V| > 0,7) reinicia a série; σ_V > σ_E cai para 2 equações; σ_V < 0,050 cai para 2 equações e depois para a σ_V ingênua de Bharath-Shumway (flags `E ≪ DP...` se E/DP < 0,01, senão `σ_V≈0: verificar dados`). `metodo`: iterativo / 2 eq. / ingênua.

## App

```
pip install -r requirements.txt
streamlit run app.py
```
Painel Streamlit + Plotly que lê **somente** `saida/historico/` (`resultado_`, `precos_`, `series_`, `tratamento_`, `params_<último pregão>`; arquivos `ref_*` só servem de PD "antes"). Barra lateral com data da rodada e de comparação, busca, setor, status, flags (contém alguma / não contém), método, ilíquidos, RJ/reestruturação, slider de PD (log opcional), métrica PD_RN/PD_RW e botão "Rodar pipeline agora" (executa `run_all.py` e mostra o log). Abas: Visão geral, Tabela (CSV/XLSX), Empresa (payoff de Merton e distância ao default), Ranking, Consistência e Tratamento de preços/Exclusões. Sem histórico, o app orienta a rodar o pipeline. Testes: `pytest` (`tests/test_app.py` usa `streamlit.testing.v1.AppTest`).

**Correção de quantidade pelo Yahoo:** depois da normalização de escala, se |ln(E/E_yahoo)| > ln 3 (E_yahoo = ações do Yahoo × último preço do ticker de σ_E) e o ticker não é unit (sufixo 11), a quantidade total passa a ser a do Yahoo, mantida a proporção ON/PN do ITR; flag `qtd substituída pelo Yahoo (grupamento/escala pós-ITR)` (colunas `fator_qtd_yahoo`, `qtd_cvm_antes`).

**Relatório semanal:** `python run_all.py --relatorio` (ou `python relatorio/gerar_relatorio.py [--data AAAA-MM-DD]`) roda `relatorio/tabelas.py` (macros em `relatorio/tex/stats.tex`), `relatorio/figs.py` e `latexmk -xelatex`, gravando `saida/relatorio/KMV_B3_relatorio.pdf`. Requer MiKTeX (https://miktex.org). `run_kmv.bat` gera o PDF só às sextas e faz o `git add` do arquivo novo. As fichas por companhia ficam na aba Empresa do app. Lista de casos conhecidos em `src/conhecidos.py`.

## Eventos de crédito (CVM IPE)

`src/eventos_credito.py` baixa `ipe_cia_aberta_<ano>.zip` (2010 até o ano corrente; cache em `raw/ipe/`, latin-1) e classifica o assunto dos fatos relevantes, comunicados, avisos e documentos de companhias em recuperação por regras de texto (acentos e caixa normalizados) da tabela `src/eventos_padroes.csv` (`categoria;padrao;excluir;descricao`; regex, qualquer linha que case e cuja exclusão não case atribui a categoria; um documento pode ter várias). `src/eventos_fontes.csv` lista as categorias do IPE classificadas e `src/eventos_empresas_excluidas.csv` os emissores fora da base (securitizadoras). Saídas: `work/eventos_credito.csv` (documentos classificados) e `saida/historico/defaults.csv` (`cnpj,data_evento,tipo,link`). Default = primeira ocorrência por empresa de pedido_rj, rec_extrajudicial, falencia, chapter_11, vencimento_antecipado ou inadimplemento, com janela de 365 dias para deduplicar episódios. `src/conhecidos.py` marca como "conhecida" também a empresa com default nos 24 meses até a data-base. Relatório e app têm a aba "Eventos de crédito" (no app, sem `work/` só os defaults aparecem), e o relatório semanal traz a contagem por tipo e ano.

**Limpeza da base de eventos:** `terceiro` = o assunto cita outra companhia aberta do cadastro (nome, nome curto ou ticker; palavras usadas por 25 ou mais empresas não valem) e não cita a própria nem "Companhia"; fica fora de qualquer contagem. Pedido de falência sem decretação, convolação, autofalência ou "da Companhia" é `pedido_falencia_credor`; medida cautelar antecedente e mediação pré-insolvência são `pre_rj` (ambos fora do default). Episódio em curso: depois de um default, os demais documentos da empresa são `continuacao` até um `encerramento_rj` ou 365 dias sem eventos (documentos da categoria IPE de companhias em recuperação mantêm o episódio aberto). `src/eventos_revisao.csv` (`protocolo,decisao,data,tipo,observacao`; decisao = incluir, excluir ou data_corrigida; `tipo` obrigatório em incluir de documento que as regras não classificaram) tem prioridade sobre as regras. `saida/historico/eventos_credito.csv` (colunas enxutas, só documentos classificados, com `terceiro`, `situacao` e `revisao`) alimenta a aba do app na nuvem.

## Escores contábeis de insolvência

Corroboram a PD do Merton/KMV com escores contábeis para **todas as companhias do cadastro** (inclusive financeiras), no corte atual e em painel histórico. `run_all.py` roda `src/escores.py` depois das verificações de qualidade e de gravar o histórico (nada é gravado antes delas).

**Dados (`src/build_cvm.py`, `src/balancos.py`):** BPA, BPP e DRE (consolidado; individual se não houver consolidado) do ITR (2011 em diante) e da DFP (2010 em diante), com `DT_REFER` e `DT_RECEB`. Cada ano é lido do zip da CVM em memória e fica em cache em `raw/escores/` (os dois últimos anos são rebaixados a cada dia). Resultado: `work/balancos.parquet`, uma linha por companhia × documento × data (última versão da reapresentação, com o `DT_RECEB` dessa versão).
- De-para de contas em `src/escores_contas.csv`, por plano: **padrão** (AT 1, AC 1.01, estoques 1.01.04, realizável a LP 1.02.01, PC 2.01, PNC 2.02, PL 2.03, lucros retidos = reservas de lucros 2.03.04 + lucros/prejuízos acumulados 2.03.05, receita 3.01, EBIT 3.05, EBT 3.07, lucro líquido 3.11) e **financeiro** (plano das instituições financeiras e o plano antigo dos bancos: AT 1, PL = conta de 1º nível "Patrimônio Líquido", lucro líquido = conta de 1º nível "Lucro/Prejuízo do período"; sem circulante/não circulante). O plano de cada balanço é detectado pelas contas 1.01, 2.01, 2.02 e 2.03; a descrição de cada conta é conferida no de-para e, se não bater, a conta fica vazia (ex.: planos de seguradoras com 3.05/3.07 trocados).
- **Passivo total = PC + PNC** (a conta 2 da CVM, "Passivo Total", inclui o PL). Capital de giro = AC − PC. Valores em R$ (escala MIL × 1000).
- **TTM** dos fluxos da DRE: DFP do último exercício + acumulado do ITR atual − acumulado do mesmo período do ano anterior (a coluna comparativa do próprio ITR; se faltar, o ITR do ano anterior). Sem DFP do exercício anterior, o TTM fica vazio (`motivo_ttm`). Lucro líquido do trimestre: linha de 3 meses do ITR; na DFP, anual − acumulado de 9 meses.
- **Point-in-time:** um balanço só vale a partir do `DT_RECEB` (`balancos.ate_data`). Reapresentações: vale a última versão, com o seu `DT_RECEB` (a versão anterior deixa de existir na base).

**Escores (`src/escores.py`, uma função por escore, zonas em constantes):** Altman Z (1968, com o E do KMV: zonas 1,81 | 2,99), Z′ (1,23 | 2,90), Z″ (1,10 | 2,60), Z″-EM (3,25 + Z″; 4,15 | 5,85; rating equivalente de Altman (2005) em `rating_altman_zem`), Springate (< 0,862), Zmijewski (P > 0,5) e Kanitz (−3 | 0). Denominador zero ou negativo, ou conta ausente: escore vazio e `motivo_<escore>`; nada é imputado. PL negativo no numerador (Z′, Z″) é válido; PL negativo em denominador (Kanitz) deixa o escore vazio. Financeiras (setores financeiros do KMV e Itaúsa): os escores acima ficam vazios (motivo em coluna) e vale o **Z de estabilidade** de Boyd e Graham (1986), (ROA + PL/AT)/σ(ROA), com ROA = 4 × lucro líquido do trimestre / AT e σ amostral em 12 trimestres (mínimo 8, só com balanços já recebidos). O principal (`z_estab`) usa o **ROA médio da janela** de 12 trimestres no numerador (Laeven e Levine, 2009); a variante com o ROA do trimestre do balanço fica em `z_estab_roa_trim`. `zona_z_estab` = < 0 | 0–10 | 10–30 | > 30 e `quintil_z_estab` = quintil da própria amostra financeira (do corte, no CSV; do painel inteiro, no parquet). Winsorização 1%/99% (`winsoriza`) só no relatório de validação, nunca nos escores gravados.

**Saídas:**
- `saida/historico/escores_<data-base>.csv`: uma linha por companhia do cadastro (cnpj, ticker, setor, financeira, tipo e plano do balanço, `data_balanco`, `dt_receb`, AT, PL, E, cada escore, sua zona e seu motivo; `motivo_geral` para companhia sem balanço de 2010 em diante ou com balanço mais antigo que 15 meses antes da data-base, que fica com escores vazios). Altman Z usa o E do KMV na data-base (só companhias analisadas).
- `saida/historico/escores_painel.parquet`: uma linha por companhia × balanço (DFP e ITR). O Altman Z original só existe quando há preço na data de recebimento (E = ações ON/PN do próprio balanço × último preço dos tickers ON/PN, até 7 dias antes; descartado se E/PL sair de [0,002; 500], sinal de escala errada da quantidade); os preços disponíveis são os do histórico do repositório (a partir de out/2025). Sem preço, Z′ e Z″ (contábeis) são o que vale.
- `work/escores_validacao.txt`: cobertura de cada escore, zonas por escore e por setor, razões winsorizadas e escores dos casos conhecidos (lista curada de `src/conhecidos.py` com default na base) no último balanço recebido antes do default.

Testes: `tests/test_escores.py` (um exemplo calculado à mão por escore, inclusive PL negativo e financeira; TTM com ITR do 3º trimestre; point-in-time).

## Matrizes de PD por escore (`src/matrizes.py`)

Cruzam os escores com a PD do KMV e com defaults observados; `run_all.py` roda depois dos escores e antes da planilha. Saída `saida/historico/matrizes_<data-base>.csv`, formato longo (`escore, tipo_matriz, linha, coluna, metrica, valor, n_obs, aviso`; `aviso` = `n<10` quando a base da linha tem menos de 10 observações, ou `defaults<10` na AUC).
- **Default observado de um balanço** = default da companhia nos 12 meses após o `DT_RECEB` (base limpa `saida/historico/eventos_credito.csv`: `situacao = default`, sem terceiro, credor, pré-RJ nem continuação). No painel entram só balanços com a janela de 12 meses completa até a data-base e de companhias com ações listadas na data (`src/listagem.py`: ações ON/PN/units em Bolsa nas FCA 2010 em diante, com início e fim de negociação; sem fim declarado, vale até 1 ano depois da última FCA em que o papel aparece; companhia cancelada deixa de contar).
- `a_corte_zona` (corte atual, não financeiras): por zona, n, PD_RN e PD_RW (média, mediana, p25, p75) e DD mediano. `b_concordancia`: zona × faixa de PD_RN (< 0,1% | 0,1–1% | 1–5% | 5–20% | > 20%), contagem e % na linha, e `b_spearman` (escore × DD). `c_painel_taxa`: por zona, balanços, defaults em 12 meses, taxa e intervalo de Wilson a 95% (a referência real P); `c_comparacao_PQ`: taxa observada × PD_RN média do corte na zona (Q). `d_auc`: AUC de cada escore no painel e no corte atual (grupo de referência de `src/conhecidos.py`, mesma amostra de analisadas), ao lado da AUC da PD_RN e da PD_RW. Financeiras: só `a` (n), `c` e `d` com o Z de estabilidade.
- A planilha ganha as abas "Escores contábeis" (uma linha por companhia do cadastro) e "Matrizes de PD por escore"; o app, a aba "Escores e matrizes" (tabela filtrável, mapa de calor da concordância, taxa observada com intervalo, AUC) e um quadro de escores na aba Empresa; o relatório semanal traz o resumo.

## Painel histórico trimestral do Merton/KMV (`run_painel.py`, fora do `run_all.py`)

Estima o KMV no fim de cada trimestre (mar/2010 a set/2026) para toda companhia não financeira com ação listada na data (mesmo proxy de listagem das matrizes, `src/listagem.py`), para medir AUC no painel e, depois, calibrar DD → EDF. Não altera a rodada diária; roda sob demanda:

```
python run_painel.py --so-precos   # só os preços (o primeiro download é longo; retomável)
python run_painel.py --nproc 4     # preços (se faltarem), KMV por companhia (retomável) e validação
python run_painel.py --valida      # só monta a amostra e valida, a partir de work/kmv_painel/
python run_painel.py --atualiza    # incrementa os preços já em cache
```

- **Código compartilhado:** a rotina do KMV (Hampel, normalização da quantidade, eventos societários, σ_E, iterativo/2 equações/guarda σ_V > σ_E/quebra estrutural, β) está em `src/kmv_nucleo.py`, usada por `src/kmv.py` (rodada diária; saída idêntica à anterior à extração) e por `src/kmv_painel.py`. O teste `tests/test_kmv_painel.py` reproduz o `kmv.py` numa companhia sintética.
- **Point-in-time:** balanço = o último ITR/DFP com DT_RECEB ≤ t (`balancos.ate_data`), DP = PC + 0,5·PNC. Quantidade de ações = a vigente em t: composição de capital do ITR/DFP (disponível a partir de 2020) e, antes disso, o capital social da FRE (`raw/zips/fre_cia_aberta_<ano>.zip`; vale a partir de max(aprovação, referência), inclui tesouraria). Quantidades são levadas à base pós-split do Yahoo (pela data em que passam a valer) e normalizadas na escala como na rodada diária; a escala é escolhida com a série completa (única informação posterior a t).
- **Preços:** Yahoo `.SA` desde 2009, `raw/precos_hist/<ticker>.parquet` (fechamento sem ajuste de proventos, ajustado a splits, mais a coluna de splits; ticker sem dado vira `<ticker>.vazio`). Janela de 260 pregões do Ibovespa até t; ilíquida se < 80% das sessões; janela com menos de 60 pregões é excluída ("histórico curto"). CDI: SGS 4389 em t (`raw/cdi_4389.csv`), convertido para contínuo.
- **Diferenças em relação à rodada diária** (não há como reproduzi-las no passado): sem a conferência da quantidade com o Yahoo/Fundamentus de hoje, sem `qtd_manual.csv`, sem `overrides.csv`. No lugar, P/VPA > 50 exclui a linha ("qtd inconsistente") e P/VPA < 0,05 só marca.
- **Default em 12 meses** (`default_12m`): default da companhia em (t, t + 12 meses] pela base limpa (`eventos_credito.csv`: `situacao = default`, sem terceiro); NaN quando a janela passa da data-base. Companhia com episódio de default em curso em t (default ou continuação nos 365 dias anteriores) sai da amostra daquela data.
- **Saídas** em `saida/historico/`: `kmv_painel.parquet` (cnpj, ticker, data, dt_refer, dt_receb, E, DP, σ_E, V, σ_V, DD, PD_RN, DD_RW, PD_RW, método, flags, status/motivo, `default_12m`...), `kmv_painel_validacao.txt` (cobertura, AUC, taxa por faixa, trajetória, consistência) e os CSV `kmv_painel_{cobertura,auc,faixas,trajetoria}.csv`.
- **Limites:** o Yahoo não tem preço de parte dos tickers já deslistados (viés de sobrevivência: sem preço, a companhia fica "sem cotação"); o balanço mais antigo é o da DFP 2010, recebido em 2011, então as datas de 2010 não têm KMV.

### Correções do painel (calibragem DD→EDF)

- A normalização de escala da quantidade de ações do painel compara cada trimestre com o vizinho posterior (`encadeia=True` em `kmv_nucleo.normaliza_qtd`); a rodada diária segue com a referência fixa. Isso recuperou a Americanas (fusão LAME/B2W e grupamento de 2024) e reduziu as exclusões por P/VPA > 50 de 354 para 240 observações. Restam Gafisa, Verde Asset, Ambipar, Eneva e outras com desdobramentos e grupamentos sucessivos.
- Gol e Azul: o Yahoo não tem histórico de GOLL4, GOLL54, AZUL4, AZUL53 nem AZUL54 (AZUL3 só desde 2026); ficam sem KMV no painel.
- `python run_painel.py --valida` inclui a comparação controlada com a rodada diária (mesmo balanço e mesma quantidade, preços e CDI do painel).

## Calibragem DD→EDF (`src/edf.py`)

`run_painel.py` estima a EDF ao fim do painel (ou `python src/edf.py`). Modelo A: logit(EDF) = a + b·DD (DD winsorizado em [−2, 10]); modelo B soma o Z″-EM. Erro-padrão agrupado por companhia, piso `EDF_PISO` = 0,05%, validação fora do tempo (treino com rótulo fechado até dez/2019, teste depois). Saídas: `src/edf_calibragem.json` (lido pela rodada), `saida/historico/edf_calibragem.*` e `edf_calibragem_*.csv`.
A rodada diária (`kmv.py` e `run_all.py`) traz as colunas `EDF` (modelo A), `EDF_DD_Z` (modelo B, quando há Z″-EM) e `edf_flag` (DD fora da faixa observada na calibragem); `PD_RN` e `PD_RW` não mudam. O app mostra a EDF em Visão geral, Tabela, Ranking e Empresa, a seção "Calibragem DD→EDF" na aba Consistência e o filtro "Divergências" na aba Escores e matrizes; a planilha tem as colunas e a aba "Calibragem EDF"; o relatório semanal traz a calibragem no Apêndice A.

## EDF v2 e v2b (`versao_edf`, desligada por padrão)

`versao_edf` em `src/edf_config.json`: `"atual"` (padrão), `"v2"` ou `"v2b"`; a variável de ambiente `KMV_VERSAO_EDF` tem prioridade. A v2 muda só o ponto de default, que deixa de fora os passivos operacionais (obrigações trabalhistas, fornecedores, tributos e adiantamentos de clientes; linhas de fornecedores com reverse factoring — risco sacado, forfait, confirming, convênio, cessão de crédito, FIDC, acordos de financiamento — continuam dentro, como dívida financeira). A σ e o mapa DD→EDF são os mesmos. **É premissa assumida**, escolhida no estudo de `tools/estudo_edf_v2.py`, `tools/avalia_edf_v2.py`, `tools/diagnostico_edf_v2.py` e `tools/limite_edf_v2.py` (resultados em `work/edf_v2/`).

- **Critérios de aceite:** (i) AUC fora da amostra até 0,010 abaixo da atual; (ii) EDF média por grau dentro do intervalo de 95% da taxa observada, por bootstrap em blocos por companhia (2.000 reamostragens; Wilson no grau sem default). Entre as aceitas, a maior AUC; em empate de 0,005, a menor mudança mediana da EDF.
- **Monitoramento:** a razão mediana PD_Q/EDF por grau é reportada e não reprova. Ela foi critério na primeira avaliação e contradiz (ii): no G7 a taxa observada (9,362%) já supera a PD_Q mediana (2,307%).
- **Resultado:** DP operacional, σ bruta, mapa vigente: AUC 0,805 contra 0,797, com Brier de 0,018 nas duas.
- **Arquivos:** com a v2, `build_cvm.py` grava `work/operacionais.parquet`, o resultado traz `versao_edf`, `OP_PC` e `OP_PNC`, e os históricos são `kmv_painel_v2.parquet` e `kmv_mensal_v2.parquet`. Provisão, alertas e variação da EDF só comparam rodadas da mesma versão, para a troca não parecer deterioração. `edf_ultima` (EDF congelada de quem está sem cotação) continua sendo a da rodada em que foi calculada.
- **Para ativar:** trocar a chave no JSON. O painel v2 já está em `saida/historico/`; `python run_painel.py` com a v2 ativa o refaz sem mexer na calibragem.
- **v2b (`"v2b"`):** mantém sempre no DP as obrigações fiscais e trabalhistas e retira só fornecedores e adiantamentos de clientes; quem tem sinal de estresse (`src/estresse.py`: evento de crédito na CVM em 24 meses, PL negativo ou EDF atual em G7) fica com o DP atual. Fora da amostra: AUC 0,802 (atual 0,797; v2 0,805), (ii) em 7/7 graus. A diferença para a atual é de 0,004 (IC95 0,000 a 0,009; p = 0,022, sem ajuste para três comparações); a da v2 não é significativa (p = 0,254). Também é premissa assumida. O painel é `kmv_painel_v2b.parquet` e o resultado traz `sinal_estresse`, `COM_PC` e `COM_PNC`. Estudo: `tools/estudo_edf_v2b.py` e `tools/casos_edf_v2b.py`.
- **Execução paralela:** com `"paralelo_v2b": true` (padrão do repositório; `KMV_PARALELO_V2B=0` desliga) e a versão oficial `atual`, a rodada grava `saida/historico/resultado_v2b_<data>.csv` (`cnpj,ticker,DD,EDF,grau,sinal_estresse,grau_atual`) e um resumo de 3 linhas no `run.log` (`src/paralelo_v2b.py`). Marcação, alertas, provisão e app não leem o arquivo, e o resultado oficial não muda. `python tools/monitora_v2b.py` reporta por semana AUC e calibragem nos eventos novos da CVM desde 30/12/2026, migração entre versões e estabilidade dos graus. Os painéis `kmv_painel_v2*.parquet` e os resultados do estudo são anteriores à ampliação da regra de reverse factoring.
- **Comparação entre versões:** `python tools/compara_edf_v2.py <historico_atual> <historico_v2>`.

## Curvas de crédito por emissor (sob demanda)

`python run_aplicacoes.py [data-base]` (a calibragem não faz parte do `run_all.py` diário, que só acumula o histórico da ANBIMA em `anbima_debentures.parquet` e `anbima_ettj.parquet`). Usa o resultado do KMV da data-base, baixa a ETTJ e as taxas de debêntures da ANBIMA e o cadastro do SND (cache em `raw/curvas/` e `raw/debentures/`) e grava em `saida/historico/`:

- `curvas_credito_<data>.parquet`: PD acumulada em P (híbrida própria e efetiva com suporte de grupo; migração; Merton como diagnóstico), a PD implícita de mercado (convenção LGD) e a forma κ, hazards, parcela de crédito por senioridade, gap Q − P e ℓ por indexador (contínuos, decimais);
- `debentures_spread_<data>.csv`: spread de mercado = ℓ + crédito + resíduo, por papel (efetivo ao ano, bps);
- `diagnostico_intra_emissor_<data>.csv`, `estabilidade_spread.csv` e `estabilidade_fora_amostra.csv`;
- `curvas_comparacao_<data>.csv` e `curvas_credito_<data>_validacao.txt`.

Curva de produção em P (híbrida): CPD(T) = 1 − (1 − CPD_migração(T))^f, com f tal que CPD(1) = EDF. PD implícita de mercado (convenção LGD): N⁻¹(Q) = α + β·N⁻¹(P efetiva), com α e β estimados nas debêntures junto com ℓ ≥ 0 e **congelados** em `src/aplicacoes/spread_qp_vigente.json`: a rodada diária reestima só ℓ (`run_aplicacoes.py --modo-qp diario` volta a reestimar α e β; o modo fica em `calibragem_spread.json` e no laudo). α e β só mudam pela recalibragem periódica (`src/recalibragem.py`, componente `spread_qp`, promoção manual). LGD por senioridade em `src/aplicacoes/lgd.csv`; suporte de grupo por regra (`src/aplicacoes/grupos.py`), com as decisões manuais de `src/aplicacoes/grupos.csv`; correções de emissor em `src/aplicacoes/emissores_override.csv`; α, β e ℓ em `src/aplicacoes/calibragem_spread.json`. A ANBIMA só mantém cerca de 5 dias úteis no acesso público: a série cresce com a rodada diária. Na aba **Curvas de crédito** do app.

## Contingência das fontes (`src/fontes.py`)

Toda chamada externa tem 4 novas tentativas (10, 30, 60 e 120 s; dado inexistente e HTTP 4xx não se repetem). Se a fonte falha, vale o último dado gravado dentro da tolerância:

| Fonte | Tolerância | Acima dela |
|---|---|---|
| preços (Yahoo) | sem tolerância (guarda de cobertura de `src/qualidade.py`) | rodada degradada (código 2) |
| ações em circulação (Yahoo, Fundamentus) | 10 dias úteis | rodada degradada |
| CDI (SGS), Ibovespa | 5 dias úteis | rodada degradada |
| CVM (ITR, DFP, FCA, IPE) | 45 dias corridos | rodada degradada |
| ETTJ, debêntures e CRI/CRA da ANBIMA, SND | 3 dias úteis | só as aplicações são puladas (sem CRI/CRA, só eles) |

O registro vai para `saida/historico/fontes_<data>.csv` (fonte, status ok/contingência/falha, data do dado, defasagem, erro) e aparece na faixa do topo do app, na aba **Fontes** da planilha, na seção de qualidade e controles do relatório e nas colunas `fontes_contingencia` dos resultados. Constantes no topo de `src/fontes.py`.

## Instrumentos (`run_aplicacoes.py`)

- **Debêntures:** fluxo pela agenda de eventos e pelos termos de emissão do SND (`src/aplicacoes/preco.py`, base 252 com feriados), descontado pela curva livre de risco do indexador + ℓ(indexador, faixa) + crédito pela PD implícita do emissor. Saídas por papel: preço, taxa e spread de modelo, duration, DV01, CS01, JTD e a conferência do PU contra a ANBIMA (o mesmo fluxo na taxa indicativa). Resgate antecipado é só flag.
- **CRI e CRA:** taxas públicas da ANBIMA (CSV dos últimos 5 dias, devedor por nome, sem CNPJ; acumuladas em `anbima_cri_cra.parquet`). Casamento por nome, com prioridade para `cri_cra_devedores.csv`. Sem cronograma público: fluxo equivalente na duration. Tranches de estruturas com subordinação (`cri_cra_estruturas.csv`) pela cópula gaussiana do cap. 11.
- **Empréstimos e ECL (Res. CMN 4.966):** `src/aplicacoes/ecl.py`, layout em `src/aplicacoes/layout_carteira.md`, base sintética no repo; carteira real só fora do git (`KMV_CARTEIRA`).
- **Carteira consolidada:** `instrumentos_<data>.parquet` e `fluxos_instrumentos_<data>.parquet` (página **Instrumentos** do app). Posições dos títulos são sintéticas (R$ 1 milhão por papel; DI não incentivada no banking, o resto no trading), substituíveis por `src/aplicacoes/posicoes.csv`.
- **Grupos:** controle > 50% pela cadeia do FRE; forte se setor regulado (o SND não informa fiança do controlador), moderado nos demais. Subsidiária sem KMV recebe a curva do controlador (forte) ou a do controlador piorada em 1 grau (moderado).
- **Porte no ℓ:** ln do valor de mercado e do volume emitido testados no resíduo em cada dia do histórico (`liquidez_<data>.csv`); entra o que for significativo e de sinal estável.

## Consistência de preços em mercados líquidos (`run_aplicacoes.py`)

Reproduzir o mercado líquido antes de marcar o ilíquido. A rodada grava `consistencia_*`, `backtest*` e `pla*` em `saida/historico/` (aba **Consistência de preços** do app).

- **Títulos públicos** (`src/aplicacoes/titulos.py`): LTN, NTN-F, NTN-B e LFT às taxas indicativas da ANBIMA, pelas regras oficiais de base 252, truncamento e arredondamento; VNA da NTN-B (com a projeção de IPCA) e da LFT publicados pela ANBIMA; e preço pela ETTJ, com o erro em taxa por vértice. Fonte `anbima_titulos` (tolerância de 3 dias úteis), acumulada em `anbima_titulos_publicos.parquet` e `anbima_vna.parquet`.
- **Debêntures** (`preco.py`, `consistencia.py`): fator DI realizado dia a dia (TDI na 8ª casa, produto truncado na 16ª), incorporação de juros, IPCA do índice vigente entre aniversários, amortização sobre o VNE corrigido, preço até a repactuação e projeção flat-forward 252. Quando o VNA do SND não reproduz o PU par publicado pela ANBIMA (mais de 1 bp), vale o VNA implícito no PU par, com flag. Meta por indexador: mediana ≤ 1 bp e p90 ≤ 3 bp, sem papéis com evento extraordinário.
- **Backtest:** cada debênture não incentivada é escondida e marcada por (a) outros papéis do emissor, interpolados na duration, (b) comparáveis de mesmo setor, indexador e grau e (c) PD implícita + ℓ calibrados sem o emissor.
- **PLA:** P&L só de risco nos dois lados (sem juros/correção do dia e sem cupons e amortizações). Observado: ΔPU da ANBIMA menos o que o motor acumula e paga no dia à curva e taxa da véspera (os eventos já pagos vêm do "PU de Eventos" do SND, porque a agenda só traz os futuros; prêmios, resgates e pagamentos não liquidados tiram o par da amostra). Explicado: reavaliação completa com a curva e o spread (do emissor) do dia seguinte; a versão por sensibilidades (DV01·Δcurva + CS01·Δspread) fica para comparação. Segmentado por indexador, nº de papéis do emissor e valor de mercado, com e sem os pares de taxa indicativa inalterada. O semáforo do FRTB (Spearman verde ≥ 0,80 e vermelho < 0,70; KS verde ≤ 0,09 e vermelho > 0,12) só vale a partir de 60 dias de histórico; antes, "em acompanhamento".
- **Regressão:** `tests/data/` congela um dia; `tests/test_consistencia_precos.py` exige as metas. Mudança no motor que as quebre não passa.
- **Suporte de grupo:** vale só para quem não tem KMV próprio; companhia listada usa a própria curva, salvo linha em `grupos.csv`.

## Marcação a mercado de debêntures, CRI e CRA (`src/aplicacoes/marcacao.py`)

Hierarquia em **degraus** (regra interna), com spread efetivo sobre a curva do indexador na duration; o **nível do CPC 46 / IFRS 13** de cada papel sai na coluna `nivel_cpc46`:

- **D (recuperação)**, papel em **default formal**: RJ/RE ajuizada ou vencimento antecipado declarado (IPE da CVM, episódio em curso; RE só se requerida, vencimento antecipado só se declarado, RJ encerrada sai) **ou** juros/amortização/vencimento "NÃO LIQUIDADO" no SND nos últimos 365 dias, antes da data-base e sem pagamento liquidado depois (`default_snd`). Preço e spread nunca classificam. O laudo diz, por papel, o evento que o colocou em D (IPE, SND ou ambos) e a data; os que só têm o SND ficam em `default_snd_sem_ipe_<data>.csv`. Não usa spread nem reporta taxa. PU médio dos negócios na janela; sem negócios, o PU em % do par dos outros papéis do emissor, da mesma espécie no SND (quirografária, garantia real, flutuante, subordinada), em default que negociaram (ponderado por volume); sem eles, `RECUPERACAO_PADRAO` (30% do PU par), com aviso.

1. negócios **extragrupo** do próprio papel nos últimos *n* dias úteis (padrão 5), média ponderada por volume, com pelo menos 3 negócios. Antes de qualquer critério, o filtro de consistência descarta da janela o negócio cujo spread difira mais de max(k × |referência|, d) da ANBIMA indicativa do papel (taxa ou, sem ela, o spread implícito no PU indicativo; nunca vira preço), sem ANBIMA da mediana dos demais negócios da janela, e, com um negócio só, do último spread aceito; k = 1 e d = 100 bps em `src/aplicacoes/consistencia_negocios.json`; o descartado leva a flag `negocio_inconsistente` com o motivo;
2. taxa indicativa ANBIMA do papel; e **2b**, negócios intragrupo do papel (mesmo mínimo), só quando não há indicativa e, sem PU indicativo da ANBIMA, descartando os que ficam a mais de d (100 bps) da curva do emissor (degrau 3) ou, sem ela, da curva do degrau 6;
3. mesmo emissor: outros papéis do emissor interpolados na duration;
4. comparáveis (mesmo setor, indexador e tratamento fiscal, grau ± 1, duration ± 2 anos, pelo menos 5) combinados com o modelo, com pesos pelo inverso do erro quadrático do backtest na faixa de liquidez do emissor;
5. modelo sozinho (PD implícita + ℓ);
6. curva de spread por rating, setor e duration (os isentos dos degraus 5 e 6 partem da referência **tributada** e somam o **prêmio de isenção**: mediana de isento − tributado por setor e faixa de duration nos degraus 1 a 3, em `premio_isencao_<data>.csv`; a curva e o ℓ dos isentos já embutem a isenção, por isso não se soma o prêmio a eles), calibrada nos papéis marcados nos degraus 1 a 3 da mesma data (mediana da célula; com menos de 5 papéis, setor, depois só duration e por fim todos), sempre no mesmo indexador e tratamento fiscal. Faixa = p90 do erro leave-one-out da curva.

| Nível CPC 46 | Quando |
|---|---|
| 1 | degrau 1 em mercado ativo: negócios em pelo menos `MIN_DIAS_NEG` (60%) dos dias úteis da janela e volume de pelo menos `MIN_VOLUME` (R$ 1 milhão) |
| 2 | degrau 1 sem mercado ativo; degraus 2, 2b e 3; degrau 4 só com comparáveis |
| 3 | degrau 4 com modelo; degraus 5, 6 e D |

**Universo:** além dos papéis dos arquivos da ANBIMA, entram os de `negocios_b3` (DEB, CRI, CRA) com negócios nos últimos 20 dias úteis e sem taxa indicativa: debêntures pelo cadastro e agenda do SND; CRI/CRA pelo cadastro público ou manual. Sem cadastro, ficam em **"sem marcação: falta cadastro"**, listados no laudo por volume (não se deduz o indexador pelo nível da taxa). `cadastro_manual_cri_cra.csv` (codigo, indexador, taxa_emissao, vencimento, **pu_par** ou **vna**): sem `pu_par`/`vna` o PU é indicativo (sobre nominal de 1.000) e os negócios não viram taxa.

**Controles por papel** (colunas de `marcacao_<data>.csv`, resumo no laudo): `desvio_emissor_bps` (spread marcado − curva do emissor na duration; `flag_desvio_emissor` quando |desvio| > p90 do degrau 3 da classe) e `emissao_implicita` (taxa de emissão que, com a taxa de mercado, o %PU par e a duration, fecha o preço; `flag_emissao` quando difere da do cadastro em mais de 0,5 p.p. no %DI ou 25 bps nos demais; só com duration ≥ 0,25 ano). A calculadora do app aceita taxa ou PU e devolve o outro, a emissão implícita, a curva do emissor, o desvio, o degrau e o nível CPC 46.

CRI/CRA sem indexador cadastrado ficam **sem marcação**. Para os que a ANBIMA publica com o índice em branco, `cadastro_cri_cra.py` cruza o informe mensal das securitizadoras (CVM, fonte `cvm_securit`) com a base de ISINs da B3 (fonte `b3_isin`); quando as duas não bastam, vale o que for preenchido em `src/aplicacoes/cadastro_manual_cri_cra.csv`.

**Intragrupo:** o preço do degrau 1 e o teste de mercado ativo usam só negócios EXTRAGRUPO; o intragrupo forma preço apenas no 2b. A ordem vem de `backtest_intragrupo_<data>.csv` (prever o negócio extragrupo do dia seguinte com extragrupo, intragrupo ou a indicativa), citado no laudo.

- **Negócios:** tabela "Negociação consolidada" do Boletim Diário da B3 (pública, cerca de 18 meses), acumulada em `saida/historico/negocios_b3.parquet` pela rodada diária (`negocios.py`), com a conferência de completude de cada dia em `negocios_b3_coleta.csv` (a página seguinte à parada não pode ter DEB, CRI ou CRA). As taxas de CRI/CRA da ANBIMA seguem em `anbima_cri_cra.parquet`.
- **Saídas de `run_aplicacoes.py`:** `marcacao_<data>.csv`, `marcacao_distribuicao_<data>.csv` (degrau × nível CPC 46), `laudos_marcacao_<data>.txt` (com o resumo, as exceções de cadastro de CRI/CRA por volume e a seção "Limitações"), `backtest_hierarquia*_<data>.csv`, os insumos `marcacao_{insumos,fluxos,negocios,curva}_<data>.parquet` (lidos pela calculadora da aba **Instrumentos**) e `src/aplicacoes/tolerancias_marcacao.csv` (p90 do erro por método e faixa de liquidez, que dá a faixa de incerteza do laudo).
- **Degraus 1 e 2:** o erro é medido entre negócios e indicativa nos dias do histórico; **degraus 3 a 6:** leave-one-out (o próprio papel fica sem negócios e sem indicativa).
- **Sem cadastro:** CRI/CRA são precificados pelo fluxo equivalente na duration; sem taxa/PU, ou com lastro pulverizado, por um cronograma sintético (mensal com SAC e CPR no pulverizado).


## Provisão corporate (`src/provisao/`, aba "Provisão (4.966)" do app)

Ferramenta de **apoio** ao cálculo de provisão da carteira corporate (Res. CMN 4.966 / IFRS 9) com a PD de mercado do KMV. **Não substitui o modelo do banco**: serve para comparar o estágio e a perda esperada do banco com o que a EDF mostra.

**Uso:** na aba, "Baixar layout (XLSX)" (abas `Operacoes` com 10 linhas de exemplo, `Dicionario` e `Parametros`), preencher `Operacoes`, enviar o arquivo; ou "Usar base simulada". A aba mostra a regra de prioridade ativa, provisão total e por estágio, cartões de PD de último recurso, sem identificação do tomador, suporte de grupo e casamento, a tabela por operação, o diagnóstico do estágio 2, PD interna × EDF, "SICR antecipado pelo mercado" e o universo de mercado fora da carteira. O arquivo enviado é lido em memória: nada é gravado em disco.

**Layout** (`layout.py`; `valida` junta todos os erros, com as linhas da planilha). Colunas obrigatórias: `id_operacao`, `cnpj` (o valor pode ficar vazio, com aviso), `modalidade`, `data_contratacao`, `data_vencimento`, `tipo_amortizacao` (`bullet`|`price`|`sac`), `saldo_devedor`, `taxa_efetiva_aa`.
Opcionais: `razao_social`, `setor`, `limite_nao_utilizado`, `ccf`, `lgd`, `tipo_garantia`, `valor_garantia`, `dias_atraso`, `reestruturado_dificuldade_financeira`, `renegociado_comercial`, `falencia`, `carteira_bcb` (C1..C5), `pd_interna_12m`, `rating_interno`, `pd_originacao`, `estagio_atual`. Taxas, PDs, CCF e LGD em fração (0,14 = 14%). A antiga coluna `renegociado` não é mais lida (gera aviso).

**Cruzamento de entidade** (`pd.casa`, coluna `casamento`), na ordem: `exato` (14 dígitos); `raiz` (8 dígitos: filiais); `grupo` (controladora com ações, pelo mapa `grupos_<data>.csv`, montado do FRE; suporte forte ou moderado); `nenhum`. No casamento por grupo a EDF da controladora entra como **referência**, com a flag "suporte de grupo" e alerta: não é PD do tomador. Vale a mesma regra das curvas de crédito: suporte **forte** usa a PD da controladora; **moderado**, a da controladora **piorada em 1 grau** da escala mestra (a curva de crédito do próprio emissor, quando existe). Evento de default ou falência da controladora só gera alerta; o do próprio tomador (CNPJ ou raiz) leva ao estágio 3. CNPJ vazio: não cruza, recebe só a PD interna ou a de último recurso e fica marcado "sem identificação do tomador".

**Prioridade da PD** (parâmetro `pd.prioridade_pd`):
- `interna` (padrão): o modelo aprovado do banco (`pd_interna_12m`) prevalece. O estágio automático vem só de atraso, evento formal (ou falência), reestruturação e SICR pela PD interna; o SICR de mercado é **sinal de acompanhamento** e não muda o estágio. Sem PD interna, a ECL usa a EDF.
- `mercado` (para quem não tem modelo próprio, como uma asset): a EDF/curva do KMV prevalece; a PD interna é a alternativa.

Nos dois modos, sem as duas: mediana da EDF do setor × grau (`rating_interno` da escala mestra; mínimo de 3 pares) ou do grau; por último, mediana da EDF da amostra com a flag **PD de último recurso** (listada no topo da aba; não gera SICR). A saída traz `pd_usada`, `pd_alternativa` e as duas fontes. A PD interna tem só 12 meses: a curva lifetime dela é de hazard constante.

**SICR na mesma série** (`pd.serie_sicr`): a PD na originação e a atual vêm sempre da mesma fonte.
- `EDF KMV`: originação no painel trimestral na `data_contratacao` (até 200 dias antes; no grupo, a da controladora, sem a penalidade de grau, que é de nível); atual na rodada da data-base.
- `PD interna`: sem painel na contratação, `pd_originacao` informada × `pd_interna_12m`.
- `sem comparação`: sem um dos pares, não há SICR.

**SICR de mercado, relativo ao setor:** razão relativa = (EDF / mediana EDF do setor) atual ÷ a mesma razão na originação. Setor do KMV; sem setor, ou com menos de 3 companhias em alguma das duas datas, mediana da amostra. É o mesmo que comparar a EDF atual com a EDF da originação corrigida pelo movimento do setor, e os limiares do SICR (≥ 2× e ≥ 0,5 p.p.) valem sobre esse par. A saída traz `razao_absoluta`, `razao_relativa` e `referencia_setorial`.
- Modo `mercado`: leva ao estágio 2 só se valer em `sicr_persistencia_meses` (padrão 2) observações mensais consecutivas: a da data-base e a de um mês antes. Sem a observação, a persistência não é verificável, o estágio não muda e há alerta.
- Modo `interna`: vira a flag "SICR sinalizado pelo mercado" (cartão, quadro de acompanhamento na aba e aba `Avisos` do XLSX), sem exigir persistência, que é informada em coluna.

**Observações mensais** (`painel_mensal.py`): o painel é trimestral, então os pontos mensais são calculados com o mesmo método do painel, completando os preços com os da rodada, e gravados em `saida/historico/kmv_mensal.parquet`. O `run_kmv.bat` roda o script logo após cada rodada bem-sucedida e versiona o arquivo no commit automático. O script só grava se reproduzir a EDF da rodada na data-base; se falhar, a rodada segue, `saida/run.log` registra e a aba avisa quando a persistência não for verificável.

**Choque sistêmico:** a aba mostra a variação da mediana da EDF da amostra contra o último trimestre do painel e contra cerca de 12 meses antes, como evidência para ajuste prospectivo (overlay). Fica fora do estagiamento e da provisão.

A rodada da data-base é o ponto corrente da própria série do painel: mesma calibragem, e o método do painel aplicado em 11/12/2026 com os preços da rodada reproduz a EDF dela (razão mediana 1,000; p25 = p75 = 1,00; 222 companhias). Comparar com o último trimestre do painel (30/09) ignoraria a piora posterior: a volatilidade mediana das ações foi de 36% a 74% a.a. entre 01/10 e 11/12.

Frequência de SICR em datas de contratação uniformes nos últimos 5 anos (sorteio, semente 4966; 42 mil pares com as duas EDFs): SICR de 38,7% pela razão absoluta (mediana 1,91), 12,6% pela relativa ao setor (mediana 0,95) e 9,8% pela relativa com persistência.

**Estágios e ECL** (`ecl.py`). Estágio 3: falência decretada, evento formal (degrau D, default no IPE ou no SND), atraso > 90 dias ou reestruturação por dificuldade financeira. Estágio 2: atraso > 30 dias ou SICR (conforme o modo de prioridade; ver acima). Renegociação comercial não muda o estágio. Estágio 1: os demais. EAD = saldo + CCF × limite não utilizado. ECL: estágio 1 = PD(12m, ou até o vencimento se menor) × LGD × EAD, sem desconto; estágio 2 = Σ ΔPD(t) × LGD × EAD(t) × desconto pela taxa efetiva, mensal, com a amortização, nunca abaixo do 12m; estágio 3 = máx(LGD × EAD, piso × saldo_devedor).

**Pisos** (perda incorrida, Anexo I da [Resolução BCB nº 352/2023](https://www.bcb.gov.br/estabilidadefinanceira/exibenormativo?tipo=Resolu%C3%A7%C3%A3o%20BCB&numero=352), texto consolidado versão 6, com as alterações das Res. BCB 397/2024, 483/2025, 504/2025, 553/2026 e 571/2026, consultado em 15/12/2026). Transcritos por carteira C1..C5 e **meses completos desde o inadimplemento** (atraso > 90 dias): meses = parte inteira de (dias_atraso − 90) / 30,4375. Valem só para ativo inadimplido (não para estágio 3 por evento ou reestruturação sem atraso). Aplicados sobre o **saldo contábil bruto** (`saldo_devedor`), sem o CCF do limite não utilizado.

**Falência (art. 77):** provisão de 100% do saldo (ou LGD × EAD, se maior), com o campo `falencia` = 1 ou quando o cadastro da CVM mostra o tomador (CNPJ ou raiz) como `FALIDA`. Fato relevante do IPE na categoria falência só gera alerta: a categoria mistura pedido de credor, certidão negativa, falência de subsidiária e decisões revertidas.

**Art. 78** (provisão adicional para perda esperada da metodologia simplificada): **não implementado**.

**Parâmetros** (`parametros_provisao.csv`; a aba `Parametros` de um arquivo enviado os substitui): prioridade da PD, limites de SICR e estágio 3, CCF e LGD padrão, carteira assumida e pisos. Uma aba `Parametros` no formato antigo de pisos (em dias de atraso) é recusada, com aviso. Os limiares de SICR, LGD e CCF são premissas da ferramenta.

**XLSX do resultado:** `Operacoes` (uma linha por operação enviada, com casamento, PD usada e alternativa, fontes, flags, motivo do estágio e piso), `Resumo`, `Divergencias`, `Avisos` (avisos da validação e contagens dos cartões), `Fora_da_carteira` (companhias do KMV que não são tomadoras, por EDF, com a variação na semana), `Parametros` e `Leia-me` (data-base do KMV, regra ativa, versão da Res. BCB 352 dos pisos e SHA-256 do arquivo enviado, ou "base simulada, semente N").

**Base simulada** (`simulada.py`, semente fixa, `simulada=True`): 150 operações (CNPJ exato, filiais, subsidiárias, empresas fictícias e sem CNPJ). Só atrasos, reestruturação e evento formal são dosados; as datas de contratação são uniformes entre 3 e 48 meses, sem escolha. A PD interna simulada é estável (TTC): média da EDF do painel nos últimos 12 trimestres (mínimo 4), no centro do grau G1..G9, com ±1 grau em poucos casos; empresas sem ações têm grau sorteado. A originação interna é a mesma medida na data da contratação.

**Limitações:**
- **Contratações depois do último trimestre do painel** (30/09/2026) usam esse trimestre como originação: em período de piora rápida, operação recém-contratada pode aparecer com SICR. Atualizar o painel antes de usar.
- Sem ajuste prospectivo (cenários macro), sem cura nem migração entre estágios, fluxo mensal sem cupom intermediário, taxa efetiva constante, PD de mercado só para companhias do KMV, EAD do limite por CCF único, evento formal só pelas fontes públicas.

## Coleta diária das fontes (`coleta_diaria.py`)

Só baixa e acumula em `saida/historico/` (sem KMV nem aplicações): ANBIMA debêntures e ETTJ, ANBIMA CRI/CRA, negócios da B3 (DEB, CRI, CRA) e SND (`snd_cadastro.parquet` e `snd_eventos.parquet`, com os eventos pagos e não liquidados que o degrau D lê). As fontes públicas guardam poucos dias; coletar todo dia útil evita buracos. `python coleta_diaria.py [AAAA-MM-DD]`; log em `saida/coleta_diaria.log`; saída 1 se alguma fonte falhou.

Agendar no Agendador de Tarefas do Windows, em dia útil às 20 h (PowerShell ou Prompt, ajustando os caminhos):

```
schtasks /Create /TN "KMV coleta diaria" /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 20:00 /TR "\"C:\Users\Lenovo\anaconda3\python.exe\" \"C:\Users\Lenovo\Desktop\Desktop\Mestrado FGV\KMV\coleta_diaria.py\"" /F
```

Para testar: `schtasks /Run /TN "KMV coleta diaria"`; para remover: `schtasks /Delete /TN "KMV coleta diaria" /F`. Pela interface: Agendador de Tarefas > Criar Tarefa Básica > Semanalmente (seg a sex, 20:00) > Iniciar um programa: `python.exe` com o argumento `coleta_diaria.py` e "Iniciar em" a pasta do repositório. Feriados não têm arquivo publicado: a coleta apenas não acrescenta nada. Os arquivos coletados vão para o git na próxima rodada (`run_kmv.bat`, que faz `git add saida/historico`).
