# Merton/KMV — companhias abertas B3 (horizonte 1 ano)

```
pip install -r requirements.txt
python run_all.py
```
Saída: `saida/KMV_B3_<último pregão>.xlsx`, com as abas Resultado, Excluídas, Top 30 PD, Setores, Exclusões e flags, Consistência RJ-estresse e Parâmetros.

**Dados:** CVM (FCA valor_mobiliario, ITR do ano corrente → DFP do ano anterior, BPP consolidado → individual, composição de capital sem tesouraria, cad_cia_aberta), yfinance `.SA` (260 pregões até D-1) e BCB SGS 4389 (CDI, convertido para taxa contínua).

**Modelo:**
- E = Σ qtd × preço por classe (ON, PN); as units não entram em E, mas podem ser a classe mais líquida usada para σ_E.
- **Preço via unit:** `build_cvm.py` interpreta `Composicao_BDR_Unit` do FCA (`qtd_on_unit`, `qtd_pn_unit`; NaN se não interpretável). Quando falta a cotação de ON ou PN e há unit cotada, o preço é derivado dia a dia: com uma classe cotada, P_falta = (P_unit − a·P_outra)/b; sem nenhuma, P_ON = P_PN = P_unit/(a+b). Flag `preço derivado da unit`; vale antes do fallback "ON sem cotação: preço PN".
- DP = PC + 0,5 × PNC.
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

**Artigo:** `python run_all.py --artigo` (ou `python artigo/gerar_artigo.py [--data AAAA-MM-DD]`) roda `artigo/tabelas.py` (macros em `artigo/tex/stats.tex`), `artigo/figs.py` e `latexmk -xelatex`, gravando `saida/artigo/KMV_B3_artigo.pdf`. Requer MiKTeX (https://miktex.org). `run_kmv.bat` gera o PDF só às sextas. Lista de casos conhecidos em `src/conhecidos.py`.

## Eventos de crédito (CVM IPE)

`src/eventos_credito.py` baixa `ipe_cia_aberta_<ano>.zip` (2010 até o ano corrente; cache em `raw/ipe/`, latin-1) e classifica o assunto dos fatos relevantes, comunicados, avisos e documentos de companhias em recuperação por regras de texto (acentos e caixa normalizados) da tabela `src/eventos_padroes.csv` (`categoria;padrao;excluir;descricao`; regex, qualquer linha que case e cuja exclusão não case atribui a categoria; um documento pode ter várias). `src/eventos_fontes.csv` lista as categorias do IPE classificadas e `src/eventos_empresas_excluidas.csv` os emissores fora da base (securitizadoras). Saídas: `work/eventos_credito.csv` (documentos classificados) e `saida/historico/defaults.csv` (`cnpj,data_evento,tipo,link`). Default = primeira ocorrência por empresa de pedido_rj, rec_extrajudicial, falencia, chapter_11, vencimento_antecipado ou inadimplemento, com janela de 365 dias para deduplicar episódios. `src/conhecidos.py` marca como "conhecida" também a empresa com default nos 24 meses até a data-base. Relatório e app têm a aba "Eventos de crédito" (no app, sem `work/` só os defaults aparecem), e o artigo uma subseção com a contagem por tipo e ano.

**Limpeza da base de eventos:** `terceiro` = o assunto cita outra companhia aberta do cadastro (nome, nome curto ou ticker; palavras usadas por 25 ou mais empresas não valem) e não cita a própria nem "Companhia"; fica fora de qualquer contagem. Pedido de falência sem decretação, convolação, autofalência ou "da Companhia" é `pedido_falencia_credor`; medida cautelar antecedente e mediação pré-insolvência são `pre_rj` (ambos fora do default). Episódio em curso: depois de um default, os demais documentos da empresa são `continuacao` até um `encerramento_rj` ou 365 dias sem eventos (documentos da categoria IPE de companhias em recuperação mantêm o episódio aberto). `src/eventos_revisao.csv` (`protocolo,decisao,data,tipo,observacao`; decisao = incluir, excluir ou data_corrigida; `tipo` obrigatório em incluir de documento que as regras não classificaram) tem prioridade sobre as regras. `saida/historico/eventos_credito.csv` (colunas enxutas, só documentos classificados, com `terceiro`, `situacao` e `revisao`) alimenta a aba do app na nuvem.
