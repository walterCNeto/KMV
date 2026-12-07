# Merton/KMV — companhias abertas B3 (horizonte 1 ano)

```
pip install -r requirements.txt
python run_all.py
```
Saída: `saida/KMV_B3_<último pregão>.xlsx`, com as abas Resultado, Excluídas, Top 30 PD, Setores, Exclusões e flags, Sanidade RJ-estresse e Parâmetros.

**Dados:** CVM (FCA valor_mobiliario, ITR do ano corrente → DFP do ano anterior, BPP consolidado → individual, composição de capital sem tesouraria, cad_cia_aberta), yfinance `.SA` (260 pregões até D-1) e BCB SGS 4389 (CDI, convertido para taxa contínua).

**Modelo:**
- E = Σ qtd × preço por classe (ON, PN); as units não entram em E, mas podem ser a classe mais líquida usada para σ_E.
- **Preço via unit:** `build_cvm.py` interpreta `Composicao_BDR_Unit` do FCA (`qtd_on_unit`, `qtd_pn_unit`; NaN se não interpretável). Quando falta a cotação de ON ou PN e há unit cotada, o preço é derivado dia a dia: com uma classe cotada, P_falta = (P_unit − a·P_outra)/b; sem nenhuma, P_ON = P_PN = P_unit/(a+b). Flag `preço derivado da unit`; vale antes do fallback "ON sem cotação: preço PN".
- DP = PC + 0,5 × PNC.
- V e σ_V pelo KMV iterativo sobre a série diária de E (fallback: sistema de 2 equações).
- DD; PD_RN = N(−DD); PD_RW com μ_V truncado em [r, r+15%].

**Exclusões:** financeiras (setores CVM financeiros + Itaúsa), registro cancelado, sem balanço, sem cotação, DP nulo.
**Flags:** ilíquido (< 80% dos pregões), RJ/falência (CVM), classe sem cotação, várias classes PN, preço defasado, preço derivado da unit, ticker remapeado, mais as flags manuais de `src/overrides.csv`.

**Overrides manuais** (`src/overrides.csv`: `raiz,flag,observacao`): a flag é acrescentada às empresas cuja raiz de ticker (4 letras) está no arquivo, e a aba de sanidade as trata como caso conhecido.

**Tickers desatualizados:** em `run_all.py`, ticker do FCA sem preço no yfinance é testado com a mesma raiz e sufixos 3, 4, 5, 6 e 11 (aceito se ≥ 20 pregões nos últimos 60 dias corridos); depois aplica-se o mapa manual `src/ticker_map.csv` (`antigo,novo,observacao`, só com mapeamentos verificados no yfinance). O resultado fica em `work/ticker_map_auto.csv`; a classe vem do sufixo (3 = ON, 4/5/6 = PN, 11 = UNIT) e a empresa recebe a flag `ticker remapeado`.

**μ no piso/teto:** o resultado traz `mu_no_piso` (μ < r) e `mu_no_teto` (μ > r + 15%); a aba Parâmetros mostra o % das empresas analisadas em cada caso (fallback de 2 equações não conta em nenhum).

**Nomes:** `DENOM_COMERC`/`DENOM_SOCIAL` com acentuação quebrada ("Ã" + caractere fora de A–Z) são corrigidos por `encode('latin1').decode('utf8')`; se falhar, usa-se o nome do FCA.

**Histórico:** a cada rodada, `saida/historico/resultado_<último pregão>.csv` (resultado completo, inclusive excluídas) e `saida/historico/precos_<último pregão>.parquet` (só os tickers usados em σ_E e no preço); arquivos da mesma data são sobrescritos.

`src/build_cvm.py` → `src/kmv.py` → `src/relatorio.py`

**σ_E robusta e eventos societários:** preços com close ≤ 0,01 são descartados. Para cada empresa calculam-se `sigma_E_classica` (desvio-padrão × √252) e `sigma_E_robusta` (1,4826 × MAD × √252) dos log-retornos do ticker de σ_E. Se classica/robusta > 3 ou há |log-retorno| > 1,0, a empresa recebe a flag `salto de preço / evento societário`, σ_E do modelo = robusta e a série E_t do KMV usa só os pregões a partir do último salto (último |log-retorno| > 1,0, ou o dia do maior |log-retorno| se só a razão disparou), se forem ≥ 60; senão, sistema de 2 equações (flag `fallback 2 eq.`). Aba "Saltos de preço" compara PD_RN antes (σ clássica, série inteira) e depois.
