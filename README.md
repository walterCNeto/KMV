# Merton/KMV — companhias abertas B3 (horizonte 1 ano)

```
pip install -r requirements.txt
python run_all.py
```
Saída: `saida/KMV_B3_<último pregão>.xlsx`, com as abas Resultado, Excluídas, Top 30 PD, Setores, Exclusões e flags, Sanidade RJ-estresse e Parâmetros.

**Dados:** CVM (FCA valor_mobiliario, ITR do ano corrente → DFP do ano anterior, BPP consolidado → individual, composição de capital sem tesouraria, cad_cia_aberta), yfinance `.SA` (260 pregões até D-1) e BCB SGS 4389 (CDI, convertido para taxa contínua).

**Modelo:**
- E = Σ qtd × preço por classe (ON, PN); as units não entram em E, mas podem ser a classe mais líquida usada para σ_E.
- DP = PC + 0,5 × PNC.
- V e σ_V pelo KMV iterativo sobre a série diária de E (fallback: sistema de 2 equações).
- DD; PD_RN = N(−DD); PD_RW com μ_V truncado em [r, r+15%].

**Exclusões:** financeiras (setores CVM financeiros + Itaúsa), registro cancelado, sem balanço, sem cotação, DP nulo.
**Flags:** ilíquido (< 80% dos pregões), RJ/falência (CVM), classe sem cotação, várias classes PN, preço defasado.

`src/build_cvm.py` → `src/kmv.py` → `src/relatorio.py`
