# Layout da carteira de empréstimos PJ (ECL, Res. CMN 4.966)

CSV com cabeçalho, separador vírgula, UTF-8, decimal com ponto, datas AAAA-MM-DD. Uma linha por contrato.

| Coluna | Conteúdo |
|---|---|
| `contrato` | identificador único |
| `cnpj` | CNPJ do devedor (14 dígitos, com ou sem pontuação) |
| `saldo` | saldo devedor na data-base (R$) |
| `taxa` | % a.a.: spread sobre o indexador (CDI, IPCA) ou taxa total (PRE) |
| `indexador` | `CDI`, `IPCA` ou `PRE` |
| `sistema` | amortização do saldo remanescente: `bullet`, `sac` ou `price` |
| `periodicidade_meses` | intervalo entre pagamentos |
| `vencimento` | data do último pagamento |
| `garantia` | `quirografaria`, `garantia_real`, `flutuante` ou `subordinada` (define a LGD de `lgd.csv`) |
| `data_originacao` | data da contratação |
| `grau_originacao` | grau da escala mestra na originação (`G1` ao último rating de `src/escala_mestra.csv`) |
| `edf_originacao` | opcional: EDF de 1 ano na originação |
| `problematico` | opcional: 1 = ativo problemático (estágio 3) |

A base `carteira_sintetica.csv` (cerca de 200 contratos com CNPJs do KMV) é fictícia e serve a testes e demonstração. **Carteiras reais ficam fora do git**: aponte a variável de ambiente `KMV_CARTEIRA` para o arquivo, em uma pasta fora do repositório (o código recusa um caminho de carteira real dentro dele). As saídas com contratos de uma carteira real também não são gravadas em `saida/historico/`.
