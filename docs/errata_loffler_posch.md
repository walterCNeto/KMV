# Errata e divergências: Löffler & Posch × curso (credrisk) × KMV

Uma linha por divergência. Classificação: **erro do livro/planilha** | **convenção** | **erro nosso**. Curso = `walterCNeto/Posch` @ `12046448`. O repo do curso não traz errata registrada (busca por "errata", "divergência", "planilha" em README, notebooks, scripts e apêndices: nenhuma ocorrência relevante); a coluna "livro/planilha" usa os valores de `tests/data/loffler_posch_cap2_*` e de `tests/test_merton_book.py`.

| Cap. | Tabela / objeto | Livro/planilha | Curso | KMV | Classificação | Decisão |
|---|---|---|---|---|---|---|
| 2 | T1, σ_V do procedimento iterativo | 0,28416 | 0,21930 (L e r escalares = último dia) | 0,28416 (L e r diários); 0,21930 com escalares | convenção | A planilha usa barreira e taxa diárias (5 valores de L, 143 de r em T1); `estimar_iterativo` recebe escalares. O KMV mantém a série diária. A conferência cruzada usa escalares nos dois lados. |
| 2 | T1, V no último dia | 75 602,086 | 76 015,245 (escalares) | 75 602,086 (diários); 76 015,245 (escalares) | convenção | Mesma causa da linha anterior. |
| 2 | Critério de parada do iterativo | não se aplica | \|Δσ\| < 1e-8 | \|Δσ\| < 1e-6, chute inicial σ_E·E/(E+D) | convenção | Na mesma entrada a diferença é 1,3e-9 em σ_V e 4,7e-9 em V (relativo): dentro de 1e-6. Mantido. |
| 3 | Estados da matriz de transição | 8 ratings fixos (AAA…CCC, D) | `RATINGS` fixo no módulo | 10 graus por EDF + D | convenção | `literatura.estados()` troca `RATINGS` só durante a chamada. Sugestão ao curso: receber os estados como argumento. Sem copiar código. |
| 3 | Estado após a última observação (censura) | não se aplica | o último estado persiste até o fim da janela (`rating_na_data`); sem estado "saiu" | idem (28 de 257 companhias saem do painel antes de 2026-T3; 64 têm buracos) | convenção | Mantido. Efeito: puxa a diagonal para cima e atenua migrações. Registrado como limitação na análise; tratar censura exigiria mudar o curso. |
| 8 | AUC com uma só classe | não se aplica | `ValueError` | `NaN` (`matrizes.auc`) | convenção | Mantido: as matrizes por escore têm células com um só tipo. AUC igual ao curso quando há as duas classes (diferença 0). |
| 8 | Intervalo de Wilson | não se aplica | não existe | `matrizes.wilson`, z = 1,959964 | convenção | Conferido contra `scipy.stats.binomtest(...).proportion_ci(method='wilson')`: diferença máxima 3e-9 (z do scipy = 1,95996398). |
| 1 | Logit com erro-padrão agrupado | não se aplica | statsmodels, correção G/(G−1)·(N−1)/(N−k) | `edf.logit`, mesma correção | — (sem divergência) | Diferença: 1e-16 nos coeficientes, 1e-12 relativo nos erros-padrão. Registrado para constar. |
