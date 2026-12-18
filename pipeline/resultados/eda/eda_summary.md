# EDA dos datasets (gerado por `pipeline/eda.py`)

## Tamanho dos documentos (campo de texto efetivamente usado)

Tokens = tokenizador do Qwen3-Embedding (sem truncar); `>512 tok` = % de documentos que os embedders truncam (max_length=512).

| Dataset               | Idioma | Docs  | Chars média (dp)   | Chars mediana | Palavras média | Palavras mediana | Tokens média | Tokens mediana | Tokens p95 | Tokens máx | >512 tok (%) | Vocab. | Duplicatas |
| --------------------- | ------ | ----- | ------------------ | ------------- | -------------- | ---------------- | ------------ | -------------- | ---------- | ---------- | ------------ | ------ | ---------- |
| RecognaSumm (Sumario) | pt     | 81163 | 223.5 (58.1)       | 218           | 35.9           | 35               | 64.5         | 63             | 95         | 226        | 0.0          | 67458  | 1503       |
| HateBR                | pt     | 7000  | 82.0 (85.0)        | 55            | 13.9           | 9                | 26.1         | 18             | 72         | 358        | 0.0          | 11777  | 0          |
| Reddit-BR             | pt     | 2500  | 156.1 (257.0)      | 79            | 27.3           | 14               | 45.8         | 24             | 151        | 1 664      | 0.4          | 11262  | 0          |
| OffComBR-2            | pt     | 1250  | 72.6 (61.8)        | 58            | 13.0           | 11               | 21.8         | 18             | 56         | 137        | 0.0          | 4122   | 7          |
| OffComBR-3            | pt     | 1033  | 75.2 (65.0)        | 59            | 13.5           | 11               | 22.3         | 18             | 58         | 137        | 0.0          | 3646   | 4          |
| MultiEURLEX-pt        | pt     | 5000  | 8 836.1 (20 826.8) | 2 874         | 1 395.2        | 470              | 2 648.6      | 957            | 10 452     | 91 837     | 93.2         | 47151  | 0          |
| Reuters-21578         | en     | 10788 | 765.1 (828.1)      | 496           | 127.8          | 84               | 199.8        | 145            | 577        | 6 068      | 6.2          | 30952  | 136        |
| RecognaSumm (Noticia) | pt     | 81163 | 2 693.2 (2 728.6)  | 1 861         | 439.0          | 302              | 760.8        | 524            | 2 223      | 13 853     | 51.0         | 251410 | 1652       |

## Rótulos (rótulo único usado na homogeneidade)

| Dataset               | Campo         | Nº classes | Classe majoritária | % majoritária | Razão max/min | Entropia norm. | Multi-label | Rótulos/doc (média) | % docs multi-rótulo |
| --------------------- | ------------- | ---------- | ------------------ | ------------- | ------------- | -------------- | ----------- | ------------------- | ------------------- |
| RecognaSumm (Sumario) | Categoria     | 24         | Política           | 21.5          | 335.1         | 0.68           | não         | -                   | -                   |
| HateBR                | label_final   | 2          | ódio               | 50.0          | 1.0           | 1.00           | não         | -                   | -                   |
| Reddit-BR             | is_toxic      | 3          | ok                 | 85.2          | 21.5          | 0.46           | não         | -                   | -                   |
| OffComBR-2            | class         | 2          | no                 | 66.5          | 2.0           | 0.92           | não         | -                   | -                   |
| OffComBR-3            | class         | 2          | no                 | 80.4          | 4.1           | 0.71           | não         | -                   | -                   |
| MultiEURLEX-pt        | primary_label | 17         | 20 TRADE           | 53.8          | 2 690.0       | 0.49           | sim         | 3.66                | 98.9                |
| Reuters-21578         | primary_label | 66         | earn               | 36.7          | 3 964.0       | 0.56           | sim         | 1.24                | 15.1                |
| RecognaSumm (Noticia) | Categoria     | 24         | Política           | 21.5          | 335.1         | 0.68           | não         | -                   | -                   |

## Representatividade da amostra do experimento (300 docs x 10 seeds, estratificada)

| Dataset               | Amostra (% do dataset) | Docs distintos nas 10 seeds | Chars média amostra | Dif. vs. dataset completo (%) |
| --------------------- | ---------------------- | --------------------------- | ------------------- | ----------------------------- |
| RecognaSumm (Sumario) | 300 (0.37%)            | 2945                        | 222.3 ± 3.1         | -0.5                          |
| HateBR                | 300 (4.29%)            | 2488                        | 81.4 ± 5.1          | -0.7                          |
| Reddit-BR             | 300 (12.00%)           | 1808                        | 163.9 ± 12.8        | 5.0                           |
| OffComBR-2            | 300 (24.00%)           | 1171                        | 72.5 ± 3.9          | -0.1                          |
| OffComBR-3            | 300 (29.04%)           | 991                         | 74.8 ± 3.2          | -0.5                          |
| MultiEURLEX-pt        | 300 (6.00%)            | 2331                        | 9 307.3 ± 1 039.5   | 5.3                           |
| Reuters-21578         | 300 (2.78%)            | 2647                        | 737.7 ± 39.1        | -3.6                          |
