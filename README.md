# mrl-topic-clustering

Código e resultados do trabalho de conclusão de curso **"Efeito da dimensão de embeddings Matryoshka na qualidade de
tópicos obtidos por agrupamento"** (Ciência da Computação, UFRGS), de Gustavo Zen Pretto, orientado pela
Profa. Luciana Bencke.

## O que o estudo avalia

Embeddings Matryoshka (MRL) concentram a informação nas primeiras dimensões do vetor, o que permite truncá-los.
O estudo mede como esse truncamento afeta a qualidade dos tópicos obtidos por agrupamento plano (k-means) de textos
em português. Foram usados 15 modelos de embedding (7 com treino MRL e 8 sem), 7 conjuntos de dados, 11 a 15
dimensões de truncamento por modelo (de 16 até a dimensão nativa) e 10 sementes, com amostras de 300 documentos
(1000 em uma verificação de robustez). Cada vetor truncado é renormalizado.
As métricas são silhueta, homogeneidade, completude, V-measure, informação mútua normalizada, coerência (C_NPMI) e
diversidade de tópicos. A comparação entre modelos MRL e não MRL usa 4 pares da mesma família.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `pipeline/precision_experiment.py` | Experimento principal: amostragem, embeddings (com cache), truncamento e renormalização, k-means, métricas e testes estatísticos |
| `pipeline/core/` | Registro e carregamento dos modelos, avaliador de métricas, rotulagem por palavras-chave, agrupamento |
| `pipeline/data/` | Catálogo e leitores dos conjuntos de dados; script que gera MultiEURLEX-pt e Reuters-21578 |
| `pipeline/compare_baselines.py` | Comparação MRL × não MRL (pares), tabelas de retenção e de k fixo. `MODELS`, `PAIRS`, `SLUGS` e `ORIGINAL` definem quais pastas de resultado entram |
| `pipeline/precision_stats_corrected.py` | Correção de Benjamini-Hochberg sobre os testes de Wilcoxon |
| `pipeline/fixed_dim_silhouette.py`, `k_stability.py`, `qualitative_clusters.py`, `maxdocs_summary.py`, `silhouette_diagnostics.py`, `eurlex_inicio.py`, `hdbscan_check.py`, `extra_gold_metrics.py` | Análises complementares e verificações de robustez |
| `pipeline/figures_tcc.py` | Gera todas as figuras e tabelas da monografia em `pipeline/resultados/tcc/` |
| `pipeline/run_newds_baselines.sh` | Registro dos lotes de execução usados (ver "Reprodução") |
| `pipeline/resultados/` | Resultados agregados (CSV e JSON) de todas as execuções |
| `dados/` | Local onde os conjuntos de dados devem ser colocados (não incluídos) |

## Instalação

Python 3.12. Instale o PyTorch adequado ao hardware (CPU, CUDA ou ROCm; os experimentos usaram torch 2.12.1 com ROCm
7.2 em uma AMD RX 6750 XT) e depois as demais dependências:

```bash
pip install -r requirements.txt
```

Os modelos são baixados do Hugging Face na primeira execução. Os identificadores estão no apêndice E da monografia e
em `pipeline/core/embedding_models.py`.

## Dados

Os conjuntos não são redistribuídos. Baixe-os das fontes originais e respeite as licenças de cada um. O layout
esperado está em [dados/README.md](dados/README.md).

| Conjunto | Fonte |
|---|---|
| HateBR | https://github.com/franciellevargas/HateBR (CC BY-NC 4.0) |
| OffComBR | https://github.com/rogersdepelle/OffComBR |
| Reddit-BR toxicity | https://github.com/luizhenriqueds/reddit-br-toxicity-dataset (MIT) |
| RecognaSumm | https://huggingface.co/datasets/recogna-nlp/recognasumm (MIT) |
| MultiEURLEX (português) | https://huggingface.co/datasets/coastalcph/multi_eurlex |
| Reuters-21578 (ModApte) | Corpus `reuters` do NLTK |

MultiEURLEX-pt e Reuters-21578 são gerados por `python pipeline/data/prepare_multilabel_datasets.py`.

## Uso

Os scripts devem ser executados a partir de `pipeline/`.

```bash
cd pipeline

# Experimento com um modelo (resultados em resultados/<output-dir>)
python precision_experiment.py --model-name Qwen/Qwen3-Embedding-0.6B --renormalize \
    --max-embedding-dim 1024 --output-dir resultados/precision_experiment_renorm_qwen0_6b

# Análises sobre os resultados já incluídos (não exigem GPU nem os dados brutos)
python compare_baselines.py
python precision_stats_corrected.py
python maxdocs_summary.py

# Figuras e tabelas da monografia (saída em resultados/tcc/{figuras,tabelas,latex})
python figures_tcc.py
```

## Resultados incluídos

`pipeline/resultados/` contém os CSV e JSON de cada execução (`precision_experiment_<prefixo>_<modelo>/`), as
comparações (`baseline_comparison*/`) e as análises complementares. As tabelas e figuras geradas por `figures_tcc.py`
a partir deles são idênticas às da monografia.

Não estão incluídos o cache de embeddings (cerca de 1,2 GB, arquivos `embeddings_*.pkl`) nem os logs de execução. Para
refazer um experimento do zero é preciso baixar os dados e recalcular os embeddings, o que leva de minutos a horas por
modelo em GPU. As amostragens usam sementes fixas.

## Reprodução

`pipeline/run_newds_baselines.sh` documenta os lotes de execução (`gpu`, `renorm`, `maxdocs`, `noticia`, `instr` e
outros), com `PY=/caminho/do/python ./run_newds_baselines.sh <modo>`. Ele é o registro das execuções feitas ao longo
do trabalho, e não um único comando que refaz todos os resultados: algumas pastas `renorm_*` vieram de outros lotes,
com as opções de `precision_experiment.py` descritas em `config.json` dentro de cada pasta de resultado.

## Licença

O código é distribuído sob a licença MIT (ver [LICENSE](LICENSE)). Os conjuntos de dados e os modelos mantêm as
licenças originais.
