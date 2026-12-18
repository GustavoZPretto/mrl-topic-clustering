# Dados

Os conjuntos de dados não são redistribuídos neste repositório. Baixe cada um da fonte original e organize assim
(ou aponte outro diretório com a variável de ambiente `MRL_DATA_ROOT`):

```
dados/
├── recognasumm/train.jsonl
├── HateBR/dataset/HateBR.csv
├── reddit-br-toxicity-dataset/dataset/toxicity_br_labeled_data.csv
├── OffComBR/OffComBR2.arff
├── OffComBR/OffComBR3.arff
├── multi-eurlex-pt/multieurlex_pt_dev.jsonl      (gerado por pipeline/data/prepare_multilabel_datasets.py)
└── reuters21578/reuters21578_modapte.jsonl       (gerado por pipeline/data/prepare_multilabel_datasets.py)
```

Fontes e licenças: consulte a seção "Dados" do [README principal](../README.md).
