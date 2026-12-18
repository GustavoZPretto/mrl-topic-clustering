"""Local dataset loaders for the MRL Topic Explorer.

Each loader returns (texts, categories) where *texts* is a list of strings and
*categories* is a list of category labels (str) or None per document.

Supported datasets (stored in `dados/` at the repository root, or in the folder given by the MRL_DATA_ROOT
environment variable; see the README for how to download each one):
  - recognasumm   : Brazilian news, JSONL, multiple text fields, rich Categoria
  - hatebr        : Instagram hate-speech comments, CSV, binary + account label
  - reddit-br     : Reddit toxicity, CSV, binary label
  - offcombr2 / 3 : Offensive comments, ARFF, binary label
  - multieurlex_pt: EU legislation (pt), JSONL, multi-label (see data/prepare_multilabel_datasets.py)
  - reuters21578  : Reuters newswire (en), JSONL, multi-label (see data/prepare_multilabel_datasets.py)
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Root of the local data folder: `dados/` at the repository root unless MRL_DATA_ROOT is set.
_TCC_ROOT = Path(os.environ.get('MRL_DATA_ROOT', Path(__file__).resolve().parent.parent.parent / 'dados'))


@dataclass
class DatasetInfo:
    key: str
    label: str              # Display name for the UI
    description: str
    path: Path
    total_records: int
    text_options: list[str]  # Available text fields, first is default
    category_options: list[str]  # Available category fields, first is default
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Dataset catalogue
# ---------------------------------------------------------------------------

DATASETS: dict[str, DatasetInfo] = {
    'recognasumm_train': DatasetInfo(
        key='recognasumm_train',
        label='RecognaSumm — train (81 K)',
        description=(
            'Brazilian news articles with titles, full text, and summaries. '
            'Rich topic diversity across ~10 editorial categories (Política, '
            'Internacional, Saúde, Economia, …). '
            'Best dataset for evaluating topic separation.'
        ),
        path=_TCC_ROOT / 'recognasumm' / 'train.jsonl',
        total_records=81163,
        text_options=['Noticia', 'Sumario', 'Titulo'],
        category_options=['Categoria'],
    ),
    'recognasumm_test': DatasetInfo(
        key='recognasumm_test',
        label='RecognaSumm — test (27 K)',
        description='Same structure as train split, held-out set.',
        path=_TCC_ROOT / 'recognasumm' / 'test.jsonl',
        total_records=27055,
        text_options=['Noticia', 'Sumario', 'Titulo'],
        category_options=['Categoria'],
    ),
    'hatebr': DatasetInfo(
        key='hatebr',
        label='HateBR (7 K)',
        description=(
            'Instagram comments labelled for hate speech (7 000 records, '
            'balanced 50 / 50). Two useful category axes: binary hate label or '
            'the political account being targeted (Carla Zambelli, Bolsonaro, …). '
            'Interesting for testing whether MRL separates hate vs. non-hate '
            'or topic clusters around political figures.'
        ),
        path=_TCC_ROOT / 'HateBR' / 'dataset' / 'HateBR.csv',
        total_records=7000,
        text_options=['comentario'],
        category_options=['label_final', 'account_post'],
        extra={'label_map': {'0': 'não-ódio', '1': 'ódio'}},
    ),
    'reddit_toxicity': DatasetInfo(
        key='reddit_toxicity',
        label='Reddit BR Toxicity (2.5 K)',
        description=(
            'Reddit comments in Brazilian Portuguese labelled for toxicity. '
            '2 500 records; is_toxic: 0=ok, 1=tóxico, -1=incerto. '
            'Useful for short-text clustering experiments.'
        ),
        path=_TCC_ROOT / 'reddit-br-toxicity-dataset' / 'dataset' / 'toxicity_br_labeled_data.csv',
        total_records=2500,
        text_options=['body'],
        category_options=['is_toxic'],
        extra={'label_map': {'0': 'ok', '1': 'tóxico', '-1': 'incerto'}},
    ),
    'offcombr2': DatasetInfo(
        key='offcombr2',
        label='OffComBR-2 (1 250)',
        description=(
            'Offensive comment detection dataset in Brazilian Portuguese. '
            '1 250 records; binary label (yes/no offensive).'
        ),
        path=_TCC_ROOT / 'OffComBR' / 'OffComBR2.arff',
        total_records=1250,
        text_options=['document'],
        category_options=['class'],
    ),
    'offcombr3': DatasetInfo(
        key='offcombr3',
        label='OffComBR-3 (1 033)',
        description=(
            'Second version of the OffComBR dataset with a slightly different '
            'annotation scheme. 1 033 records; binary label (yes/no offensive).'
        ),
        path=_TCC_ROOT / 'OffComBR' / 'OffComBR3.arff',
        total_records=1033,
        text_options=['document'],
        category_options=['class'],
    ),
    'multieurlex_pt': DatasetInfo(
        key='multieurlex_pt',
        label='MultiEURLEX-pt (5 K)',
        description=(
            'EU legislation in Portuguese (MultiEURLEX, dev split), multi-label over the '
            '21 EuroVoc level-1 domains (~3.7 labels/doc). Long documents (median ~2.9 K chars). '
            '`primary_label` is the document label that is most frequent corpus-wide.'
        ),
        path=_TCC_ROOT / 'multi-eurlex-pt' / 'multieurlex_pt_dev.jsonl',
        total_records=5000,
        text_options=['text'],
        category_options=['primary_label'],
        extra={'language': 'pt', 'multi_label_field': 'labels'},
    ),
    'reuters21578': DatasetInfo(
        key='reuters21578',
        label='Reuters-21578 (10.8 K)',
        description=(
            'Classic English newswire corpus (ModApte, NLTK), multi-label over 90 topics '
            '(~1.2 labels/doc). `primary_label` is the document label that is most frequent corpus-wide.'
        ),
        path=_TCC_ROOT / 'reuters21578' / 'reuters21578_modapte.jsonl',
        total_records=10788,
        text_options=['text'],
        category_options=['primary_label'],
        extra={'language': 'en', 'multi_label_field': 'labels'},
    ),
}


def dataset_language(key: str) -> str:
    """Language of a catalogued dataset ('pt' unless the entry says otherwise)."""
    return DATASETS[key].extra.get('language', 'pt')


# ---------------------------------------------------------------------------
# Individual loaders
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path, text_field: str, category_field: str | None) -> tuple[list[str], list[str | None]]:
    texts: list[str] = []
    categories: list[str | None] = []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            text = str(record.get(text_field, '')).strip()
            if not text:
                continue
            texts.append(text)
            cat = record.get(category_field) if category_field else None
            categories.append(str(cat).strip() if cat is not None else None)
    return texts, categories


def _load_csv(
    path: Path,
    text_field: str,
    category_field: str | None,
    label_map: dict[str, str] | None = None,
) -> tuple[list[str], list[str | None]]:
    texts: list[str] = []
    categories: list[str | None] = []
    with open(path, encoding='utf-8', newline='') as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            text = str(row.get(text_field, '')).strip()
            if not text:
                continue
            texts.append(text)
            if category_field:
                raw = str(row.get(category_field, '')).strip()
                cat = (label_map or {}).get(raw, raw) if raw else None
                categories.append(cat)
            else:
                categories.append(None)
    return texts, categories


def _load_arff(path: Path, label_map: dict[str, str] | None = None) -> tuple[list[str], list[str | None]]:
    """Parse a minimal ARFF with exactly two attributes: @@class and document."""
    texts: list[str] = []
    categories: list[str | None] = []
    in_data = False
    with open(path, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            stripped = line.strip()
            if stripped.lower() == '@data':
                in_data = True
                continue
            if not in_data or not stripped or stripped.startswith('%'):
                continue
            # Format: class,'text' — class is first, document second
            # The document may be a quoted string.
            m = re.match(r'^(\S+?),(.+)$', stripped)
            if not m:
                continue
            cls_raw = m.group(1).strip()
            doc_raw = m.group(2).strip()
            # Strip surrounding quotes
            if len(doc_raw) >= 2 and doc_raw[0] in ("'", '"') and doc_raw[-1] == doc_raw[0]:
                doc_raw = doc_raw[1:-1]
            # Unescape doubled quotes
            doc_raw = doc_raw.replace("''", "'").replace('""', '"')
            if not doc_raw:
                continue
            texts.append(doc_raw)
            cat = (label_map or {}).get(cls_raw, cls_raw)
            categories.append(cat)
    return texts, categories


def load_dataset(
    key: str,
    text_field: str | None = None,
    category_field: str | None = None,
) -> tuple[list[str], list[str | None]]:
    """Load a full dataset by key.

    Args:
        key: One of the keys in DATASETS.
        text_field: Override the default text field for this dataset.
        category_field: Override the default category field.

    Returns:
        (texts, categories) — parallel lists of the same length.
    """
    info = DATASETS[key]
    tf = text_field or info.text_options[0]
    cf = category_field or (info.category_options[0] if info.category_options else None)
    label_map = info.extra.get('label_map')

    suffix = info.path.suffix.lower()
    if suffix == '.jsonl':
        return _load_jsonl(info.path, tf, cf)
    if suffix == '.csv':
        return _load_csv(info.path, tf, cf, label_map)
    if suffix == '.arff':
        return _load_arff(info.path, label_map)
    raise ValueError(f'Unsupported file format: {suffix}')


# ---------------------------------------------------------------------------
# Sampling utilities
# ---------------------------------------------------------------------------

def shuffle_corpus(
    corpus: list[str],
    categories: list[str | None],
    seed: int = 42,
) -> tuple[list[str], list[str | None]]:
    """Randomly shuffle corpus and categories in lockstep."""
    combined = list(zip(corpus, categories))
    random.Random(seed).shuffle(combined)
    texts, cats = zip(*combined) if combined else ([], [])
    return list(texts), list(cats)


def stratified_sample(
    corpus: list[str],
    categories: list[str | None],
    n: int,
    seed: int = 42,
) -> tuple[list[str], list[str | None]]:
    """Sample *n* documents while preserving category proportions.

    Documents without a category (None) are treated as a single 'uncategorised'
    group. If a category has fewer documents than its proportional share, all of
    them are included and the surplus quota is redistributed to other categories.
    The final order of the returned corpus is shuffled.
    """
    if n >= len(corpus):
        return shuffle_corpus(corpus, categories, seed)

    rng = random.Random(seed)

    # Group indices by category
    groups: dict[str | None, list[int]] = {}
    for idx, cat in enumerate(categories):
        groups.setdefault(cat, []).append(idx)

    # Shuffle within each group
    for idxs in groups.values():
        rng.shuffle(idxs)

    total = len(corpus)
    selected: list[int] = []
    leftover_quota = 0
    groups_sorted = sorted(groups.keys(), key=lambda k: (k is None, str(k or '')))

    # First pass: allocate proportional quota
    quotas: dict[str | None, int] = {}
    for cat in groups_sorted:
        group_size = len(groups[cat])
        quota = round(n * group_size / total)
        quota = min(quota, group_size)
        quotas[cat] = quota

    # Adjust total to exactly n (rounding errors)
    allocated = sum(quotas.values())
    diff = n - allocated
    if diff != 0:
        # Add/remove from the largest group(s)
        for cat in sorted(groups_sorted, key=lambda k: -len(groups[k])):
            if diff == 0:
                break
            step = 1 if diff > 0 else -1
            new_q = quotas[cat] + step
            if 0 <= new_q <= len(groups[cat]):
                quotas[cat] = new_q
                diff -= step

    # Second pass: collect indices
    for cat in groups_sorted:
        selected.extend(groups[cat][: quotas[cat]])

    rng.shuffle(selected)
    sampled_texts = [corpus[i] for i in selected]
    sampled_cats = [categories[i] for i in selected]
    return sampled_texts, sampled_cats
