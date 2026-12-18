"""Qualitative view of the clusters: keywords, size, dominant gold category and a representative document.

Rebuilds the exact clustering of `precision_experiment.py` (same sample, k, KMeans settings and
keyword extraction) from the embedding cache, for a few configurations chosen to illustrate the
quantitative results. Output: `resultados/qualitative_clusters/qualitative_clusters.csv`.

    python qualitative_clusters.py
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from precision_experiment import (
    ANALYSIS_MAX_CHARS,
    KMEANS_N_INIT,
    KMEANS_RANDOM_STATE,
    NLTK_LANGUAGES,
    RESULTS_ROOT,
    _LazyEmbedder,
    _load_sample,
    _reduce_embeddings,
    get_embeddings_for_corpus,
)
from core.labeling import TopicNamer
from data.datasets import dataset_language

OUT = RESULTS_ROOT / "qualitative_clusters"
SEED = 11
TOP_WORDS = 8

# (model, native dim, dataset, k, precisions); k as used in the quantitative experiments.
CONFIGS = [
    ("Qwen/Qwen3-Embedding-0.6B", 1024, "recognasumm_train", 5, [16, 128, 1024]),
    ("Qwen/Qwen3-Embedding-0.6B", 1024, "hatebr", 2, [16, 1024]),
    ("Qwen/Qwen3-Embedding-0.6B", 1024, "reuters21578", 10, [32, 1024]),  # k=10 as in the fixed-k analysis
    ("nomic-ai/nomic-embed-text-v1.5", 768, "recognasumm_train", 5, [16, 768]),
]


def describe(model: str, native: int, dataset: str, k: int, precision: int, renormalize: bool) -> list[dict]:
    texts, categories = _load_sample(dataset, 300, SEED, "stratified")
    full = get_embeddings_for_corpus(texts, _LazyEmbedder(model), RESULTS_ROOT, native)
    emb = np.asarray(_reduce_embeddings(full, precision, "mrl"), dtype=np.float64)
    if renormalize:
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    labels = KMeans(n_clusters=k, n_init=KMEANS_N_INIT, random_state=KMEANS_RANDOM_STATE).fit_predict(emb)

    corpus = [t[:ANALYSIS_MAX_CHARS] for t in texts]
    namer = TopicNamer(num_palavras=TOP_WORDS, language=NLTK_LANGUAGES[dataset_language(dataset)])
    keywords = namer.extrair_palavras_chave(corpus, labels)

    rows = []
    for cluster in sorted(set(labels)):
        idx = np.where(labels == cluster)[0]
        centroid = emb[idx].mean(axis=0)
        closest = idx[np.argmax(emb[idx] @ centroid / np.linalg.norm(centroid))]
        cats = pd.Series([categories[i] for i in idx]).value_counts()
        rows.append({
            "model": model, "dataset": dataset, "seed": SEED, "precision": precision, "k": k,
            "cluster": int(cluster), "size": int(idx.size),
            "keywords": keywords.get(cluster, ""),
            "top_category": cats.index[0] if len(cats) else None,
            "top_category_share": round(float(cats.iloc[0] / idx.size), 3) if len(cats) else None,
            "categories": "; ".join(f"{c}={n}" for c, n in cats.head(4).items()),
            "representative_doc": " ".join(texts[closest].split())[:300],
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-renormalize", dest="renormalize", action="store_false",
                        help="Legacy: slice without renormalizing (see precision_experiment.py).")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [
        row
        for model, native, dataset, k, precisions in CONFIGS
        for precision in precisions
        for row in describe(model, native, dataset, k, precision, args.renormalize)
    ]
    name = "qualitative_clusters.csv" if args.renormalize else "qualitative_clusters_original.csv"
    pd.DataFrame(rows).to_csv(OUT / name, index=False)
    print(f"[qualitative] {len(rows)} clusters -> {OUT / name}")


if __name__ == "__main__":
    main()
