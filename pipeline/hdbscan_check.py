"""HDBSCAN on the raw (non-reduced) embeddings: share of documents labelled as noise.

Supports the Methodology statement on why density-based clustering was dropped. Reads only the embedding cache
(Qwen3-Embedding-0.6B, native dimension, 7 datasets x 3 seeds) and writes `resultados/hdbscan_check.csv`.
Run from `pipeline/` with the `tcc` env.
"""

from __future__ import annotations

import hdbscan
import numpy as np
import pandas as pd

from analysis.multiscale import load_embeddings_for_corpus
from compare_baselines import DATASET_ORDER
from precision_experiment import RESULTS_ROOT, _load_sample

MODEL, NATIVE = "Qwen/Qwen3-Embedding-0.6B", 1024


def main() -> None:
    rows = []
    for ds in DATASET_ORDER:
        for seed in (11, 23, 42):
            corpus, _ = _load_sample(ds, 300, seed, "stratified")
            emb = np.asarray(load_embeddings_for_corpus(RESULTS_ROOT, corpus, NATIVE, MODEL), dtype=float)
            emb /= np.linalg.norm(emb, axis=1, keepdims=True)
            for mcs in (5, 10, 15):
                for selection in ("eom", "leaf"):
                    labels = hdbscan.HDBSCAN(min_cluster_size=mcs, cluster_selection_method=selection).fit_predict(emb)
                    rows.append({"dataset": ds, "seed": seed, "min_cluster_size": mcs, "selection": selection,
                                 "noise_share": float(np.mean(labels == -1)), "n_clusters": int(labels.max() + 1)})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_ROOT / "hdbscan_check.csv", index=False)
    print(out.groupby("min_cluster_size").noise_share.describe().round(2))
    print("min noise share over all runs:", round(out.noise_share.min(), 2))


if __name__ == "__main__":
    main()
