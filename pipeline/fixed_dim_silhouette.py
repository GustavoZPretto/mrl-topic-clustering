"""Silhouette measured in the native space vs. a fixed 64D space, for every model.

Rebuilds the clustering of each (model, dataset, seed, precision) of the main runs (truncate and
renormalize, same k and KMeans settings) from the embedding cache, and measures the silhouette both
in the clustering space and in the fixed 64D prefix. Cosine silhouette does not depend on vector
norms, so only the labels depend on the renormalization.

    python fixed_dim_silhouette.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

from analysis.multiscale import load_embeddings_for_corpus
from compare_baselines import MODELS, RES, bh_adjust
from precision_experiment import KMEANS_N_INIT, KMEANS_RANDOM_STATE, RESULTS_ROOT, _load_sample

OUT = RES / "fixed_dim_silhouette"
FIXED_DIM = 64


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def one_sample(label: str, cfg: dict, native: int, dataset: str, seed: int) -> list[dict]:
    corpus, _ = _load_sample(dataset, cfg["max_docs"], seed, cfg["sampling"])
    full = load_embeddings_for_corpus(RESULTS_ROOT, corpus, native, cfg["model_name"])
    if full is None:
        raise RuntimeError(f"cache miss: {label}/{dataset}/{seed}")
    fixed = unit(full[:, :FIXED_DIM])
    k = cfg["k_by_dataset"][dataset]
    rows = []
    with threadpool_limits(1):
        for precision in cfg["precisions"]:
            emb = unit(full[:, :precision])
            labels = KMeans(n_clusters=k, n_init=KMEANS_N_INIT, random_state=KMEANS_RANDOM_STATE).fit_predict(emb)
            rows.append({
                "model": label, "dataset": dataset, "seed": seed, "precision": precision, "k": k,
                "silhouette_native": float(silhouette_score(emb, labels, metric="cosine")),
                "silhouette_fixed64": float(silhouette_score(fixed, labels, metric="cosine")),
            })
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for label, (_, folders, native) in MODELS.items():
        cfg = json.loads((RES / folders[0] / "precision_experiment_config.json").read_text())
        tasks += [(label, cfg, native, ds, seed) for ds in cfg["datasets"] for seed in cfg["seeds"]]
    print(f"[fixed-dim] {len(tasks)} samples")
    # n_jobs=6 next to the experiment chains exhausted the 30 GB of RAM on 2026-10-26.
    results = Parallel(n_jobs=2, verbose=5)(delayed(one_sample)(*t) for t in tasks)
    raw = pd.DataFrame([r for res in results for r in res])
    raw.to_csv(OUT / "fixed_dim_silhouette_raw.csv", index=False)

    rows = []
    for (model, dataset), g in raw.groupby(["model", "dataset"]):
        for space in ("silhouette_native", "silhouette_fixed64"):
            rho, p = spearmanr(g.precision, g[space])
            rows.append({"model": model, "dataset": dataset, "space": space, "rho": rho, "p_value": p})
    corr = pd.DataFrame(rows)
    corr["p_bh"] = corr.groupby("space").p_value.transform(lambda s: bh_adjust(s.to_numpy()))
    corr.to_csv(OUT / "fixed_dim_silhouette_correlations.csv", index=False)
    wide = corr.pivot_table(index=["model", "dataset"], columns="space", values=["rho", "p_bh"])
    print(wide.round(3).to_string())
    print(f"[fixed-dim] done -> {OUT}")


if __name__ == "__main__":
    main()
