"""Stability of the silhouette-chosen k across samples.

The experiments fix k per (model, dataset) from a single reference sample (seed 999). Here the same
k-search (KMeans k=2..30, silhouette cosine, native dimension) is repeated on each of the 10
experimental samples, using only cached embeddings, to see how often it lands on the reference k.

    python k_stability.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from analysis.multiscale import load_embeddings_for_corpus
from compare_baselines import MODELS, RES
from core.clustering import HierarchicalTopicClusterer
from precision_experiment import (
    DEFAULT_SEEDS,
    K_SEARCH_SEED,
    KMEANS_N_INIT,
    KMEANS_RANDOM_STATE,
    RESULTS_ROOT,
    _load_sample,
)

OUT = RES / "k_stability"
DATASETS = ["recognasumm_train", "hatebr", "reddit_toxicity", "offcombr2", "offcombr3", "multieurlex_pt", "reuters21578"]
MAX_DOCS = 300
K_MIN, K_MAX = 2, 30


def model_ids() -> dict[str, tuple[str, int]]:
    """Model label -> (HF model name, native dim), read from the result configs."""
    out = {}
    for label, (_, folders, native) in MODELS.items():
        cfg = json.loads((RES / folders[0] / "precision_experiment_config.json").read_text())
        out[label] = (cfg["model_name"], native)
    return out


def search(label: str, model_name: str, native: int, dataset: str, seed: int) -> list[dict]:
    corpus, _ = _load_sample(dataset, MAX_DOCS, seed, "stratified")
    emb = load_embeddings_for_corpus(RESULTS_ROOT, corpus, native, model_name)
    if emb is None:
        return [{"model": label, "dataset": dataset, "seed": seed, "k": np.nan, "silhouette": np.nan, "missing": True}]
    with threadpool_limits(1):
        _, diag = HierarchicalTopicClusterer(algorithm="kmeans").find_best_kmeans_k(
            emb[:, :native], k_min=K_MIN, k_max=K_MAX, random_state=KMEANS_RANDOM_STATE, n_init=KMEANS_N_INIT
        )
    return [{"model": label, "dataset": dataset, "seed": seed, "k": d["k"], "silhouette": d["silhouette"], "missing": False}
            for d in diag]


def summarize(curves: pd.DataFrame) -> pd.DataFrame:
    best = curves.loc[curves.groupby(["model", "dataset", "seed"]).silhouette.idxmax()]
    rows = []
    for (model, dataset), g in best.groupby(["model", "dataset"]):
        ref = g[g.seed == K_SEARCH_SEED]
        exp = g[g.seed != K_SEARCH_SEED]
        if ref.empty or exp.empty:
            continue
        k_ref = int(ref.k.iloc[0])
        ks = exp.k.astype(int)
        # Silhouette lost per sample by using k_ref instead of that sample's own best k.
        curve = curves[(curves.model == model) & (curves.dataset == dataset) & (curves.seed != K_SEARCH_SEED)]
        at_ref = curve[curve.k == k_ref].set_index("seed").silhouette
        gap = (exp.set_index("seed").silhouette - at_ref).dropna()
        rows.append({
            "model": model, "dataset": dataset, "k_ref": k_ref, "k_mode": int(ks.mode().iloc[0]),
            "same_as_ref": int((ks == k_ref).sum()), "within_1_of_ref": int(((ks - k_ref).abs() <= 1).sum()),
            "n_samples": len(ks), "k_min": int(ks.min()), "k_max": int(ks.max()),
            "k_values": ",".join(map(str, sorted(ks))), "at_k_max_cap": int((ks == K_MAX).sum()),
            "silhouette_gap_median": round(float(gap.median()), 4), "silhouette_gap_max": round(float(gap.max()), 4),
        })
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ids = model_ids()
    tasks = [(label, *ids[label], ds, seed) for label in ids for ds in DATASETS for seed in [K_SEARCH_SEED, *DEFAULT_SEEDS]]
    print(f"[k-stability] {len(tasks)} k-searches")
    results = Parallel(n_jobs=6, verbose=5)(delayed(search)(*t) for t in tasks)
    curves = pd.DataFrame([row for res in results for row in res])
    missing = curves[curves.missing][["model", "dataset", "seed"]]
    if not missing.empty:
        print("[k-stability] missing cache:\n", missing.to_string(index=False))
    curves = curves[~curves.missing].drop(columns="missing")
    curves.to_csv(OUT / "k_search_curves_all_seeds.csv", index=False)
    summary = summarize(curves)
    summary.to_csv(OUT / "k_stability_summary.csv", index=False)
    print(f"[k-stability] same k as reference: {summary.same_as_ref.sum()}/{summary.n_samples.sum()} samples | "
          f"within +-1: {summary.within_1_of_ref.sum()}/{summary.n_samples.sum()}")
    print(f"[k-stability] done -> {OUT}")


if __name__ == "__main__":
    main()
