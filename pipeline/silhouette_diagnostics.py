"""Why do raw Qwen3 LLM embeddings get a 4-5x higher cosine silhouette than embedding models?

For cached full-dimension embeddings, compares silhouette before/after removing the shared mean
direction and per-dimension scale, the energy share of the top-3 dimensions, and how strongly the
KMeans partition tracks text length. Writes `resultados/baseline_comparison/silhouette_diagnostics.csv`.

    python silhouette_diagnostics.py
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import homogeneity_score, silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis.multiscale import embeddings_cache_file  # noqa: E402
from precision_experiment import KMEANS_N_INIT, KMEANS_RANDOM_STATE, RESULTS_ROOT, _load_sample  # noqa: E402

MODELS = {
    "Qwen3-Emb-0.6B": ("Qwen/Qwen3-Embedding-0.6B", 1024),
    "Qwen3-0.6B (raw)": ("Qwen/Qwen3-0.6B", 1024),
    "Qwen3-Emb-4B": ("Qwen/Qwen3-Embedding-4B", 2560),
    "Qwen3-4B (raw)": ("Qwen/Qwen3-4B", 2560),
    "bge-m3": ("BAAI/bge-m3", 1024),
    "multilingual-e5-large": ("intfloat/multilingual-e5-large", 1024),
    "nomic-v1": ("nomic-ai/nomic-embed-text-v1", 768),
    "nomic-v1.5": ("nomic-ai/nomic-embed-text-v1.5", 768),
}
DATASETS = ["recognasumm_train", "hatebr", "offcombr2", "reuters21578", "multieurlex_pt"]
SEEDS = [11, 23, 42]
KS = [2, 5]


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def silhouette_of(x: np.ndarray, k: int) -> tuple[float, np.ndarray]:
    labels = KMeans(n_clusters=k, n_init=KMEANS_N_INIT, random_state=KMEANS_RANDOM_STATE).fit_predict(x)
    return float(silhouette_score(x, labels, metric="cosine")), labels


def main() -> None:
    rows = []
    for dataset in DATASETS:
        for seed in SEEDS:
            corpus, cats = _load_sample(dataset, 300, seed, "stratified")
            log_len = np.log1p([len(t) for t in corpus])
            for model, (name, dim) in MODELS.items():
                path = embeddings_cache_file(RESULTS_ROOT, corpus, dim, name)
                if not path.exists():
                    continue
                emb = unit(pickle.load(open(path, "rb")).astype(np.float64))
                centered = unit(emb - emb.mean(0))
                zscore = unit((emb - emb.mean(0)) / (emb.std(0) + 1e-12))
                energy = (emb ** 2).mean(0)
                top3_energy = float(np.sort(energy)[-3:].sum() / energy.sum())
                n = len(emb)
                mean_cos = float(((emb @ emb.T).sum() - n) / (n * (n - 1)))
                for k in KS:
                    sil, labels = silhouette_of(emb, k)
                    sil_c, _ = silhouette_of(centered, k)
                    sil_z, _ = silhouette_of(zscore, k)
                    valid = np.array([c is not None for c in cats])
                    rows.append(
                        {
                            "model": model, "dataset": dataset, "seed": seed, "k": k,
                            "silhouette": sil, "silhouette_centered": sil_c, "silhouette_zscore": sil_z,
                            "top3_dim_energy_share": top3_energy, "mean_pairwise_cosine": mean_cos,
                            "abs_corr_cluster_vs_loglen": float(abs(np.corrcoef(labels, log_len)[0, 1])) if k == 2 else np.nan,
                            "cluster_size_min_share": float(np.bincount(labels).min() / len(labels)),
                            "homogeneity": float(homogeneity_score(np.array(cats)[valid], labels[valid])),
                        }
                    )
    df = pd.DataFrame(rows)
    out = Path(__file__).resolve().parent / "resultados" / "baseline_comparison" / "silhouette_diagnostics.csv"
    df.to_csv(out, index=False)
    summary = df.groupby(["model", "k"]).mean(numeric_only=True).drop(columns="seed").round(3)
    pd.set_option("display.width", 250)
    print(summary.to_string())


if __name__ == "__main__":
    main()
