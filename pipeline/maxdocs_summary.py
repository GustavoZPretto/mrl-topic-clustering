"""Sample-size sensitivity: precision effect with 300 vs. 1000 documents per sample.

Writes `resultados/maxdocs_summary.csv` (Spearman rho and mean metric at 16D, 128D and native dimension, per model,
dataset and sample size) for every model that has a `precision_experiment_maxdocs1000_<slug>` folder.

    python maxdocs_summary.py
"""

import pandas as pd
from scipy.stats import spearmanr

from compare_baselines import MODELS, RES, SLUGS, load_all

METRICS = ["homogeneity", "coherence_c_npmi", "silhouette"]


def main() -> None:
    raw = load_all()
    frames = []
    for label in MODELS:
        path = RES / f"precision_experiment_maxdocs1000_{SLUGS[label]}" / "precision_experiment_raw_runs.csv"
        if path.exists():
            frames.append(pd.read_csv(path).assign(model=label, n=1000))
    big = pd.concat(frames)
    both = pd.concat([raw[raw.model.isin(big.model.unique())].assign(n=300), big])

    rows = []
    for (model, ds, n), g in both.groupby(["model", "dataset", "n"]):
        row = {"model": model, "dataset": ds, "n": n, "k": int(g.k.iloc[0])}
        for m in METRICS:
            if g[m].nunique() > 1:
                res = spearmanr(g.precision, g[m])
                row[f"rho_{m}"], row[f"p_{m}"] = res.statistic, res.pvalue
            else:
                row[f"rho_{m}"], row[f"p_{m}"] = float("nan"), float("nan")
            means = g.groupby("precision")[m].mean()
            row[f"{m}_16"], row[f"{m}_128"], row[f"{m}_nat"] = means.iloc[0], means.get(128), means.iloc[-1]
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "maxdocs_summary.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["model", "dataset", "n", "k", "rho_homogeneity", "homogeneity_16", "homogeneity_128", "homogeneity_nat",
            "rho_coherence_c_npmi", "rho_silhouette"]
    print(out[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
