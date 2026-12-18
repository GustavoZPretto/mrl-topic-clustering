"""Precision-effect tests recomputed for every model, with multiple-comparison correction.

For each (model, dataset, metric): Spearman (precision x metric, all seed x precision points) and a
two-sided paired Wilcoxon between the smallest precision and the native dimension. P-values are
adjusted with Benjamini-Hochberg within each model (family = datasets x metrics of one test type)
and globally (family = every model, dataset and metric of one test type). Reads the raw CSVs only:

    python precision_stats_corrected.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from compare_baselines import DATASET_ORDER, METRICS, MODELS, ORIGINAL, RES, bh_adjust, load_all

OUT = RES / "precision_stats_corrected"

for _label, _folders in ORIGINAL.items():
    MODELS[f"{_label} (original)"] = (MODELS[_label][0], _folders, MODELS[_label][2])


def run_tests(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, dataset), group in raw.groupby(["model", "dataset"]):
        low_p, high_p = group.precision.min(), group.native_dim.iloc[0]
        low = group[group.precision == low_p].set_index("seed")
        high = group[group.precision == high_p].set_index("seed")
        seeds = low.index.intersection(high.index)
        for metric in METRICS:
            base = {"model": model, "kind": group.kind.iloc[0], "dataset": dataset, "metric": metric}
            pts = group[["precision", metric]].dropna()
            rho, p_rho = (np.nan, np.nan)
            if pts[metric].nunique() > 1:
                rho, p_rho = spearmanr(pts.precision, pts[metric])
            rows.append({**base, "test": "spearman", "n": len(pts), "stat": rho, "p_value": p_rho})

            diff = (high.loc[seeds, metric] - low.loc[seeds, metric]).dropna().to_numpy()
            p_w = np.nan
            if diff.size >= 3 and not np.allclose(diff, 0.0):
                p_w = wilcoxon(diff, alternative="two-sided").pvalue
            rows.append({
                **base, "test": "wilcoxon_two_sided", "n": diff.size,
                "stat": float(np.median(diff)) if diff.size else np.nan, "p_value": p_w,
                "low_precision": low_p, "high_precision": high_p,
            })
    tests = pd.DataFrame(rows)
    tests["p_bh_model"] = tests.groupby(["model", "test"]).p_value.transform(lambda s: bh_adjust(s.to_numpy()))
    # Legacy (non-renormalized) runs are a sensitivity check, kept out of the main global family.
    tests["family"] = np.where(tests.model.str.contains("original"), "original", "main")
    tests["p_bh_global"] = tests.groupby(["family", "test"]).p_value.transform(lambda s: bh_adjust(s.to_numpy()))
    return tests


def summarize(tests: pd.DataFrame) -> pd.DataFrame:
    """Count datasets with a significant positive/negative effect, before and after correction."""
    def counts(d: pd.DataFrame, col: str) -> str:
        sig = d[d[col] < 0.05]
        return f"{int((sig.stat > 0).sum())}/{int((sig.stat < 0).sum())}"

    rows = []
    for (model, test, metric), d in tests.groupby(["model", "test", "metric"]):
        rows.append({
            "model": model, "test": test, "metric": metric, "datasets": d.dataset.nunique(),
            "sig_pos/neg_raw": counts(d, "p_value"),
            "sig_pos/neg_bh_model": counts(d, "p_bh_model"),
            "sig_pos/neg_bh_global": counts(d, "p_bh_global"),
        })
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = load_all()
    tests = run_tests(raw)
    tests["dataset"] = pd.Categorical(tests.dataset, DATASET_ORDER, ordered=True)
    tests = tests.sort_values(["model", "test", "metric", "dataset"])
    tests.to_csv(OUT / "precision_tests_all.csv", index=False)
    summary = summarize(tests)
    summary.to_csv(OUT / "precision_tests_summary.csv", index=False)
    for family, t in tests.groupby("family"):
        print(f"[{family}] tests: {t.p_value.notna().sum()} | significant raw: {(t.p_value < 0.05).sum()} | "
              f"after BH per model: {(t.p_bh_model < 0.05).sum()} | after BH global: {(t.p_bh_global < 0.05).sum()}")
    print(f"[stats] done -> {OUT}")


if __name__ == "__main__":
    main()
