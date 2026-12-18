"""MRL models vs. non-MRL baselines under the same truncation protocol.

Reads the raw run CSVs of every experiment (original 5 datasets + new datasets + baselines),
pairs each MRL model with its baseline(s) and writes tables and figures to
`resultados/baseline_comparison/`. Missing result folders are skipped, so it can be run
while experiments are still in progress. Needs matplotlib:

    python compare_baselines.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = Path(__file__).resolve().parent / "resultados"
OUT = RES / "baseline_comparison"
RAW = "precision_experiment_raw_runs.csv"

# model label -> (kind, result folders holding its raw runs, native dim)
# Main runs: truncate-then-renormalize for every model (precision_experiment_renorm_<slug>, 7 datasets).
MODELS: dict[str, tuple[str, list[str], int]] = {
    "Qwen3-Emb-0.6B": ("mrl", ["precision_experiment_renorm_qwen0_6b"], 1024),
    "Qwen3-Emb-4B": ("mrl", ["precision_experiment_renorm_qwen4b"], 2560),
    "jina-v3": ("mrl", ["precision_experiment_renorm_jina"], 1024),
    "nomic-v1.5": ("mrl", ["precision_experiment_renorm_nomic"], 768),
    "granite-311m": ("mrl", ["precision_experiment_renorm_granite"], 768),
    "snowflake-m-v1.5": ("mrl", ["precision_experiment_renorm_snowflake"], 768),
    "mxbai-large": ("mrl", ["precision_experiment_renorm_mxbai"], 1024),
    "Qwen3-0.6B (raw)": ("baseline", ["precision_experiment_renorm_qwen0_6b_raw"], 1024),
    "Qwen3-4B (raw)": ("baseline", ["precision_experiment_renorm_qwen4b_raw"], 2560),
    "bge-m3": ("baseline", ["precision_experiment_renorm_bge_m3"], 1024),
    "multilingual-e5-large": ("baseline", ["precision_experiment_renorm_me5_large"], 1024),
    "multilingual-e5-base": ("baseline", ["precision_experiment_renorm_me5_base"], 768),
    "nomic-v1": ("baseline", ["precision_experiment_renorm_nomic_v1"], 768),
    "snowflake-m-v1": ("baseline", ["precision_experiment_renorm_snowflake_m"], 768),
    "bge-large-en-v1.5": ("baseline", ["precision_experiment_renorm_bge_large_en"], 1024),
}

# Legacy runs (cached native-dim unit vectors sliced without renormalizing), kept as a sensitivity check.
ORIGINAL = {
    "Qwen3-Emb-0.6B": ["precision_experiment_20260817_040724", "precision_experiment_newds_qwen0_6b"],
    "Qwen3-Emb-4B": ["precision_experiment_20260817_170217", "precision_experiment_newds_qwen4b"],
    "jina-v3": ["precision_experiment_full_jina", "precision_experiment_newds_jina"],
    "nomic-v1.5": ["precision_experiment_full_nomic", "precision_experiment_newds_nomic"],
    "granite-311m": ["precision_experiment_full_granite", "precision_experiment_newds_granite"],
    "snowflake-m-v1.5": ["precision_experiment_full_snowflake", "precision_experiment_newds_snowflake"],
    "mxbai-large": ["precision_experiment_full_mxbai", "precision_experiment_newds_mxbai"],
    "Qwen3-0.6B (raw)": ["precision_experiment_baseline_qwen0_6b_raw"],
    "Qwen3-4B (raw)": ["precision_experiment_baseline_qwen4b_raw"],
    "bge-m3": ["precision_experiment_baseline_bge_m3"],
    "multilingual-e5-large": ["precision_experiment_baseline_me5_large"],
    "multilingual-e5-base": ["precision_experiment_baseline_me5_base"],
    "nomic-v1": ["precision_experiment_baseline_nomic_v1"],
    "snowflake-m-v1": ["precision_experiment_baseline_snowflake_m"],
    "bge-large-en-v1.5": ["precision_experiment_baseline_bge_large_en"],
}

# MRL model -> baseline of the same family (same LLM without embedding training, or same architecture without MRL).
# The other baselines stay in MODELS for absolute comparisons (fixed-k tables) but form no pair (decided 2026-11-23).
PAIRS: dict[str, list[str]] = {
    "Qwen3-Emb-0.6B": ["Qwen3-0.6B (raw)"],
    "Qwen3-Emb-4B": ["Qwen3-4B (raw)"],
    "nomic-v1.5": ["nomic-v1"],
    "snowflake-m-v1.5": ["snowflake-m-v1"],
}

METRICS = ["silhouette", "coherence_c_v", "coherence_c_npmi", "topic_diversity", "homogeneity"]

# Folder suffix used by `run_newds_baselines.sh fixedk`.
SLUGS = {
    "Qwen3-Emb-0.6B": "qwen0_6b", "Qwen3-Emb-4B": "qwen4b", "jina-v3": "jina", "nomic-v1.5": "nomic",
    "granite-311m": "granite", "snowflake-m-v1.5": "snowflake", "mxbai-large": "mxbai",
    "Qwen3-0.6B (raw)": "qwen0_6b_raw", "Qwen3-4B (raw)": "qwen4b_raw", "bge-m3": "bge_m3",
    "multilingual-e5-large": "me5_large", "multilingual-e5-base": "me5_base", "nomic-v1": "nomic_v1",
    "snowflake-m-v1": "snowflake_m", "bge-large-en-v1.5": "bge_large_en",
}
TEST_PRECISIONS = [32, 64, 128, 256]  # plus each model's native dim, added per pair
DATASET_ORDER = ["recognasumm_train", "hatebr", "reddit_toxicity", "offcombr2", "offcombr3", "multieurlex_pt", "reuters21578"]


def load_all() -> pd.DataFrame:
    frames = []
    for model, (kind, folders, native) in MODELS.items():
        for folder in folders:
            path = RES / folder / RAW
            if path.exists():
                df = pd.read_csv(path)
                df["model"], df["kind"], df["native_dim"] = model, kind, native
                frames.append(df)
    return pd.concat(frames, ignore_index=True)


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted p-values (NaN-safe)."""
    p = np.asarray(p, dtype=float)
    adjusted = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = np.minimum(ranked, 1.0)
    adjusted[valid] = out
    return adjusted


def paired_tests(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mrl, baselines in PAIRS.items():
        for base in baselines:
            for dataset in DATASET_ORDER:
                a_all = raw[(raw.model == mrl) & (raw.dataset == dataset)]
                b_all = raw[(raw.model == base) & (raw.dataset == dataset)]
                if a_all.empty or b_all.empty:
                    continue
                precisions = sorted(set(TEST_PRECISIONS) | {MODELS[mrl][2]})
                for precision in precisions:
                    a = a_all[a_all.precision == precision].set_index("seed")
                    b = b_all[b_all.precision == precision].set_index("seed")
                    seeds = a.index.intersection(b.index)
                    if len(seeds) < 5:
                        continue
                    for metric in METRICS:
                        x, y = a.loc[seeds, metric].to_numpy(float), b.loc[seeds, metric].to_numpy(float)
                        mask = np.isfinite(x) & np.isfinite(y)
                        x, y = x[mask], y[mask]
                        diff = x - y
                        p = float("nan")
                        if x.size >= 5 and not np.allclose(diff, 0):
                            p = float(wilcoxon(x, y, alternative="two-sided").pvalue)
                        rows.append(
                            {
                                "mrl_model": mrl,
                                "baseline": base,
                                "dataset": dataset,
                                "precision": precision,
                                "is_native_dim": precision == MODELS[mrl][2],
                                "mrl_k": int(a_all["k"].iloc[0]),
                                "baseline_k": int(b_all["k"].iloc[0]),
                                "same_k": bool(a_all["k"].iloc[0] == b_all["k"].iloc[0]),
                                "metric": metric,
                                "n_pairs": int(x.size),
                                "mrl_mean": float(x.mean()) if x.size else float("nan"),
                                "baseline_mean": float(y.mean()) if y.size else float("nan"),
                                "diff_mrl_minus_baseline": float(diff.mean()) if x.size else float("nan"),
                                "p_value": p,
                            }
                        )
    tests = pd.DataFrame(rows)
    if not tests.empty:
        tests["p_value_bh"] = bh_adjust(tests["p_value"].to_numpy())
        tests["significant_bh_0.05"] = tests["p_value_bh"] < 0.05
    return tests


def low_dim_advantage(raw: pd.DataFrame, metric: str = "homogeneity") -> pd.DataFrame:
    """Does MRL lose LESS than its baseline when truncated?

    Per seed: [mrl(p) - base(p)] - [mrl(native) - base(native)]. Positive = the MRL model's edge over the
    baseline is larger at the small dimension p than at full dimension, i.e. truncation hurts the baseline more.
    """
    rows = []
    for mrl, baselines in PAIRS.items():
        for base in baselines:
            native = MODELS[mrl][2]
            for dataset in DATASET_ORDER:
                sub = raw[raw.dataset == dataset]
                wide = {}
                for model in (mrl, base):
                    wide[model] = sub[sub.model == model].pivot(index="seed", columns="precision", values=metric)
                if any(w.empty for w in wide.values()) or native not in wide[mrl].columns or native not in wide[base].columns:
                    continue
                seeds = wide[mrl].index.intersection(wide[base].index)
                for p in (32, 64, 128, 256):
                    if p not in wide[mrl].columns or p not in wide[base].columns:
                        continue
                    d = (wide[mrl].loc[seeds, p] - wide[base].loc[seeds, p]) - (
                        wide[mrl].loc[seeds, native] - wide[base].loc[seeds, native]
                    )
                    d = d.dropna().to_numpy(float)
                    pv = float(wilcoxon(d).pvalue) if d.size >= 5 and not np.allclose(d, 0) else float("nan")
                    rows.append(
                        {
                            "mrl_model": mrl, "baseline": base, "dataset": dataset, "precision": p,
                            "metric": metric, "mean_advantage": float(d.mean()) if d.size else float("nan"),
                            "p_value": pv,
                        }
                    )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_value_bh"] = bh_adjust(out["p_value"].to_numpy())
    return out


def truncation_retention(raw: pd.DataFrame) -> pd.DataFrame:
    """Homogeneity at a small dimension relative to the model's own native-dim value (per dataset, mean over seeds)."""
    rows = []
    for (model, dataset), g in raw.groupby(["model", "dataset"]):
        means = g.groupby("precision")["homogeneity"].mean()
        native = MODELS[model][2]
        if native not in means.index:
            continue
        for precision in (32, 64, 128, 256):
            if precision in means.index and means[native] > 0:
                rows.append(
                    {
                        "model": model,
                        "kind": MODELS[model][0],
                        "dataset": dataset,
                        "precision": precision,
                        "homogeneity_retention_vs_native": float(means[precision] / means[native]),
                    }
                )
    return pd.DataFrame(rows)


def plot_curves(raw: pd.DataFrame, metric: str) -> None:
    datasets = [d for d in DATASET_ORDER if d in set(raw.dataset)]
    pairs = [(m, PAIRS[m]) for m in PAIRS if m in set(raw.model)]
    fig, axes = plt.subplots(len(pairs), len(datasets), figsize=(2.9 * len(datasets), 2.4 * len(pairs)), squeeze=False)
    for i, (mrl, baselines) in enumerate(pairs):
        for j, dataset in enumerate(datasets):
            ax = axes[i][j]
            for model, style in [(mrl, dict(color="#C44E52", lw=2))] + [
                (b, dict(color=c, lw=1.2, ls="--")) for b, c in zip(baselines, ["#4C72B0", "#55A868", "#8172B2"])
            ]:
                g = raw[(raw.model == model) & (raw.dataset == dataset)]
                if g.empty:
                    continue
                s = g.groupby("precision")[metric].agg(["mean", "sem"])
                ax.plot(s.index, s["mean"], label=model, **style)
                ax.fill_between(s.index, s["mean"] - s["sem"], s["mean"] + s["sem"], color=style["color"], alpha=0.15)
            ax.set_xscale("log", base=2)
            if i == 0:
                ax.set_title(dataset, fontsize=8)
            if j == 0:
                ax.set_ylabel(metric, fontsize=7)
            if j == len(datasets) - 1 and ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=5, loc="best")
            ax.tick_params(labelsize=6)
    fig.supxlabel("precisão (dimensões Matryoshka/truncadas)", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"curves_{metric}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixedk", type=int, default=None, help="Use the fixed-k re-evaluation folders (7 datasets).")
    parser.add_argument("--original", action="store_true", help="Use the legacy runs (no renormalization after truncation).")
    parser.add_argument(
        "--prefix", default=None,
        help="Use the folders precision_experiment_<prefix>_<slug> (e.g. maxdocs1000, maxdocs1000_fixedk10, noticia, instr).",
    )
    parser.add_argument(
        "--fallback", default=None,
        help="With --prefix: prefix for models that have no <prefix> folder (e.g. renorm for the raw Qwen3 in instr).",
    )
    args = parser.parse_args()
    if args.original:
        for model, folders in ORIGINAL.items():
            MODELS[model] = (MODELS[model][0], folders, MODELS[model][2])
        OUT = RES / "baseline_comparison_original"
    if args.fixedk is not None:
        for model, (kind, _, native) in list(MODELS.items()):
            MODELS[model] = (kind, [f"precision_experiment_fixedk{args.fixedk}all_{SLUGS[model]}"], native)
        OUT = RES / f"baseline_comparison_fixedk{args.fixedk}_all7"
    if args.prefix:
        for model, (kind, _, native) in list(MODELS.items()):
            folder = f"precision_experiment_{args.prefix}_{SLUGS[model]}"
            if not (RES / folder).exists() and args.fallback:
                folder = f"precision_experiment_{args.fallback}_{SLUGS[model]}"
            MODELS[model] = (kind, [folder], native)
        OUT = RES / f"baseline_comparison_{args.prefix}"
    OUT.mkdir(parents=True, exist_ok=True)
    raw = load_all()
    raw.to_csv(OUT / "all_raw_runs_merged.csv", index=False)
    print("models loaded:", sorted(raw.model.unique()))

    tests = paired_tests(raw)
    tests.to_csv(OUT / "paired_tests_mrl_vs_baseline.csv", index=False)
    retention = truncation_retention(raw)
    retention.to_csv(OUT / "homogeneity_retention.csv", index=False)

    low_dim = low_dim_advantage(raw)
    low_dim.to_csv(OUT / "low_dim_advantage_homogeneity.csv", index=False)
    if not low_dim.empty:
        (
            low_dim.assign(sig_pos=lambda d: (d.p_value_bh < 0.05) & (d.mean_advantage > 0),
                           sig_neg=lambda d: (d.p_value_bh < 0.05) & (d.mean_advantage < 0))
            .groupby(["mrl_model", "baseline", "precision"])
            .agg(
                mean_advantage=("mean_advantage", "mean"),
                datasets_positive=("mean_advantage", lambda s: int((s > 0).sum())),
                datasets=("dataset", "nunique"),
                sig_positive_bh=("sig_pos", "sum"),
                sig_negative_bh=("sig_neg", "sum"),
            )
            .reset_index()
            .to_csv(OUT / "low_dim_advantage_summary.csv", index=False)
        )

    macro = (
        raw[raw.precision.isin([32, 64, 128, 256]) | (raw.precision == raw.native_dim)]
        .assign(level=lambda d: np.where(d.precision == d.native_dim, "native", d.precision.astype(str)))
        .groupby(["model", "kind", "level", "dataset"])[METRICS].mean()
        .groupby(["model", "kind", "level"]).mean()
        .round(4)
        .reset_index()
    )
    macro.to_csv(OUT / "macro_means_over_datasets.csv", index=False)

    summary = (
        raw.groupby(["model", "kind", "dataset", "precision"])[METRICS].mean().round(4).reset_index()
    )
    summary.to_csv(OUT / "means_by_model_dataset_precision.csv", index=False)

    for metric in METRICS:
        plot_curves(raw, metric)

    if not tests.empty:
        view = tests[tests.is_native_dim | (tests.precision == 64)]
        agg = (
            view.groupby(["mrl_model", "baseline", "metric", "precision"])
            .agg(
                datasets=("dataset", "nunique"),
                mean_diff=("diff_mrl_minus_baseline", "mean"),
                mrl_better=("diff_mrl_minus_baseline", lambda s: int((s > 0).sum())),
                sig_bh=("significant_bh_0.05", "sum"),
                datasets_same_k=("same_k", "sum"),
            )
            .reset_index()
        )
        agg.to_csv(OUT / "pair_level_summary.csv", index=False)
    print(f"[compare] done -> {OUT}")


if __name__ == "__main__":
    main()
