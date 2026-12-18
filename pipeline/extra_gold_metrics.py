"""Alternative reference labels, recomputed from the embedding cache (appendix D.5 of the thesis).

For every model and configuration (k by silhouette in `precision_experiment_renorm_<slug>`, k = 10 in
`precision_experiment_fixedk10all_<slug>`), rebuilds each sample, reads its embedding ONLY from the cache (aborts if
missing), truncates + renormalizes and reruns k-means with the experiment's parameters. Metrics:

- E1 hatebr: homogeneity w.r.t. the political profile (`account_post`) instead of the hate label;
- E2 multieurlex_pt / reuters21578: multi-label purity (per cluster, the label present in most documents), purity
  with the primary label, and homogeneity restricted to single-label documents;
- E3 reddit_toxicity: homogeneity without the "incerto" documents;
- sanity: the standard homogeneity must match the raw CSV of the original run (|diff| < 1e-9).

Writes `resultados/extra_gold/extra_gold_raw.csv` and `extra_gold_summary.csv` (+ `extra_gold_delta64.csv`).

    OMP_NUM_THREADS=4 $PY extra_gold_metrics.py [--prefixes renorm,fixedk10all] [--models nomic,...]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.cluster import KMeans
from sklearn.metrics import homogeneity_score

from analysis.multiscale import load_embeddings_for_corpus
from compare_baselines import MODELS, PAIRS, SLUGS, bh_adjust
from data.datasets import DATASETS, load_dataset
from precision_experiment import KMEANS_N_INIT, KMEANS_RANDOM_STATE, RESULTS_ROOT, _load_sample

OUT = RESULTS_ROOT / "extra_gold"
DATASETS_E = ["hatebr", "multieurlex_pt", "reuters21578", "reddit_toxicity"]


def multilabel_map(key: str) -> dict[str, frozenset[str]]:
    """Text -> union of its labels (Reuters has duplicated texts with different labels)."""
    out: dict[str, set[str]] = {}
    with open(DATASETS[key].path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                text = str(rec.get("text", "")).strip()
                if text:
                    out.setdefault(text, set()).update(rec["labels"])
    return {t: frozenset(v) for t, v in out.items()}


def purity(labels: np.ndarray, gold: list[str]) -> float:
    total = 0
    for c in np.unique(labels):
        total += Counter(g for g, l in zip(gold, labels) if l == c).most_common(1)[0][1]
    return total / len(gold)


def multilabel_purity(labels: np.ndarray, sets: list[frozenset[str]]) -> float:
    total = 0
    for c in np.unique(labels):
        counts = Counter(lab for s, l in zip(sets, labels) if l == c for lab in s)
        total += counts.most_common(1)[0][1] if counts else 0
    return total / len(sets)


def homog(labels: np.ndarray, gold: list[str | None]) -> float:
    mask = np.array([g is not None for g in gold])
    kept = [g for g in gold if g is not None]
    if mask.sum() < 2 or len(set(kept)) < 2:
        return float("nan")
    return float(homogeneity_score(kept, labels[mask]))


def run_folder(folder: Path, model: str, aux: dict, config: str) -> list[dict]:
    cfg = json.loads((folder / "precision_experiment_config.json").read_text())
    raw = pd.read_csv(folder / "precision_experiment_raw_runs.csv")
    cache_name = cfg.get("cache_model_name", cfg["model_name"])
    rows = []
    for dataset in DATASETS_E:
        if dataset not in cfg["k_by_dataset"]:
            continue
        k = cfg["k_by_dataset"][dataset]
        sub = raw[raw.dataset == dataset]
        for seed in sorted(sub.seed.unique()):
            corpus, cats = _load_sample(dataset, cfg["max_docs"], int(seed), cfg["sampling"], cfg.get("text_fields"))
            emb = load_embeddings_for_corpus(RESULTS_ROOT, corpus, cfg["max_embedding_dim"], cache_name)
            if emb is None or emb.shape[0] != len(corpus):
                raise RuntimeError(f"cache miss: {folder.name} {dataset} seed {seed}")
            for precision in sorted(sub[sub.seed == seed].precision.unique()):
                x = np.asarray(emb[:, :precision], dtype=np.float64)
                if cfg.get("renormalize", True):
                    x = x / np.linalg.norm(x, axis=1, keepdims=True)
                labels = KMeans(
                    n_clusters=min(k, x.shape[0] - 1), n_init=KMEANS_N_INIT, random_state=KMEANS_RANDOM_STATE
                ).fit_predict(x)
                ref = sub[(sub.seed == seed) & (sub.precision == precision)].homogeneity.iloc[0]
                row = {
                    "model": model, "config": config,
                    "dataset": dataset, "seed": int(seed), "precision": int(precision), "k": k,
                    "homogeneity": homog(labels, cats), "homogeneity_csv": float(ref),
                }
                if dataset == "hatebr":
                    row["homogeneity_account"] = homog(labels, [aux["hatebr"][t] for t in corpus])
                elif dataset == "reddit_toxicity":
                    row["homogeneity_no_uncertain"] = homog(labels, [None if c == "incerto" else c for c in cats])
                else:
                    sets = [aux[dataset][t] for t in corpus]
                    row["purity_multilabel"] = multilabel_purity(labels, sets)
                    row["purity_primary"] = purity(labels, cats)
                    row["homogeneity_single_label"] = homog(labels, [c if len(s) == 1 else None for c, s in zip(cats, sets)])
                    row["n_single_label"] = int(sum(len(s) == 1 for s in sets))
                rows.append(row)
        print(f"  {folder.name} {dataset} ok", flush=True)
    return rows


ALT_METRICS = ["homogeneity", "homogeneity_account", "homogeneity_no_uncertain", "purity_multilabel",
               "purity_primary", "homogeneity_single_label"]


def summarize(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (config, model, dataset), g in raw.groupby(["config", "model", "dataset"]):
        native = MODELS[model][2]
        for metric in ALT_METRICS:
            if metric not in g or g[metric].isna().all():
                continue
            v = g[["precision", metric]].dropna()
            rho, p = spearmanr(v.precision, v[metric])
            means = v.groupby("precision")[metric].mean()
            rows.append({
                "config": config, "model": model, "dataset": dataset, "metric": metric, "k": int(g.k.iloc[0]),
                "rho": rho, "p_value": p, "mean_16": means.get(16), "mean_64": means.get(64),
                "mean_native": means.get(native),
            })
    summary = pd.DataFrame(rows)
    summary["p_value_bh"] = bh_adjust(summary.p_value.to_numpy())

    drows = []
    for (config, dataset), g in raw.groupby(["config", "dataset"]):
        for mrl, bases in PAIRS.items():
            for base in bases:
                native = MODELS[mrl][2]
                for metric in ALT_METRICS:
                    if metric not in g or g[metric].isna().all():
                        continue
                    w = {m: g[g.model == m].pivot(index="seed", columns="precision", values=metric) for m in (mrl, base)}
                    if any(x.empty for x in w.values()):
                        continue
                    seeds = w[mrl].index.intersection(w[base].index)
                    d = ((w[mrl].loc[seeds, 64] - w[base].loc[seeds, 64])
                         - (w[mrl].loc[seeds, native] - w[base].loc[seeds, native])).dropna().to_numpy(float)
                    pv = float(wilcoxon(d).pvalue) if d.size >= 5 and not np.allclose(d, 0) else float("nan")
                    drows.append({"config": config, "dataset": dataset, "mrl_model": mrl, "baseline": base,
                                  "metric": metric, "delta64": float(d.mean()) if d.size else float("nan"),
                                  "p_value": pv})
    delta = pd.DataFrame(drows)
    if not delta.empty:
        delta["p_value_bh"] = bh_adjust(delta.p_value.to_numpy())
    return summary, delta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefixes", default="renorm,fixedk10all")
    parser.add_argument("--models", default="", help="comma-separated slugs (default: all 15)")
    parser.add_argument("--tag", default="", help="suffix for the output files")
    args = parser.parse_args()
    slugs = set(args.models.split(",")) if args.models else set(SLUGS.values())

    hate_texts, hate_acc = load_dataset("hatebr", category_field="account_post")
    aux = {
        "hatebr": dict(zip(hate_texts, hate_acc)),
        "multieurlex_pt": multilabel_map("multieurlex_pt"),
        "reuters21578": multilabel_map("reuters21578"),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for prefix in args.prefixes.split(","):
        for model, slug in SLUGS.items():
            if slug not in slugs:
                continue
            folder = RESULTS_ROOT / f"precision_experiment_{prefix}_{slug}"
            if not (folder / "precision_experiment_raw_runs.csv").exists():
                print(f"missing {folder.name}, skipped", flush=True)
                continue
            rows.extend(run_folder(folder, model, aux, prefix))

    raw = pd.DataFrame(rows)
    raw["sanity_diff"] = (raw.homogeneity - raw.homogeneity_csv).abs()
    raw.to_csv(OUT / f"extra_gold_raw{args.tag}.csv", index=False)
    bad = raw[raw.sanity_diff > 1e-9]
    print(f"sanity: {len(raw)} runs, {len(bad)} with |diff| > 1e-9, max diff {raw.sanity_diff.max():.2e}")
    if len(bad):
        print(bad.groupby(["config", "model", "dataset"]).size().to_string())
    summary, delta = summarize(raw)
    summary.to_csv(OUT / f"extra_gold_summary{args.tag}.csv", index=False)
    delta.to_csv(OUT / f"extra_gold_delta64{args.tag}.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
