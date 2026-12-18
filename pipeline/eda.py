"""Exploratory data analysis (EDA) of the datasets used in the precision experiment.

Writes CSV tables, thesis-ready markdown tables and figures to `resultados/eda/`.
Needs matplotlib:

    python eda.py
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data.datasets import DATASETS, dataset_language, load_dataset  # noqa: E402
from precision_experiment import DEFAULT_SEEDS, TEXT_FIELD_OVERRIDES, _load_sample  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "resultados" / "eda"
TOKENIZER_NAME = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDER_MAX_TOKENS = 512
SAMPLE_DOCS = 300

FINAL_DATASETS = [
    "recognasumm_train",
    "hatebr",
    "reddit_toxicity",
    "offcombr2",
    "offcombr3",
    "multieurlex_pt",
    "reuters21578",
]
# (key, text field) rows that are analysed; the second RecognaSumm row documents the
# full-article field that the experiment does NOT use (see TEXT_FIELD_OVERRIDES).
ANALYSED = [(key, TEXT_FIELD_OVERRIDES.get(key)) for key in FINAL_DATASETS] + [("recognasumm_train", "Noticia")]

SHORT_NAMES = {
    "recognasumm_train": "RecognaSumm",
    "hatebr": "HateBR",
    "reddit_toxicity": "Reddit-BR",
    "offcombr2": "OffComBR-2",
    "offcombr3": "OffComBR-3",
    "multieurlex_pt": "MultiEURLEX-pt",
    "reuters21578": "Reuters-21578",
}


def display_name(key: str, text_field: str | None) -> str:
    name = SHORT_NAMES[key]
    if key == "recognasumm_train":
        name += f" ({text_field})"
    return name


def describe(values: np.ndarray, prefix: str) -> dict[str, float]:
    q = np.percentile(values, [25, 50, 75, 90, 95, 99])
    return {
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_std": float(values.std(ddof=1)),
        f"{prefix}_min": float(values.min()),
        f"{prefix}_p25": float(q[0]),
        f"{prefix}_median": float(q[1]),
        f"{prefix}_p75": float(q[2]),
        f"{prefix}_p90": float(q[3]),
        f"{prefix}_p95": float(q[4]),
        f"{prefix}_p99": float(q[5]),
        f"{prefix}_max": float(values.max()),
    }


def token_lengths(tokenizer, texts: list[str], batch: int = 2000) -> np.ndarray:
    lengths: list[int] = []
    for start in range(0, len(texts), batch):
        enc = tokenizer(texts[start : start + batch], add_special_tokens=False)["input_ids"]
        lengths.extend(len(ids) for ids in enc)
    return np.asarray(lengths)


def label_stats(categories: list[str | None]) -> tuple[dict, pd.DataFrame]:
    counts = Counter(c for c in categories if c is not None)
    total = sum(counts.values())
    probs = np.array([n / total for n in counts.values()])
    entropy = float(-(probs * np.log(probs)).sum())
    k = len(counts)
    stats = {
        "n_classes": k,
        "majority_class": counts.most_common(1)[0][0],
        "majority_share": counts.most_common(1)[0][1] / total,
        "imbalance_ratio_max_min": counts.most_common(1)[0][1] / min(counts.values()),
        "norm_entropy": entropy / math.log(k) if k > 1 else 0.0,
    }
    dist = pd.DataFrame(counts.most_common(), columns=["label", "n_docs"])
    dist["share"] = dist["n_docs"] / total
    return stats, dist


def multilabel_stats(key: str) -> dict:
    field = DATASETS[key].extra.get("multi_label_field")
    if not field:
        return {}
    with open(DATASETS[key].path, encoding="utf-8") as fh:
        label_sets = [json.loads(line)[field] for line in fh if line.strip()]
    cardinality = np.array([len(s) for s in label_sets])
    return {
        "multi_label": True,
        "n_distinct_labels": len({lab for s in label_sets for lab in s}),
        "labels_per_doc_mean": float(cardinality.mean()),
        "labels_per_doc_median": float(np.median(cardinality)),
        "pct_multilabel_docs": float((cardinality > 1).mean() * 100),
    }


def sample_representativeness(key: str, full_chars_mean: float, population: int) -> dict:
    seed_means, covered = [], set()
    for seed in DEFAULT_SEEDS:
        corpus, _ = _load_sample(key, SAMPLE_DOCS, seed, "stratified")
        seed_means.append(np.mean([len(t) for t in corpus]))
        covered.update(corpus)
    seed_means = np.array(seed_means)
    return {
        "sample_size": min(SAMPLE_DOCS, population),
        "sample_pct_of_dataset": min(SAMPLE_DOCS, population) / population * 100,
        "distinct_docs_in_10_seeds": len(covered),
        "sample_chars_mean_of_seed_means": float(seed_means.mean()),
        "sample_chars_mean_sd_across_seeds": float(seed_means.std(ddof=1)),
        "sample_vs_full_chars_mean_pct_diff": float((seed_means.mean() / full_chars_mean - 1) * 100),
    }


def main() -> None:
    from transformers import AutoTokenizer

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    length_rows, label_rows, dist_frames, repr_rows = [], [], [], []
    token_arrays: dict[str, np.ndarray] = {}
    label_dists: dict[str, pd.DataFrame] = {}

    for key, text_field in ANALYSED:
        info = DATASETS[key]
        name = display_name(key, text_field)
        used_in_experiment = not (key == "recognasumm_train" and text_field == "Noticia")
        print(f"[eda] {name} ...", flush=True)
        texts, categories = load_dataset(key, text_field=text_field, category_field=info.category_options[0])

        chars = np.array([len(t) for t in texts])
        words = np.array([len(t.split()) for t in texts])
        tokens = token_lengths(tokenizer, texts)
        token_arrays[name] = tokens

        vocab = Counter(w for t in texts for w in re.findall(r"\b\w+\b", t.lower()))
        n_tokens_words = sum(vocab.values())

        row = {
            "dataset": name,
            "key": key,
            "text_field": text_field or info.text_options[0],
            "used_in_experiment": used_in_experiment,
            "language": dataset_language(key),
            "n_docs": len(texts),
            "n_exact_duplicates": len(texts) - len(set(texts)),
            "vocab_size": len(vocab),
            "hapax_pct_of_vocab": sum(1 for c in vocab.values() if c == 1) / len(vocab) * 100,
            "type_token_ratio": len(vocab) / n_tokens_words,
            "pct_docs_over_512_tokens": float((tokens > EMBEDDER_MAX_TOKENS).mean() * 100),
        }
        row.update(describe(chars, "chars"))
        row.update(describe(words, "words"))
        row.update(describe(tokens, "tokens"))
        length_rows.append(row)

        stats, dist = label_stats(categories)
        stats.update(multilabel_stats(key))
        label_rows.append({"dataset": name, "key": key, "label_field": info.category_options[0], **stats})
        dist.insert(0, "dataset", name)
        dist_frames.append(dist)
        label_dists[name] = dist

        if used_in_experiment:
            repr_rows.append({"dataset": name, **sample_representativeness(key, float(chars.mean()), len(texts))})

    length_df = pd.DataFrame(length_rows)
    label_df = pd.DataFrame(label_rows)
    length_df.to_csv(OUT_DIR / "eda_length_stats.csv", index=False)
    label_df.to_csv(OUT_DIR / "eda_label_stats.csv", index=False)
    pd.concat(dist_frames).to_csv(OUT_DIR / "eda_label_distribution.csv", index=False)
    repr_df = pd.DataFrame(repr_rows)
    repr_df.to_csv(OUT_DIR / "eda_sample_representativeness.csv", index=False)

    write_markdown(length_df, label_df, repr_df)
    plot_length_histograms(token_arrays)
    plot_length_boxplot(token_arrays)
    plot_label_distributions(label_dists)
    print(f"[eda] done -> {OUT_DIR}")


def _fmt(value: float, digits: int = 1) -> str:
    return f"{value:,.{digits}f}".replace(",", " ")


def write_markdown(length_df: pd.DataFrame, label_df: pd.DataFrame, repr_df: pd.DataFrame) -> None:
    lines = ["# EDA dos datasets (gerado por `pipeline/eda.py`)", ""]
    lines += [
        "## Tamanho dos documentos (campo de texto efetivamente usado)",
        "",
        "Tokens = tokenizador do Qwen3-Embedding (sem truncar); `>512 tok` = % de documentos que os "
        "embedders truncam (max_length=512).",
        "",
        "| Dataset | Idioma | Docs | Chars média (dp) | Chars mediana | Palavras média | Palavras mediana | "
        "Tokens média | Tokens mediana | Tokens p95 | Tokens máx | >512 tok (%) | Vocab. | Duplicatas |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in length_df.itertuples():
        lines.append(
            f"| {r.dataset} | {r.language} | {r.n_docs} | {_fmt(r.chars_mean)} ({_fmt(r.chars_std)}) | "
            f"{_fmt(r.chars_median, 0)} | {_fmt(r.words_mean)} | {_fmt(r.words_median, 0)} | "
            f"{_fmt(r.tokens_mean)} | {_fmt(r.tokens_median, 0)} | {_fmt(r.tokens_p95, 0)} | "
            f"{_fmt(r.tokens_max, 0)} | {_fmt(r.pct_docs_over_512_tokens)} | {r.vocab_size} | "
            f"{r.n_exact_duplicates} |"
        )
    lines += [
        "",
        "## Rótulos (rótulo único usado na homogeneidade)",
        "",
        "| Dataset | Campo | Nº classes | Classe majoritária | % majoritária | Razão max/min | Entropia norm. | "
        "Multi-label | Rótulos/doc (média) | % docs multi-rótulo |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in label_df.itertuples():
        multi = getattr(r, "multi_label", False) is True
        lines.append(
            f"| {r.dataset} | {r.label_field} | {r.n_classes} | {r.majority_class} | "
            f"{_fmt(r.majority_share * 100)} | {_fmt(r.imbalance_ratio_max_min)} | {_fmt(r.norm_entropy, 2)} | "
            f"{'sim' if multi else 'não'} | {_fmt(r.labels_per_doc_mean, 2) if multi else '-'} | "
            f"{_fmt(r.pct_multilabel_docs) if multi else '-'} |"
        )
    lines += [
        "",
        "## Representatividade da amostra do experimento (300 docs x 10 seeds, estratificada)",
        "",
        "| Dataset | Amostra (% do dataset) | Docs distintos nas 10 seeds | Chars média amostra | Dif. vs. dataset completo (%) |",
        "|---|---|---|---|---|",
    ]
    for r in repr_df.itertuples():
        lines.append(
            f"| {r.dataset} | {r.sample_size} ({_fmt(r.sample_pct_of_dataset, 2)}%) | {r.distinct_docs_in_10_seeds} | "
            f"{_fmt(r.sample_chars_mean_of_seed_means)} ± {_fmt(r.sample_chars_mean_sd_across_seeds)} | "
            f"{_fmt(r.sample_vs_full_chars_mean_pct_diff)} |"
        )
    (OUT_DIR / "eda_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _save(fig, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_length_histograms(token_arrays: dict[str, np.ndarray]) -> None:
    n = len(token_arrays)
    cols = 3
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.2 * rows))
    for ax, (name, tokens) in zip(axes.ravel(), token_arrays.items()):
        bins = np.logspace(0, math.log10(max(tokens.max(), 10)), 50)
        ax.hist(np.clip(tokens, 1, None), bins=bins, color="#4C72B0", alpha=0.85)
        ax.set_xscale("log")
        ax.axvline(np.median(tokens), color="k", ls="--", lw=1, label=f"mediana={np.median(tokens):.0f}")
        ax.axvline(tokens.mean(), color="#C44E52", ls="-", lw=1, label=f"média={tokens.mean():.0f}")
        ax.axvline(EMBEDDER_MAX_TOKENS, color="#55A868", ls=":", lw=1.5, label="limite 512")
        ax.set_title(name)
        ax.set_xlabel("tokens por documento (escala log)")
        ax.set_ylabel("documentos")
        ax.legend(fontsize=7)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    _save(fig, "eda_token_length_histograms")


def plot_length_boxplot(token_arrays: dict[str, np.ndarray]) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.boxplot(list(token_arrays.values()), tick_labels=list(token_arrays.keys()), showfliers=False, vert=True)
    ax.set_yscale("log")
    ax.axhline(EMBEDDER_MAX_TOKENS, color="#55A868", ls=":", label="limite 512 tokens")
    ax.set_ylabel("tokens por documento (escala log, sem outliers)")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    fig.tight_layout()
    _save(fig, "eda_token_length_boxplot")


def plot_label_distributions(label_dists: dict[str, pd.DataFrame], top: int = 12) -> None:
    items = [(n, d) for n, d in label_dists.items() if not n.endswith("(Noticia)")]
    cols = 3
    rows = math.ceil(len(items) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.4 * rows))
    for ax, (name, dist) in zip(axes.ravel(), items):
        shown = dist.head(top)
        ax.barh([str(label)[:28] for label in shown["label"]][::-1], shown["share"].to_numpy()[::-1] * 100, color="#4C72B0")
        extra = f" (top {top} de {len(dist)})" if len(dist) > top else ""
        ax.set_title(f"{name}{extra}", fontsize=10)
        ax.set_xlabel("% dos documentos")
        ax.tick_params(axis="y", labelsize=7)
    for ax in axes.ravel()[len(items):]:
        ax.axis("off")
    fig.tight_layout()
    _save(fig, "eda_label_distributions")


if __name__ == "__main__":
    main()
