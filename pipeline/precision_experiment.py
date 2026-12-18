"""Matryoshka precision experiment.

Research question: aumentando a dimensionalidade das embeddings Matryoshka (MRL),
obtemos melhores metricas de topico (silhueta, coerencia, diversidade)?

Ver o README.md (raiz do repositorio) para a visao geral dos experimentos e como reproduzi-los.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as t_dist, wilcoxon
from sklearn.cluster import KMeans

try:
    from .analysis.multiscale import MAX_EMBEDDING_DIM, _reduce_embeddings, get_embeddings_for_corpus
    from .core.clustering import HierarchicalTopicClusterer
    from .core.embedding_models import MODEL_REGISTRY, build_embedder
    from .core.labeling import TopicNamer
    from .core.topic_evaluator import TopicEvaluator
    from .data.datasets import DATASETS, dataset_language, load_dataset, stratified_sample
except ImportError:
    from analysis.multiscale import MAX_EMBEDDING_DIM, _reduce_embeddings, get_embeddings_for_corpus
    from core.clustering import HierarchicalTopicClusterer
    from core.embedding_models import MODEL_REGISTRY, build_embedder
    from core.labeling import TopicNamer
    from core.topic_evaluator import TopicEvaluator
    from data.datasets import DATASETS, dataset_language, load_dataset, stratified_sample


DEFAULT_DATASETS = ["recognasumm_train", "hatebr", "reddit_toxicity", "offcombr2", "offcombr3"]
# recognasumm's default text field ('Noticia') is the full article (~3k chars, mean);
# 'Sumario' captures the same topic content in ~220 chars, cutting CPU embedding cost
# roughly 10x with no GPU available. Documented as a rational efficiency choice.
TEXT_FIELD_OVERRIDES = {"recognasumm_train": "Sumario"}
# Grade fina de precisoes, do minimo pratico ate MAX_EMBEDDING_DIM (dimensao nativa
# do Qwen3-Embedding-0.6B). Mais granular que o benchmark original (32..1024, 6 niveis).
DEFAULT_PRECISIONS = [16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
# 10 seeds: reaproveita as 5 seeds do benchmark original (cache de embeddings) + 5 novas.
DEFAULT_SEEDS = [11, 23, 42, 77, 101, 7, 13, 29, 55, 88]
# Seed dedicada e fora da lista experimental, usada so para a busca do k ideal do KMeans
# (evita que a escolha de k "vaze" para dentro dos pares seed-a-seed comparados depois).
K_SEARCH_SEED = 999

KMEANS_RANDOM_STATE = 42
KMEANS_N_INIT = 10

# Topic keywords/coherence are computed on at most this many leading chars per document
# (embedders only see ~512 tokens anyway; keeps gensim cost bounded on long legal texts).
# Only MultiEURLEX-pt and a few Reuters docs exceed it; the original 5 datasets are unaffected.
ANALYSIS_MAX_CHARS = 3000
NLTK_LANGUAGES = {"pt": "portuguese", "en": "english"}

# Resolved relative to this file so the script behaves the same regardless of the caller's cwd.
PIPELINE_ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = PIPELINE_ROOT / "resultados"


@dataclass
class ExperimentConfig:
    datasets: list[str]
    precisions: list[int]
    seeds: list[int]
    max_docs: int
    sampling: str
    model_name: str
    k_min: int
    k_max: int
    output_dir: Path
    max_embedding_dim: int = MAX_EMBEDDING_DIM
    fixed_k: int | None = None  # skip the silhouette k-search and use this k everywhere
    # L2-renormalize after truncation; the cache stores unit vectors at native dim, so slicing alone is not unit-norm.
    renormalize: bool = True
    text_fields: dict[str, str] = field(default_factory=dict)  # per-dataset text field, on top of TEXT_FIELD_OVERRIDES
    instruction: str | None = None  # Qwen3-Embedding task instruction (model input only)


class _LazyEmbedder:
    """Loads the model only if an embedding is missing from the disk cache."""

    def __init__(self, model_name: str, instruction: str | None = None):
        self.base_model_name = model_name
        self.instruction = instruction
        # The cache key is derived from model_name, so an instruction must change it.
        self.model_name = (
            f"{model_name}#instr={hashlib.sha1(instruction.encode()).hexdigest()[:8]}" if instruction else model_name
        )
        self._embedder: Any = None

    def gerar_embeddings(self, textos: list, dimensao: int):
        if self._embedder is None:
            self._embedder = build_embedder(self.base_model_name)
            if self.instruction:
                if not hasattr(self._embedder, "instruction"):
                    raise ValueError(f"--instruction is only supported for Qwen3-Embedding models, not {self.base_model_name}")
                self._embedder.instruction = self.instruction
        return self._embedder.gerar_embeddings(textos, dimensao=dimensao)


def _load_sample(
    dataset_key: str, max_docs: int, seed: int, sampling: str, text_fields: dict[str, str] | None = None
) -> tuple[list[str], list[str | None]]:
    info = DATASETS[dataset_key]
    overrides = {**TEXT_FIELD_OVERRIDES, **(text_fields or {})}
    text_field = overrides.get(dataset_key, info.text_options[0])
    category_field = info.category_options[0] if info.category_options else None
    corpus, categories = load_dataset(dataset_key, text_field=text_field, category_field=category_field)
    if not categories:
        categories = [None] * len(corpus)

    n = min(max_docs, len(corpus))
    has_categories = any(cat is not None for cat in categories)

    if sampling == "stratified" and has_categories:
        return stratified_sample(corpus, categories, n=n, seed=seed)
    return corpus[:n], categories[:n]


def _search_ideal_k(
    dataset_key: str,
    config: ExperimentConfig,
    embedder: Any,
    results_dir: Path,
) -> tuple[int, list[dict[str, Any]]]:
    corpus, _ = _load_sample(dataset_key, config.max_docs, K_SEARCH_SEED, config.sampling, config.text_fields)
    embeddings_full = get_embeddings_for_corpus(corpus, embedder, results_dir, config.max_embedding_dim)

    clusterer = HierarchicalTopicClusterer(algorithm="kmeans")
    best_k, diagnostics = clusterer.find_best_kmeans_k(
        embeddings_full,
        k_min=config.k_min,
        k_max=config.k_max,
        random_state=KMEANS_RANDOM_STATE,
        n_init=KMEANS_N_INIT,
    )
    for row in diagnostics:
        row["dataset"] = dataset_key
    return best_k, diagnostics


def _run_single(
    dataset_key: str,
    seed: int,
    precision: int,
    k_dataset: int,
    config: ExperimentConfig,
    embedder: Any,
    nomeadores: dict[str, TopicNamer],
    results_dir: Path,
) -> dict[str, Any]:
    info = DATASETS[dataset_key]
    nomeador = nomeadores[dataset_language(dataset_key)]
    t0 = time.perf_counter()

    full_corpus, categories = _load_sample(dataset_key, config.max_docs, seed, config.sampling, config.text_fields)
    embeddings_full = get_embeddings_for_corpus(full_corpus, embedder, results_dir, config.max_embedding_dim)
    corpus = [text[:ANALYSIS_MAX_CHARS] for text in full_corpus]
    embeddings = _reduce_embeddings(embeddings_full, precision, "mrl")
    if config.renormalize:
        embeddings = np.asarray(embeddings, dtype=np.float64)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    labels = KMeans(
        n_clusters=min(k_dataset, embeddings.shape[0] - 1),
        n_init=KMEANS_N_INIT,
        random_state=KMEANS_RANDOM_STATE,
    ).fit_predict(embeddings)

    nomes = nomeador.extrair_palavras_chave(corpus, labels)
    keywords = [str(nome).split(" - ") for nome in nomes.values()]

    evaluator = TopicEvaluator(corpus=corpus)
    silhouette = evaluator.evaluate_silhouette(embeddings, labels)
    coherence_cv = evaluator.calculate_topic_coherence(corpus, keywords, coherence="c_v")["mean"]
    coherence_npmi = evaluator.calculate_topic_coherence(corpus, keywords, coherence="c_npmi")["mean"]
    diversity = evaluator.calculate_topic_diversity(keywords)
    homogeneity = evaluator.evaluate_homogeneity(labels, categories)

    elapsed = time.perf_counter() - t0

    return {
        "dataset": dataset_key,
        "dataset_label": info.label,
        "seed": int(seed),
        "precision": int(precision),
        "k": int(k_dataset),
        "n_docs": int(len(corpus)),
        "silhouette": silhouette,
        "coherence_c_v": coherence_cv,
        "coherence_c_npmi": coherence_npmi,
        "topic_diversity": diversity,
        "homogeneity": homogeneity,
        "runtime_seconds": float(elapsed),
    }


def _t_ci95(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    n = values.size
    if n < 2:
        return float("nan")
    sem = values.std(ddof=1) / np.sqrt(n)
    return float(sem * t_dist.ppf(0.975, df=n - 1))


def _summarize(raw_df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows = []
    for (dataset, precision), group in raw_df.groupby(["dataset", "precision"]):
        row: dict[str, Any] = {
            "dataset": dataset,
            "dataset_label": group["dataset_label"].iloc[0],
            "precision": precision,
            "k": group["k"].iloc[0],
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            valid = values[np.isfinite(values)]
            row[f"{metric}_mean"] = float(valid.mean()) if valid.size else float("nan")
            row[f"{metric}_std"] = float(valid.std(ddof=1)) if valid.size > 1 else float("nan")
            row[f"{metric}_sem"] = (
                float(valid.std(ddof=1) / np.sqrt(valid.size)) if valid.size > 1 else float("nan")
            )
            row[f"{metric}_ci95"] = _t_ci95(values)
            row[f"{metric}_median"] = float(np.median(valid)) if valid.size else float("nan")
            row[f"{metric}_min"] = float(valid.min()) if valid.size else float("nan")
            row[f"{metric}_max"] = float(valid.max()) if valid.size else float("nan")
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["dataset", "precision"]).reset_index(drop=True)


def _correlation_tests(raw_df: pd.DataFrame, metrics: list[str]) -> list[dict[str, Any]]:
    rows = []
    for dataset, group in raw_df.groupby("dataset"):
        for metric in metrics:
            values = group[["precision", metric]].dropna()
            if values["precision"].nunique() < 2 or len(values) < 3:
                rows.append(
                    {"dataset": dataset, "metric": metric, "rho": float("nan"), "p_value": float("nan"), "n": len(values)}
                )
                continue
            rho, p_value = spearmanr(values["precision"], values[metric])
            rows.append(
                {"dataset": dataset, "metric": metric, "rho": float(rho), "p_value": float(p_value), "n": len(values)}
            )
    return rows


def _wilcoxon_extremes(raw_df: pd.DataFrame, metrics: list[str], precisions: list[int]) -> list[dict[str, Any]]:
    low_precision, high_precision = min(precisions), max(precisions)
    rows = []
    for dataset, group in raw_df.groupby("dataset"):
        low = group[group["precision"] == low_precision][["seed"] + metrics]
        high = group[group["precision"] == high_precision][["seed"] + metrics]
        paired = low.merge(high, on="seed", suffixes=("_low", "_high"))

        for metric in metrics:
            low_vals = paired[f"{metric}_low"].to_numpy(dtype=float)
            high_vals = paired[f"{metric}_high"].to_numpy(dtype=float)
            mask = np.isfinite(low_vals) & np.isfinite(high_vals)
            low_vals, high_vals = low_vals[mask], high_vals[mask]

            if low_vals.size < 3 or np.allclose(high_vals - low_vals, 0.0):
                rows.append(
                    {
                        "dataset": dataset,
                        "metric": metric,
                        "low_precision": low_precision,
                        "high_precision": high_precision,
                        "n_pairs": int(low_vals.size),
                        "p_value": float("nan"),
                        "median_diff_high_minus_low": float("nan"),
                    }
                )
                continue

            test = wilcoxon(high_vals, low_vals, alternative="greater")
            rows.append(
                {
                    "dataset": dataset,
                    "metric": metric,
                    "low_precision": low_precision,
                    "high_precision": high_precision,
                    "n_pairs": int(low_vals.size),
                    "p_value": float(test.pvalue),
                    "median_diff_high_minus_low": float(np.median(high_vals - low_vals)),
                }
            )
    return rows


def run_experiment(config: ExperimentConfig) -> dict[str, Path]:
    started = time.perf_counter()
    results_dir = RESULTS_ROOT
    embedder = _LazyEmbedder(config.model_name, config.instruction)
    nomeadores = {
        lang: TopicNamer(num_palavras=4, language=NLTK_LANGUAGES[lang])
        for lang in {dataset_language(key) for key in config.datasets}
    }

    metrics = ["silhouette", "coherence_c_v", "coherence_c_npmi", "topic_diversity", "homogeneity"]

    k_by_dataset: dict[str, int] = {}
    k_search_rows: list[dict[str, Any]] = []

    for dataset_key in config.datasets:
        if config.fixed_k is not None:
            k_by_dataset[dataset_key] = config.fixed_k
            continue
        print(f"[k-search] {dataset_key}: buscando k ideal do KMeans...")
        best_k, diagnostics = _search_ideal_k(dataset_key, config, embedder, results_dir)
        k_by_dataset[dataset_key] = best_k
        k_search_rows.extend(diagnostics)
        print(f"[k-search] {dataset_key}: k ideal = {best_k}")

    run_rows: list[dict[str, Any]] = []
    total_runs = len(config.datasets) * len(config.seeds) * len(config.precisions)
    done = 0

    for dataset_key in config.datasets:
        k_dataset = k_by_dataset[dataset_key]
        for seed in config.seeds:
            for precision in config.precisions:
                row = _run_single(dataset_key, seed, precision, k_dataset, config, embedder, nomeadores, results_dir)
                run_rows.append(row)
                done += 1
                if done % 25 == 0 or done == total_runs:
                    print(f"[sweep] {done}/{total_runs} runs concluidas...")

    raw_df = pd.DataFrame(run_rows)
    out_dir = config.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_path = out_dir / "precision_experiment_raw_runs.csv"
    raw_df.to_csv(raw_path, index=False)

    summary_df = _summarize(raw_df, metrics)
    summary_path = out_dir / "precision_experiment_summary_by_precision.csv"
    summary_df.to_csv(summary_path, index=False)

    k_search_df = pd.DataFrame(k_search_rows)
    k_search_path = out_dir / "precision_experiment_k_search.csv"
    k_search_df.to_csv(k_search_path, index=False)

    correlations = _correlation_tests(raw_df, metrics)
    correlations_path = out_dir / "precision_experiment_correlations.json"
    with open(correlations_path, "w", encoding="utf-8") as fh:
        json.dump(correlations, fh, ensure_ascii=False, indent=2)

    wilcoxon_rows = _wilcoxon_extremes(raw_df, metrics, config.precisions)
    wilcoxon_path = out_dir / "precision_experiment_wilcoxon_extremes.json"
    with open(wilcoxon_path, "w", encoding="utf-8") as fh:
        json.dump(wilcoxon_rows, fh, ensure_ascii=False, indent=2)

    config_path = out_dir / "precision_experiment_config.json"
    with open(config_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "datasets": config.datasets,
                "precisions": config.precisions,
                "seeds": config.seeds,
                "max_docs": config.max_docs,
                "sampling": config.sampling,
                "model_name": config.model_name,
                "max_embedding_dim": config.max_embedding_dim,
                "k_min": config.k_min,
                "k_max": config.k_max,
                "k_by_dataset": k_by_dataset,
                "fixed_k": config.fixed_k,
                "renormalize": config.renormalize,
                "text_fields": {**TEXT_FIELD_OVERRIDES, **config.text_fields},
                "instruction": config.instruction,
                "cache_model_name": embedder.model_name,
                "kmeans_random_state": KMEANS_RANDOM_STATE,
                "kmeans_n_init": KMEANS_N_INIT,
                "k_search_seed": K_SEARCH_SEED,
                "analysis_max_chars": ANALYSIS_MAX_CHARS,
                "started_at": datetime.now().isoformat(),
                "duration_seconds": float(time.perf_counter() - started),
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )

    return {
        "output_dir": out_dir,
        "raw_runs": raw_path,
        "summary": summary_path,
        "k_search": k_search_path,
        "correlations": correlations_path,
        "wilcoxon_extremes": wilcoxon_path,
        "config": config_path,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Matryoshka precision-vs-quality experiment (KMeans, k fixo por dataset).")
    parser.add_argument("--datasets", type=str, default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--precisions", type=str, default=",".join(str(v) for v in DEFAULT_PRECISIONS))
    parser.add_argument("--seeds", type=str, default=",".join(str(v) for v in DEFAULT_SEEDS))
    parser.add_argument("--max-docs", type=int, default=300)
    parser.add_argument("--sampling", type=str, choices=["stratified", "shuffle", "sequential"], default="stratified")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument(
        "--max-embedding-dim",
        type=int,
        default=None,
        help="Native/max dimension of the embedding model. Auto-resolved from the model "
        "registry (or MAX_EMBEDDING_DIM for Qwen models) when omitted.",
    )
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--fixed-k", type=int, default=None, help="Use this k for every dataset instead of the silhouette search.")
    parser.add_argument("--k-max", type=int, default=30)
    parser.add_argument(
        "--no-renormalize", dest="renormalize", action="store_false",
        help="Legacy behavior: slice the cached unit vector without renormalizing (runs before 2026-10-25).",
    )
    parser.add_argument("--renormalize", dest="renormalize", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument(
        "--text-field", action="append", default=[], metavar="DATASET=FIELD",
        help="Text field to use for a dataset (repeatable), e.g. recognasumm_train=Noticia.",
    )
    parser.add_argument(
        "--instruction", type=str, default=None,
        help="Qwen3-Embedding task instruction, prepended as 'Instruct: ...\\nQuery:' to the model input only.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    datasets = [chunk.strip() for chunk in args.datasets.split(",") if chunk.strip()]
    precisions = sorted({int(chunk.strip()) for chunk in args.precisions.split(",") if chunk.strip()})
    seeds = [int(chunk.strip()) for chunk in args.seeds.split(",") if chunk.strip()]

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else RESULTS_ROOT / f"precision_experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )

    max_embedding_dim = args.max_embedding_dim
    if max_embedding_dim is None:
        if args.model_name in MODEL_REGISTRY:
            max_embedding_dim = MODEL_REGISTRY[args.model_name].native_dim
        else:
            max_embedding_dim = MAX_EMBEDDING_DIM

    config = ExperimentConfig(
        datasets=datasets,
        precisions=precisions,
        seeds=seeds,
        max_docs=args.max_docs,
        sampling=args.sampling,
        model_name=args.model_name,
        k_min=args.k_min,
        k_max=args.k_max,
        output_dir=output_dir,
        max_embedding_dim=max_embedding_dim,
        fixed_k=args.fixed_k,
        renormalize=args.renormalize,
        text_fields=dict(spec.split("=", 1) for spec in args.text_field),
        instruction=args.instruction,
    )

    paths = run_experiment(config)
    print("\nConcluido. Arquivos gerados:")
    for name, path in paths.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
