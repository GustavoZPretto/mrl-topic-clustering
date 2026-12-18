"""Final figures (PDF/PNG) and tables (CSV/LaTeX) for the thesis text, labels in Portuguese.

Reads only result files; any analysis whose inputs are missing is skipped with a message.
Output: `resultados/tcc/figuras/`, `resultados/tcc/tabelas/` (CSV) and `resultados/tcc/latex/` (LaTeX tables).

    python figures_tcc.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as t_dist

from compare_baselines import DATASET_ORDER, MODELS, ORIGINAL, PAIRS, RAW, RES, SLUGS, load_all

FIG = RES / "tcc" / "figuras"
TAB = RES / "tcc" / "tabelas"

DS = {
    "recognasumm_train": "RecognaSumm", "hatebr": "HateBR", "reddit_toxicity": "Reddit-BR",
    "offcombr2": "OffComBR-2", "offcombr3": "OffComBR-3", "multieurlex_pt": "MultiEURLEX-pt",
    "reuters21578": "Reuters-21578",
}
METRIC = {
    "homogeneity": "Homogeneidade", "coherence_c_npmi": "Coerência $C_{NPMI}$", "coherence_c_v": "Coerência $C_V$",
    "silhouette": "Silhueta (cosseno)", "topic_diversity": "Diversidade de tópicos",
}
MRL = ["Qwen3-Emb-0.6B", "Qwen3-Emb-4B", "jina-v3", "nomic-v1.5", "granite-311m", "snowflake-m-v1.5", "mxbai-large"]
BASE = ["Qwen3-0.6B (raw)", "Qwen3-4B (raw)", "bge-m3", "multilingual-e5-large", "multilingual-e5-base",
        "nomic-v1", "snowflake-m-v1", "bge-large-en-v1.5"]
NAME = {m: m.replace(" (raw)", " (cru)") for m in MRL + BASE}
COLORS = dict(zip(MRL, plt.get_cmap("tab10").colors))

# label -> (HF id, pooling, prefix, language)
MODEL_INFO = {
    "Qwen3-Emb-0.6B": ("Qwen/Qwen3-Embedding-0.6B", "último token", "não", "multilíngue"),
    "Qwen3-Emb-4B": ("Qwen/Qwen3-Embedding-4B", "último token", "não", "multilíngue"),
    "jina-v3": ("jinaai/jina-embeddings-v3", "média (API própria)", "não", "multilíngue"),
    "nomic-v1.5": ("nomic-ai/nomic-embed-text-v1.5", "média + LayerNorm", "clustering:", "inglês"),
    "granite-311m": ("ibm-granite/granite-embedding-311m-multilingual-r2", "CLS", "não", "multilíngue"),
    "snowflake-m-v1.5": ("Snowflake/snowflake-arctic-embed-m-v1.5", "CLS", "não", "inglês"),
    "mxbai-large": ("mixedbread-ai/mxbai-embed-large-v1", "CLS", "não", "inglês"),
    "Qwen3-0.6B (raw)": ("Qwen/Qwen3-0.6B", "média", "não", "multilíngue"),
    "Qwen3-4B (raw)": ("Qwen/Qwen3-4B", "média", "não", "multilíngue"),
    "bge-m3": ("BAAI/bge-m3", "CLS", "não", "multilíngue"),
    "multilingual-e5-large": ("intfloat/multilingual-e5-large", "média", "query:", "multilíngue"),
    "multilingual-e5-base": ("intfloat/multilingual-e5-base", "média", "query:", "multilíngue"),
    "nomic-v1": ("nomic-ai/nomic-embed-text-v1", "média", "clustering:", "inglês"),
    "snowflake-m-v1": ("Snowflake/snowflake-arctic-embed-m", "CLS", "não", "inglês"),
    "bge-large-en-v1.5": ("BAAI/bge-large-en-v1.5", "CLS", "não", "inglês"),
}

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight"})


def save_fig(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"  figura: {name}")


def save_tab(df: pd.DataFrame, name: str, caption: str, float_fmt: str = "%.3f") -> None:
    df.to_csv(TAB / f"{name}.csv", index=False)
    tex = df.rename(columns=lambda c: str(c).replace("%", "\\%"))
    latex = tex.to_latex(index=False, float_format=lambda x: float_fmt % x, caption=caption, label=f"tab:{name}",
                         escape=False, na_rep="--")
    (TAB / f"{name}.tex").write_text(latex, encoding="utf-8")
    print(f"  tabela: {name}")


def ci95(values: pd.Series) -> float:
    v = values.dropna().to_numpy()
    return float(v.std(ddof=1) / np.sqrt(v.size) * t_dist.ppf(0.975, v.size - 1)) if v.size > 1 else np.nan


def log2_axis(ax: plt.Axes, max_dim: int) -> None:
    ax.set_xscale("log", base=2)
    ticks = [t for t in (16, 64, 256, 1024) if t <= max_dim]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()


def dataset_grid(n: int = 7) -> tuple[plt.Figure, list[plt.Axes]]:
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.2))
    axes = axes.ravel()
    axes[-1].axis("off")
    return fig, list(axes[:n])


# ---------------------------------------------------------------- tables: data and models

def table_datasets() -> None:
    eda = RES / "eda"
    if not (eda / "eda_length_stats.csv").exists():
        return print("  [skip] EDA ausente")
    length = pd.read_csv(eda / "eda_length_stats.csv")
    labels = pd.read_csv(eda / "eda_label_stats.csv").drop_duplicates("key")
    df = length[length.used_in_experiment].merge(labels[["key", "n_classes", "majority_share"]], on="key")
    df = df.set_index("key").loc[DATASET_ORDER].reset_index()
    out = pd.DataFrame({
        "Conjunto": df.key.map(DS), "Idioma": df.language, "Documentos": df.n_docs.astype(int),
        "Tokens (média)": df.tokens_mean.round(1), "Tokens (mediana)": df.tokens_median.astype(int),
        "% > 512 tokens": df.pct_docs_over_512_tokens.round(1), "Classes": df.n_classes.astype(int),
        "% classe majoritária": (100 * df.majority_share).round(1),
    })
    save_tab(out, "tab_conjuntos", "Caracterização dos conjuntos de dados.", "%.1f")


def table_models() -> None:
    rows = []
    for label in MRL + BASE:
        hf, pooling, prefix, lang = MODEL_INFO[label]
        rows.append({"Modelo": NAME[label], "Identificador": hf, "MRL": "sim" if label in MRL else "não",
                     "Dim. nativa": MODELS[label][2], "Pooling": pooling, "Prefixo": prefix, "Idioma": lang})
    save_tab(pd.DataFrame(rows), "tab_modelos", "Modelos de embedding avaliados.")
    pairs = [{"Modelo MRL": NAME[m], "Baseline": NAME[b]} for m, bs in PAIRS.items() for b in bs]
    save_tab(pd.DataFrame(pairs), "tab_pares", "Pares MRL e baseline sem MRL.")


def table_k() -> None:
    rows = []
    for label in MRL + BASE:
        cfg_path = RES / MODELS[label][1][0] / "precision_experiment_config.json"
        if cfg_path.exists():
            k = json.loads(cfg_path.read_text())["k_by_dataset"]
            rows.append({"Modelo": NAME[label], **{DS[d]: k.get(d) for d in DATASET_ORDER}})
    save_tab(pd.DataFrame(rows), "tab_k_por_modelo", "Número de clusters $k$ escolhido por silhueta (amostra de referência).", "%d")


# ---------------------------------------------------------------- main results: precision curves

def fig_precision_curves(raw: pd.DataFrame) -> None:
    mrl = raw[raw.model.isin(MRL)]
    for metric in METRIC:
        fig, axes = dataset_grid()
        for ax, ds in zip(axes, DATASET_ORDER):
            sub = mrl[mrl.dataset == ds]
            for model in MRL:
                g = sub[sub.model == model].groupby("precision")[metric]
                mean, ci = g.mean(), g.apply(ci95)
                if mean.empty:
                    continue
                ax.plot(mean.index, mean.values, marker=".", ms=3, lw=1.2, color=COLORS[model], label=NAME[model])
                ax.fill_between(mean.index, mean - ci, mean + ci, color=COLORS[model], alpha=0.12, lw=0)
            log2_axis(ax, 2560)
            ax.set_title(DS[ds])
            ax.set_xlabel("Dimensão")
        if metric == "coherence_c_npmi":
            for ax in axes:
                ax.axhline(0, color="k", ls="--", lw=0.6)
        axes[0].set_ylabel(METRIC[metric])
        axes[4].set_ylabel(METRIC[metric])
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.98, 0.08), frameon=False)
        fig.tight_layout()
        save_fig(fig, f"fig_curvas_{metric}")


def table_correlations() -> None:
    path = RES / "precision_stats_corrected" / "precision_tests_all.csv"
    if not path.exists():
        return print("  [skip] testes corrigidos ausentes")
    t = pd.read_csv(path)
    t = t[(t.family == "main") & t.model.isin(MRL)]
    rows = []
    for test, name in (("spearman", "Spearman"), ("wilcoxon_two_sided", "Wilcoxon")):
        for model in MRL:
            row = {"Teste": name, "Modelo": NAME[model]}
            for metric in METRIC:
                g = t[(t.test == test) & (t.model == model) & (t.metric == metric)]
                sig = g[g.p_bh_global < 0.05]
                row[METRIC[metric]] = f"{int((sig.stat > 0).sum())}/{int((sig.stat < 0).sum())}"
            rows.append(row)
    save_tab(pd.DataFrame(rows), "tab_testes_precisao_resumo",
             "Número de conjuntos com efeito significativo da dimensão (positivo/negativo; BH global, $\\alpha=0{,}05$).")
    q = t[(t.model == "Qwen3-Emb-0.6B") & (t.test == "spearman")]
    wide = q.assign(cell=lambda d: d.stat.round(2).astype(str) + np.where(d.p_bh_global < 0.05, "*", ""))
    wide = wide.pivot(index="dataset", columns="metric", values="cell").reindex(DATASET_ORDER)
    wide = wide[list(METRIC)].rename(columns=METRIC).rename(index=DS).reset_index(names="Conjunto")
    save_tab(wide, "tab_spearman_qwen06b",
             "Correlação de Spearman entre dimensão e métrica, Qwen3-Embedding-0.6B (* = significativo após BH).")


# ---------------------------------------------------------------- fixed 64D silhouette

def fig_fixed_dim() -> None:
    base = RES / "fixed_dim_silhouette"
    if not (base / "fixed_dim_silhouette_raw.csv").exists():
        return print("  [skip] silhueta em 64D ausente")
    raw = pd.read_csv(base / "fixed_dim_silhouette_raw.csv")
    sub = raw[raw.model == "Qwen3-Emb-0.6B"]
    fig, axes = dataset_grid()
    for ax, ds in zip(axes, DATASET_ORDER):
        g = sub[sub.dataset == ds].groupby("precision")
        for col, label, color in (("silhouette_native", "Espaço de agrupamento", "#c0392b"),
                                  ("silhouette_fixed64", "Espaço fixo (64D)", "#2471a3")):
            ax.plot(g[col].mean().index, g[col].mean().values, marker=".", color=color, label=label)
        log2_axis(ax, 1024)
        ax.set_title(DS[ds])
        ax.set_xlabel("Dimensão")
    axes[0].set_ylabel("Silhueta (cosseno)")
    axes[4].set_ylabel("Silhueta (cosseno)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.98, 0.15), frameon=False)
    fig.tight_layout()
    save_fig(fig, "fig_silhueta_nativa_vs_64d_qwen06b")

    corr = pd.read_csv(base / "fixed_dim_silhouette_correlations.csv")
    corr = corr[corr.model.isin(MRL)]
    rows = []
    for model in MRL:
        row = {"Modelo": NAME[model]}
        for space, name in (("silhouette_native", "nativa"), ("silhouette_fixed64", "64D")):
            g = corr[(corr.model == model) & (corr.space == space)]
            row[f"rho mediano ({name})"] = g.rho.median()
            row[f"sig. neg. ({name})"] = int(((g.p_bh < 0.05) & (g.rho < 0)).sum())
        rows.append(row)
    save_tab(pd.DataFrame(rows), "tab_silhueta_nativa_vs_64d",
             "Correlação entre dimensão e silhueta medida no espaço de agrupamento e em espaço fixo de 64D.")


# ---------------------------------------------------------------- MRL vs baselines

def fig_low_dim_advantage(folder: str = "baseline_comparison", suffix: str = "") -> pd.DataFrame | None:
    path = RES / folder / "low_dim_advantage_homogeneity.csv"
    if not path.exists():
        print(f"  [skip] {folder} ausente")
        return None
    adv = pd.read_csv(path)
    adv = adv[adv.precision == 64]
    adv["par"] = adv.mrl_model.map(NAME) + " × " + adv.baseline.map(NAME)
    order = [f"{NAME[m]} × {NAME[b]}" for m, bs in PAIRS.items() for b in bs]
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, pair in enumerate(order):
        g = adv[adv.par == pair]
        ax.barh(i, g.mean_advantage.mean(), color="#7f8c8d", alpha=0.6)
        sig = g.p_value_bh < 0.05
        ax.scatter(g.mean_advantage[~sig], [i] * (~sig).sum(), s=12, facecolors="none", edgecolors="k", lw=0.6)
        ax.scatter(g.mean_advantage[sig], [i] * sig.sum(), s=12, color="k")
    ax.axvline(0, color="k", lw=0.8)
    ax.scatter([], [], s=12, color="k", label="conjunto, significativo (BH)")
    ax.scatter([], [], s=12, facecolors="none", edgecolors="k", lw=0.6, label="conjunto, não significativo")
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, color="#7f8c8d", alpha=0.6, label="média dos conjuntos"))
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlabel("Vantagem do MRL a 64D em relação à dimensão nativa ($\\Delta_{64}$, homogeneidade)")
    save_fig(fig, f"fig_vantagem_64d{suffix}")
    summary = adv.groupby("par", sort=False).agg(
        media=("mean_advantage", "mean"), positivos=("mean_advantage", lambda s: int((s > 0).sum())),
        sig_pos=("mean_advantage", lambda s: int(((s > 0) & (adv.loc[s.index, "p_value_bh"] < 0.05)).sum())),
        sig_neg=("mean_advantage", lambda s: int(((s < 0) & (adv.loc[s.index, "p_value_bh"] < 0.05)).sum())),
    ).reindex(order).reset_index()
    summary.columns = ["Par", "$\\Delta_{64}$ médio", "Conjuntos positivos", "Signif. positivos", "Signif. negativos"]
    return summary


def fig_mrl_vs_baseline_curves(raw: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, len(PAIRS), figsize=(11, 3.0), sharey=True)
    macro = raw.groupby(["model", "dataset", "precision"]).homogeneity.mean().groupby(["model", "precision"]).mean()
    present = set(macro.index.get_level_values(0))
    for ax, (mrl, bases) in zip(axes, PAIRS.items()):
        if mrl not in present:
            continue
        ax.plot(macro[mrl].index, macro[mrl].values, color=COLORS[mrl], marker=".", label=NAME[mrl])
        for b, ls in zip(bases, ("--", ":", "-.")):
            if b in present:
                ax.plot(macro[b].index, macro[b].values, color="#555", ls=ls, marker=".", ms=3, label=NAME[b])
        log2_axis(ax, 2560)
        ax.set_title(NAME[mrl])
        ax.set_xlabel("Dimensão")
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    axes[0].set_ylim(0.05, 0.32)
    axes[0].set_ylabel("Homogeneidade\n(média dos 7 conjuntos)")
    fig.tight_layout()
    save_fig(fig, "fig_mrl_vs_baseline_homogeneidade")


def fixed_k_section() -> None:
    rows = []
    for k in (5, 10, 20):
        s = fig_low_dim_advantage(f"baseline_comparison_fixedk{k}_all7", f"_k{k}")
        if s is not None:
            rows.append(s.assign(k=k))
    ref = fig_low_dim_advantage("baseline_comparison", "")
    if ref is not None:
        save_tab(ref, "tab_vantagem_64d", "Vantagem do MRL ao truncar para 64D (diferença de diferenças, homogeneidade).")
    if rows:
        all_k = pd.concat([ref.assign(k="ref.")] + rows) if ref is not None else pd.concat(rows)
        wide = all_k.pivot_table(index="Par", columns="k", values="$\\Delta_{64}$ médio", sort=False).reset_index()
        wide.columns = ["Par"] + [f"k = {c}" if c != "ref." else "k por silhueta" for c in wide.columns[1:]]
        save_tab(wide, "tab_vantagem_64d_por_k", "$\\Delta_{64}$ médio por valor de $k$.")

        raw_k = []
        for k in (5, 10, 20):
            for label in MRL + BASE:
                p = RES / f"precision_experiment_fixedk{k}all_{SLUGS[label]}" / "precision_experiment_raw_runs.csv"
                if p.exists():
                    raw_k.append(pd.read_csv(p).assign(model=label, k_fixed=k))
        if raw_k:
            rk = pd.concat(raw_k)
            native = {m: MODELS[m][2] for m in MRL + BASE}
            rk = rk[rk.precision.isin([32, 64, 128, 256]) | (rk.precision == rk.model.map(native))]
            rk["nivel"] = np.where(rk.precision == rk.model.map(native), "nativa", rk.precision.astype(str) + "D")
            m = rk.groupby(["k_fixed", "model", "nivel", "dataset"]).homogeneity.mean().groupby(["k_fixed", "model", "nivel"]).mean()
            out = m.unstack("nivel")[["32D", "64D", "128D", "256D", "nativa"]].reset_index()
            out["model"] = out.model.map(NAME)
            out = out.rename(columns={"k_fixed": "k", "model": "Modelo"})
            save_tab(out, "tab_homogeneidade_k_fixo", "Homogeneidade média (7 conjuntos) com $k$ fixo.")


# ---------------------------------------------------------------- k stability, sample size

def k_stability() -> None:
    path = RES / "k_stability" / "k_stability_summary.csv"
    if not path.exists():
        return print("  [skip] estabilidade de k ausente")
    s = pd.read_csv(path)
    s = s[s.model.isin(MRL + BASE)]
    mat = s.pivot(index="model", columns="dataset", values="same_as_ref").reindex(index=MRL + BASE, columns=DATASET_ORDER)
    kref = s.pivot(index="model", columns="dataset", values="k_ref").reindex(index=MRL + BASE, columns=DATASET_ORDER)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(mat.values, cmap="Greens", vmin=0, vmax=10)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat.values[i, j]):
                color = "white" if mat.values[i, j] >= 7 else "black"
                ax.text(j, i, f"{int(mat.values[i, j])}\n(k={int(kref.values[i, j])})", ha="center", va="center",
                        fontsize=6.5, color=color)
    ax.set_xticks(range(len(DATASET_ORDER)), [DS[d] for d in DATASET_ORDER], rotation=45, ha="right")
    ax.set_yticks(range(len(mat.index)), [NAME[m] for m in mat.index])
    ax.grid(False)
    ax.axhline(len(MRL) - 0.5, color="k", lw=1.2)
    fig.colorbar(im, ax=ax, label="Amostras (de 10) com o mesmo $k$ da referência")
    save_fig(fig, "fig_estabilidade_k")
    out = s.assign(Modelo=s.model.map(NAME), Conjunto=s.dataset.map(DS))[
        ["Modelo", "Conjunto", "k_ref", "k_mode", "same_as_ref", "within_1_of_ref", "k_min", "k_max", "silhouette_gap_median"]]
    out.columns = ["Modelo", "Conjunto", "k ref.", "k moda", "iguais", "a ±1", "k mín.", "k máx.", "perda de silhueta (mediana)"]
    save_tab(out, "tab_estabilidade_k", "Estabilidade do $k$ escolhido por silhueta nas 10 amostras experimentais.")


def sample_size(raw: pd.DataFrame) -> None:
    frames = []
    for label in MRL + BASE:
        p = RES / f"precision_experiment_maxdocs1000_{SLUGS[label]}" / "precision_experiment_raw_runs.csv"
        if p.exists():
            frames.append(pd.read_csv(p).assign(model=label, n=1000))
    if not frames:
        return print("  [skip] experimento de tamanho de amostra ausente")
    big = pd.concat(frames)
    models = list(big.model.unique())
    both = pd.concat([raw[raw.model.isin(models)].assign(n=300), big])
    for metric in ("homogeneity", "coherence_c_npmi", "silhouette"):
        for model in models:
            fig, axes = dataset_grid()
            for ax, ds in zip(axes, DATASET_ORDER):
                for n, ls in ((300, "-"), (1000, "--")):
                    g = both[(both.model == model) & (both.dataset == ds) & (both.n == n)].groupby("precision")[metric].mean()
                    if not g.empty:
                        ax.plot(g.index, g.values, ls=ls, marker=".", color=COLORS.get(model, "C0"), label=f"{n} documentos")
                log2_axis(ax, 2560)
                ax.set_title(DS[ds])
                ax.set_xlabel("Dimensão")
            axes[0].set_ylabel(METRIC[metric])
            axes[4].set_ylabel(METRIC[metric])
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.98, 0.15), frameon=False)
            fig.tight_layout()
            save_fig(fig, f"fig_amostra_{SLUGS[model]}_{metric}")

    rows = []
    for (model, n, ds), g in both.groupby(["model", "n", "dataset"]):
        for metric in ("homogeneity", "coherence_c_npmi", "silhouette"):
            rho, p = spearmanr(g.precision, g[metric]) if g[metric].nunique() > 1 else (np.nan, np.nan)
            rows.append({"model": model, "n": n, "dataset": ds, "metric": metric, "rho": rho, "p": p,
                         "k": int(g.k.iloc[0])})
    corr = pd.DataFrame(rows)
    wide = corr.pivot_table(index=["model", "dataset", "metric"], columns="n", values="rho").reset_index()
    wide["model"] = wide.model.map(NAME)
    wide["dataset"] = wide.dataset.map(DS)
    wide["metric"] = wide.metric.map(METRIC)
    wide.columns = ["Modelo", "Conjunto", "Métrica", "rho (300)", "rho (1000)"]
    save_tab(wide, "tab_amostra_spearman", "Correlação entre dimensão e métrica com amostras de 300 e 1000 documentos.")
    ks = corr.pivot_table(index=["model", "dataset"], columns="n", values="k").reset_index()
    ks.columns = ["Modelo", "Conjunto", "k (300)", "k (1000)"]
    ks["Modelo"] = ks.Modelo.map(NAME)
    ks["Conjunto"] = ks.Conjunto.map(DS)
    save_tab(ks, "tab_amostra_k", "$k$ escolhido com amostras de 300 e 1000 documentos.", "%d")


def fig_k_search_hatebr() -> None:
    curves = {"mxbai-large": "mxbai", "bge-large-en-v1.5": "bge_large_en", "Qwen3-Emb-0.6B": "qwen0_6b"}
    colors = {"mxbai-large": "#c0392b", "bge-large-en-v1.5": "#e67e22", "Qwen3-Emb-0.6B": "#2471a3"}
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for label, slug in curves.items():
        path = RES / f"precision_experiment_renorm_{slug}" / "precision_experiment_k_search.csv"
        if not path.exists():
            return print(f"  [skip] busca de k ausente: {slug}")
        d = pd.read_csv(path)
        d = d[d.dataset == "hatebr"].sort_values("k")
        best = d.loc[d.silhouette.idxmax()]
        ax.plot(d.k, d.silhouette, marker=".", ms=4, color=colors[label], label=f"{label} ($k = {int(best.k)}$)")
        ax.scatter([best.k], [best.silhouette], s=45, color=colors[label], edgecolors="k", zorder=3)
    ax.set_xlabel("Número de grupos $k$")
    ax.set_ylabel("Silhueta (cosseno)")
    ax.set_xlim(1, 31)
    ax.legend(frameon=False)
    save_fig(fig, "fig_k_silhueta_hatebr")


def fig_fluxo() -> None:
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 70)
    ax.axis("off")
    ax.grid(False)
    w, h = 21, 13

    def box(x, y, text, fc="#ecf0f1", ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc=fc, ec="#555", lw=0.9, ls=ls))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7, linespacing=1.25)

    def arrow(p, q, ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#333", ls=ls))

    xs = [2, 26.5, 51, 75.5]
    y1, y2, y3 = 50, 26, 3
    row1 = ["Conjunto\nde dados", "Amostra estratificada\n(300 docs,\n10 sementes)", "Embedding na\ndimensão\nnativa $D$",
            "Corte nas $d$ primeiras\ncomponentes +\nrenormalização"]
    row2 = ["k-means\n($k$ fixo)", "Palavras-chave\n(top-4 por grupo)", "Métricas de\navaliação", "Testes\nestatísticos"]
    fills = ["#ecf0f1"] * 3 + ["#d6eaf8"]
    for x, t, fc in zip(xs, row1, fills):
        box(x, y1, t, fc)
    for i, (x, t) in enumerate(zip(xs, row2)):
        box(x, y2, t, "#d6eaf8" if i < 3 else "#ecf0f1")
    for i in range(3):
        arrow((xs[i] + w + 0.6, y1 + h / 2), (xs[i + 1] - 0.6, y1 + h / 2))
        arrow((xs[i] + w + 0.6, y2 + h / 2), (xs[i + 1] - 0.6, y2 + h / 2))
    ymid = (y1 + y2 + h) / 2
    ax.plot([xs[3] + w / 2, xs[3] + w / 2, xs[0] + w / 2], [y1 - 0.6, ymid, ymid], color="#333", lw=0.9)
    arrow((xs[0] + w / 2, ymid), (xs[0] + w / 2, y2 + h + 0.6))
    ax.annotate("calculado uma vez,\nguardado em disco", (xs[2] + w / 2, y1 + h + 1.2), ha="center", va="bottom",
                fontsize=6.5, style="italic", color="#444")

    # destaque do laço sobre as dimensões
    loop = dict(fill=False, ec="#2471a3", lw=1.1, ls="--")
    ax.add_patch(FancyBboxPatch((xs[3] - 1.5, y1 - 1.5), w + 3, h + 3, boxstyle="round,pad=0.3,rounding_size=2", **loop))
    ax.add_patch(FancyBboxPatch((xs[0] - 1.5, y2 - 1.5), 3 * w + 2 * (xs[1] - xs[0] - w) + 3, h + 3,
                                boxstyle="round,pad=0.3,rounding_size=2", **loop))
    ax.text(xs[1] + w / 2 + 12, y2 - 3.2, "repetido para cada dimensão $d$ da grade (16 a $D$)", ha="center",
            va="top", fontsize=7, color="#2471a3")

    box(xs[0], y3, "Escolha de $k$: silhueta,\n$k = 2$ a $30$, amostra de\nreferência (semente 999)", "#ffffff", "--")
    arrow((xs[0] + w / 2, y3 + h + 0.6), (xs[0] + w / 2, y2 - 1.2), ls="--")
    save_fig(fig, "fig_fluxo")


# ---------------------------------------------------------------- conceptual figures for chapter 2

def _concept_axes(width: float, height: float, xlim: float, ylim: float) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, xlim)
    ax.set_ylim(0, ylim)
    ax.axis("off")
    ax.grid(False)
    return fig, ax


def _box(ax: plt.Axes, x: float, y: float, w: float, h: float, text: str, fc: str = "#ecf0f1", fs: float = 7) -> None:
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#555", lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25)


def _arrow(ax: plt.Axes, p: tuple[float, float], q: tuple[float, float]) -> None:
    from matplotlib.patches import FancyArrowPatch

    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#333"))


def fig_cap2_embedding() -> None:
    fig, ax = _concept_axes(6.4, 2.3, 100, 38)
    tokens = ["[início]", "o", "jogo", "foi", "adiado", "[fim]"]
    xs = np.linspace(4, 34, len(tokens))
    for x, t in zip(xs, tokens):
        ax.text(x, 35, t, ha="center", va="center", fontsize=6.5, family="monospace")
        _arrow(ax, (x, 32.5), (x, 27.5))
    _box(ax, 1.5, 17, 35, 9, "Modelo Transformer\n(camadas de atenção)", "#d6eaf8")
    for x in xs:
        _arrow(ax, (x, 16.2), (x, 11.5))
        ax.add_patch(plt.Rectangle((x - 1.6, 3), 3.2, 8, fc="#fdebd0", ec="#555", lw=0.6))
    ax.text(19, 0.8, "um vetor por token", ha="center", fontsize=6.5, style="italic", color="#444")
    _arrow(ax, (37, 7), (46, 7))
    _box(ax, 47, 1, 21, 12, "Agregação\n(CLS, média ou\núltimo token)", "#d6eaf8")
    _arrow(ax, (69, 7), (75, 7))
    for i in range(8):
        ax.add_patch(plt.Rectangle((76 + i * 2.6, 3), 2.6, 8, fc="#abebc6", ec="#555", lw=0.6))
    ax.text(86.4, 14, "vetor do documento\n($D$ componentes, norma 1)", ha="center", va="bottom", fontsize=6.5)
    save_fig(fig, "fig_cap2_embedding")


def fig_cap2_prefixos() -> None:
    fig, ax = _concept_axes(6.4, 2.6, 100, 42)
    x0, width, y = 4, 92, 27
    cells = 32
    cw = width / cells
    shades = ["#1f618d", "#2e86c1", "#5dade2", "#aed6f1", "#d6eaf8"]
    bounds = [1, 2, 4, 8, 16, 32]
    for i in range(cells):
        level = next(j for j, b in enumerate(bounds[1:]) if i < b)
        ax.add_patch(plt.Rectangle((x0 + i * cw, y), cw, 6, fc=shades[level], ec="white", lw=0.4))
    labels = ["$d_1$", "$d_2$", "$d_3$", "$d_4$", "$D$"]
    for j, (b, lab) in enumerate(zip(bounds[1:], labels)):
        xe = x0 + b * cw
        yb = y - 2.5 - 3.2 * j
        ax.plot([x0, x0, xe, xe], [y - 0.8, yb, yb, y - 0.8], color="#333", lw=0.7)
        ax.text(xe + 0.8, yb, lab, va="center", fontsize=7)
    ax.text(50, y + 8.5, "prefixos aninhados de um mesmo vetor: $d_1 < d_2 < d_3 < d_4 < D$", ha="center", fontsize=7)
    ax.text(50, 1.2, "Treino MRL: a perda é calculada em cada prefixo, e todos são treinados para representar o texto.\n"
            "Uso: cortar o vetor nas $d$ primeiras componentes e renormalizar; não há projeção nem novo treino.",
            ha="center", va="bottom", fontsize=6.5, linespacing=1.4)
    save_fig(fig, "fig_cap2_prefixos")


def fig_cap2_topicos() -> None:
    fig, ax = _concept_axes(6.4, 2.4, 100, 36)
    _box(ax, 1, 12, 15, 12, "Documentos", "#ecf0f1")
    _arrow(ax, (17, 18), (21, 18))
    _box(ax, 22, 12, 16, 12, "Embeddings\n(modelo de\nembedding)", "#d6eaf8")
    _arrow(ax, (39, 18), (43, 18))
    rng = np.random.default_rng(3)
    centers = [(50, 26), (60, 12), (66, 27)]
    colors = ["#c0392b", "#2471a3", "#27ae60"]
    for (cx, cy), c in zip(centers, colors):
        pts = rng.normal((cx, cy), (2.2, 2.0), size=(14, 2))
        ax.scatter(pts[:, 0], pts[:, 1], s=6, color=c)
    ax.text(58, 2.5, "agrupamento\n(k-means, HDBSCAN)", ha="center", fontsize=6.5)
    _arrow(ax, (73, 18), (77, 18))
    _box(ax, 78, 6, 21, 24, "Tópico 1: jogo,\ntime, gol\n\nTópico 2: vacina,\ncasos, saúde\n\nTópico 3: ...", "#fdebd0", 6.5)
    ax.text(88.5, 1.5, "palavras-chave por grupo", ha="center", fontsize=6.5, style="italic", color="#444")
    save_fig(fig, "fig_cap2_topicos")


def copy_to_overleaf() -> None:
    import shutil

    dest = RES / "tcc" / "latex" / "figuras"
    dest.mkdir(parents=True, exist_ok=True)
    names = ["fig_fluxo", "fig_estabilidade_k", "fig_curvas_silhouette", "fig_curvas_homogeneity",
             "fig_curvas_coherence_c_npmi", "fig_silhueta_nativa_vs_64d_qwen06b", "fig_mrl_vs_baseline_homogeneidade",
             "fig_vantagem_64d", "fig_amostra_qwen0_6b_homogeneity", "fig_k_silhueta_hatebr",
             "fig_cap2_embedding", "fig_cap2_prefixos",
             "fig_cap2_topicos"]
    for name in names:
        src = FIG / f"{name}.pdf"
        if src.exists():
            shutil.copy2(src, dest / src.name)
        else:
            print(f"  [skip] {name}.pdf ausente")
    print(f"[tcc] figuras copiadas -> {dest}")


# ---------------------------------------------------------------- LaTeX tables (tabular bodies)

TEX = RES / "tcc" / "latex" / "tabelas"
DSH = {
    "recognasumm_train": r"\makecell{Recogna\\Summ}", "hatebr": "HateBR", "reddit_toxicity": r"\makecell{Reddit\\BR}",
    "offcombr2": r"\makecell{OffCom\\BR-2}", "offcombr3": r"\makecell{OffCom\\BR-3}",
    "multieurlex_pt": r"\makecell{Multi\\EURLEX}", "reuters21578": r"\makecell{Reuters\\21578}",
}
METRIC_ORDER = ["homogeneity", "coherence_c_npmi", "coherence_c_v", "silhouette", "topic_diversity"]
METRIC_HEAD = ["Homog.", "$C_{NPMI}$", "$C_V$", "Silhueta", "Diversidade"]
# smallest truncation dimension stated in each model's documentation (n.i. = not stated)
MIN_MRL_DIM = {"Qwen3-Emb-0.6B": "32", "Qwen3-Emb-4B": "32", "jina-v3": "32", "nomic-v1.5": "64",
               "granite-311m": "128", "snowflake-m-v1.5": "256", "mxbai-large": "n.i."}
CRITERIO = {"nomic-v1": "mesma arquitetura, sem MRL", "snowflake-m-v1": "mesma arquitetura, sem MRL",
            "Qwen3-0.6B (raw)": "mesmo modelo, sem treino de embedding", "Qwen3-4B (raw)": "mesmo modelo, sem treino de embedding"}


def num(x: float, nd: int = 3, sign: bool = False) -> str:
    if x is None or pd.isna(x):
        return "--"
    x = 0.0 if round(float(x), nd) == 0 else float(x)
    s = f"{x:+.{nd}f}" if sign and x != 0 else f"{x:.{nd}f}"
    return s.replace("-", "$-$").replace(".", ",")


def thousands(n: int) -> str:
    return f"{int(n):,}".replace(",", r"\,")


def tex_escape(s: str) -> str:
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


def write_tex(name: str, colspec: str, header: list[str], rows: list[list[str]], rules: set[int] = frozenset(),
              note: str | None = None) -> None:
    lines = [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", *header, r"\midrule"]
    for i, r in enumerate(rows):
        if i in rules:
            lines.append(r"\midrule")
        lines.append(r if isinstance(r, str) else " & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines += [r"\par\smallskip", r"\begin{minipage}{\linewidth}\footnotesize\raggedright", note, r"\end{minipage}"]
    (TEX / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  tex: {name}")


def row_head(cols: list[str]) -> str:
    return " & ".join(cols) + r" \\"


def tex_datasets() -> None:
    eda = RES / "eda"
    length = pd.read_csv(eda / "eda_length_stats.csv")
    labels = pd.read_csv(eda / "eda_label_stats.csv").drop_duplicates("key")
    df = length[length.used_in_experiment].merge(labels[["key", "n_classes", "majority_share"]], on="key")
    df = df.set_index("key").loc[DATASET_ORDER].reset_index()
    rows = [[DS[r.key], r.language, thousands(r.n_docs), num(r.tokens_mean, 1), thousands(r.tokens_median),
             num(r.pct_docs_over_512_tokens, 1), str(int(r.n_classes)), num(100 * r.majority_share, 1)]
            for r in df.itertuples()]
    head = row_head(["Conjunto", "Idioma", "Documentos", r"\makecell{Tokens\\(média)}", r"\makecell{Tokens\\(mediana)}",
                     r"\makecell{$>$ 512\\tokens (\%)}", "Classes", r"\makecell{Classe\\major. (\%)}"])
    write_tex("tab_conjuntos", "llrrrrrr", [head], rows)


def tex_models() -> None:
    def instr(label: str) -> str:
        if label == "jina-v3":
            return r"\texttt{separation}"
        p = MODEL_INFO[label][2]
        return "--" if p == "não" else rf"\texttt{{{p}}}"

    rows = []
    for label in MRL + BASE:
        _, pooling, _, lang = MODEL_INFO[label]
        rows.append([NAME[label], thousands(MODELS[label][2]), pooling.replace(" (API própria)", ""), instr(label), lang,
                     MIN_MRL_DIM.get(label, "--")])
    head = row_head(["Modelo", "Dim.", r"\textit{Pooling}", "Instrução", "Idioma", r"\makecell{Menor dim.\\MRL indicada}"])
    note = ("Dim.: dimensão nativa. Instrução: prefixo acrescentado ao texto ou, no jina-v3, adaptador de tarefa "
            "usado para agrupamento. Menor dim. MRL indicada: menor dimensão de corte citada na documentação do modelo "
            "(n.i.: não informada). Os identificadores no Hugging Face estão na Tabela~\\ref{tab:ap-ids-modelos}.")
    write_tex("tab_modelos", "lrllll", [head], rows, {len(MRL)}, note)


def tex_model_ids() -> None:
    rows = [[NAME[m], rf"\texttt{{{MODEL_INFO[m][0]}}}"] for m in MRL + BASE]
    write_tex("tab_ids_modelos", "ll", [row_head(["Modelo", "Identificador no Hugging Face"])], rows, {len(MRL)})


def tex_pairs() -> None:
    rows = []
    for m, bases in PAIRS.items():
        for j, b in enumerate(bases):
            rows.append([NAME[m] if j == 0 else "", NAME[b], CRITERIO.get(b, "tamanho e idioma semelhantes")])
    write_tex("tab_pares", "lll", [row_head(["Modelo MRL", "Modelo sem MRL", "Critério"])], rows)


def tex_k() -> None:
    rows = []
    for label in MRL + BASE:
        k = json.loads((RES / MODELS[label][1][0] / "precision_experiment_config.json").read_text())["k_by_dataset"]
        cells = []
        for d in DATASET_ORDER:
            c = str(k[d]) + (r"$^\dagger$" if k[d] == 30 else "")
            cells.append(rf"\textit{{{c}}}" if d == "hatebr" and k[d] > 10 else c)
        rows.append([NAME[label], *cells])
    write_tex("tab_k_por_modelo", "l" + "c" * 7, [row_head(["Modelo", *[DSH[d] for d in DATASET_ORDER]])], rows, {len(MRL)})


def _tests() -> pd.DataFrame:
    t = pd.read_csv(RES / "precision_stats_corrected" / "precision_tests_all.csv")
    return t[t.family == "main"]


def tex_spearman_qwen() -> None:
    t = _tests()
    t = t[(t.model == "Qwen3-Emb-0.6B") & (t.test == "spearman")].set_index(["dataset", "metric"])
    rows = []
    for d in DATASET_ORDER:
        cells = []
        for m in METRIC_ORDER:
            r = t.loc[(d, m)] if (d, m) in t.index else None
            cells.append("--" if r is None or pd.isna(r.stat) else num(r.stat, 2) + ("*" if r.p_bh_global < 0.05 else ""))
        rows.append([DS[d], *cells])
    write_tex("tab_spearman_qwen06b", "lccccc", [row_head(["Conjunto", *METRIC_HEAD])], rows)


def tex_tests_summary() -> None:
    t = _tests()
    t = t[t.model.isin(MRL)]
    rows, rules = [], set()
    for test, title in (("spearman", "Spearman (dimensão $\\times$ métrica)"),
                        ("wilcoxon_two_sided", "Wilcoxon (16D $\\times$ dimensão nativa)")):
        if rows:
            rules.add(len(rows))
        rows.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{title}}}}} \\")
        for model in MRL:
            cells = []
            for m in METRIC_ORDER:
                sig = t[(t.test == test) & (t.model == model) & (t.metric == m) & (t.p_bh_global < 0.05)]
                cells.append(f"{int((sig.stat > 0).sum())}/{int((sig.stat < 0).sum())}")
            rows.append([NAME[model], *cells])
    write_tex("tab_testes_precisao_resumo", "lccccc", [row_head(["Modelo", *METRIC_HEAD])], rows, rules)


def tex_fixed_dim() -> None:
    corr = pd.read_csv(RES / "fixed_dim_silhouette" / "fixed_dim_silhouette_correlations.csv")
    rows = []
    for model in MRL + ["nomic-v1"]:
        cells = [NAME[model]]
        for space in ("silhouette_native", "silhouette_fixed64"):
            g = corr[(corr.model == model) & (corr.space == space)]
            sig = g[g.p_bh < 0.05]
            cells += [num(g.rho.median(), 2), f"{int((sig.rho > 0).sum())}/{int((sig.rho < 0).sum())}"]
        rows.append(cells)
    head = [r" & \multicolumn{2}{c}{Espaço de agrupamento} & \multicolumn{2}{c}{Espaço fixo (64D)} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            row_head(["Modelo", r"$\rho$ mediano", r"signif. (+/$-$)", r"$\rho$ mediano", r"signif. (+/$-$)"])]
    write_tex("tab_silhueta_nativa_vs_64d", "lcccc", head, rows, {len(MRL)})


def tex_examples() -> None:
    q = pd.read_csv(RES / "qualitative_clusters" / "qualitative_clusters.csv")
    q = q[q.model == "Qwen/Qwen3-Embedding-0.6B"]

    def fmt_rows(ds: str, prec: int, pick=None) -> list[list[str]]:
        g = q[(q.dataset == ds) & (q.precision == prec)].sort_values("size", ascending=False)
        if pick is not None:
            g = pick(g)
        out = []
        for r in g.itertuples():
            kw = ", ".join(w.strip() for w in r.keywords.split(" - "))
            cat = tex_escape(r.top_category)
            cat = rf"\texttt{{{cat}}}" if ds == "reuters21578" else cat
            out.append([f"{prec}D", str(r.size), rf"\textit{{{tex_escape(kw)}}}", f"{cat} ({100 * r.top_category_share:.0f}\\%)"])
        return out

    def reuters_pick(g: pd.DataFrame) -> pd.DataFrame:
        earn = g[g.top_category == "earn"].head(2)
        return pd.concat([earn, g[g.top_category == "crude"].head(1), g[g.top_category == "acq"].head(1)])

    rows, rules = [], set()
    blocks = [("(a) RecognaSumm, $k = 5$", [("recognasumm_train", 16, None), ("recognasumm_train", 1024, None)]),
              ("(b) HateBR, $k = 2$", [("hatebr", 1024, None)]),
              ("(c) Reuters-21578, $k = 10$ (grupos selecionados)", [("reuters21578", 32, reuters_pick),
                                                                       ("reuters21578", 1024, reuters_pick)])]
    for title, parts in blocks:
        if rows:
            rules.add(len(rows))
        rows.append(rf"\multicolumn{{4}}{{l}}{{\textbf{{{title}}}}} \\")
        for ds, prec, pick in parts:
            rows += fmt_rows(ds, prec, pick)
    head = row_head(["Dim.", "Tam.", "Palavras-chave", "Categoria predominante"])
    write_tex("tab_exemplos", r"rr>{\raggedright\arraybackslash}p{6.6cm}>{\raggedright\arraybackslash}p{3.6cm}",
              [head], rows, rules)


def _pair_label(m: str, b: str) -> str:
    return rf"{NAME[m]} $\times$ {NAME[b]}"


def _advantage(folder: str) -> pd.DataFrame:
    adv = pd.read_csv(RES / folder / "low_dim_advantage_homogeneity.csv")
    return adv[adv.precision == 64]


def tex_advantage() -> None:
    adv = _advantage("baseline_comparison")
    by_k = [_advantage(f"baseline_comparison_fixedk{k}_all7") for k in (5, 10, 20)]
    rows = []
    for m, bases in PAIRS.items():
        for b in bases:
            g = adv[(adv.mrl_model == m) & (adv.baseline == b)]
            sig = g.p_value_bh < 0.05
            cells = [rf"\makecell[l]{{{NAME[m]} $\times$\\{NAME[b]}}}", _signed(g.mean_advantage.mean()),
                     str(int((g.mean_advantage > 0).sum())),
                     f"{int((sig & (g.mean_advantage > 0)).sum())} / {int((sig & (g.mean_advantage < 0)).sum())}"]
            cells += [_signed(a[(a.mrl_model == m) & (a.baseline == b)].mean_advantage.mean()) for a in by_k]
            rows.append(cells)
    head = [r" & \multicolumn{3}{c}{$k$ por silhueta} & \multicolumn{3}{c}{$k$ fixo} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            row_head(["Par", r"$\Delta_{64}$", r"\makecell{Conj.\\$> 0$}", r"\makecell{Signif.\\$+$ / $-$}",
                      "$k = 5$", "$k = 10$", "$k = 20$"])]
    write_tex("tab_vantagem_64d", "lcccccc", head, rows)


THEMATIC = ["recognasumm_train", "multieurlex_pt", "reuters21578"]


def _rho_homog(folders: list[str], datasets: list[str]) -> dict[str, float]:
    frames = [pd.read_csv(RES / f / RAW) for f in folders if (RES / f / RAW).exists()]
    if not frames:
        return {}
    d = pd.concat(frames)
    return {ds: spearmanr(g.precision, g.homogeneity).statistic for ds, g in d.groupby("dataset") if ds in datasets}


def _delta_signs(folder: str, pairs: list[tuple[str, str]], dataset: str | None = None) -> list[float]:
    return [_adv_mean(folder, m, b, dataset) for m, b in pairs]


def _agree(a: list[float], b: list[float]) -> str:
    ok = [np.sign(round(x, 3)) == np.sign(round(y, 3)) for x, y in zip(a, b) if not (pd.isna(x) or pd.isna(y))]
    return f"{sum(ok)}/{len(ok)}"


def tex_robustness() -> None:
    """Summary of the robustness checks: does the sign of the main findings survive each variation?"""
    pairs = [(m, b) for m, bases in PAIRS.items() for b in bases]
    qwen_pairs = [p for p in pairs if p[0].startswith("Qwen3-Emb")]
    rows = []

    def rho_rows(check: str, ref: str, slugs: list[str], datasets: list[str]) -> tuple[list[float], list[float]]:
        a, b = [], []
        for s in slugs:
            ra = _rho_homog([f"precision_experiment_{ref}_{s}"], datasets)
            rb = _rho_homog([f"precision_experiment_{check}_{s}"], datasets)
            for ds in datasets:
                if ds in ra and ds in rb:
                    a.append(ra[ds])
                    b.append(rb[ds])
        return a, b

    all_slugs = [SLUGS[m] for m in MRL + BASE]
    k10_slugs = [SLUGS[m] for m in MRL + BASE if (RES / f"precision_experiment_maxdocs1000_fixedk10_{SLUGS[m]}").exists()]

    a, b = rho_rows("maxdocs1000", "renorm", all_slugs, THEMATIC)
    rows.append(["1000 documentos, $k$ por silhueta", str(len(all_slugs)), _agree(a, b),
                 _agree(_delta_signs("baseline_comparison", pairs), _delta_signs("baseline_comparison_maxdocs1000", pairs))])
    a, b = rho_rows("maxdocs1000_fixedk10", "fixedk10all", k10_slugs, THEMATIC)
    rows.append(["1000 documentos, $k = 10$", str(len(k10_slugs)), _agree(a, b),
                 _agree(_delta_signs("baseline_comparison_fixedk10_all7", pairs),
                        _delta_signs("baseline_comparison_maxdocs1000_fixedk10", pairs))])
    a, b = [], []
    for m in MRL + BASE:
        ra = _rho_homog([f"precision_experiment_renorm_{SLUGS[m]}"], THEMATIC)
        rb = _rho_homog(ORIGINAL[m], THEMATIC)
        for ds in THEMATIC:
            if ds in ra and ds in rb:
                a.append(ra[ds])
                b.append(rb[ds])
    rows.append(["Sem renormalização após o corte", "15", _agree(a, b),
                 _agree(_delta_signs("baseline_comparison", pairs), _delta_signs("baseline_comparison_original", pairs))])
    a, b = rho_rows("noticia", "renorm", all_slugs, ["recognasumm_train"])
    rows.append([r"Notícia completa (só RecognaSumm)", "15", _agree(a, b),
                 _agree(_delta_signs("baseline_comparison", pairs, "recognasumm_train"),
                        _delta_signs("baseline_comparison_noticia", pairs, "recognasumm_train"))])
    a, b = rho_rows("instr", "renorm", ["qwen0_6b", "qwen4b"], THEMATIC)
    rows.append(["Instrução de agrupamento (Qwen3-Embedding)", "2", _agree(a, b),
                 _agree(_delta_signs("baseline_comparison", qwen_pairs), _delta_signs("baseline_comparison_instr", qwen_pairs))])
    s = pd.read_csv(RES / "extra_gold" / "extra_gold_summary.csv")
    s = s[(s.config == "renorm") & s.dataset.isin(["multieurlex_pt", "reuters21578"])]
    w = s.pivot_table(index=["model", "dataset"], columns="metric", values="rho")
    dd = pd.read_csv(RES / "extra_gold" / "extra_gold_delta64.csv")
    dd = dd[(dd.config == "renorm") & dd.dataset.isin(["multieurlex_pt", "reuters21578"])]
    dw = dd.pivot_table(index=["mrl_model", "dataset"], columns="metric", values="delta64")
    rows.append(["Pureza multirrótulo (MultiEURLEX e Reuters)", "15", _agree(list(w.homogeneity), list(w.purity_multilabel)),
                 _agree(list(dw.homogeneity), list(dw.purity_multilabel))])
    head = row_head(["Verificação", "Modelos", r"\makecell{$\rho$ (homog.) com\\o mesmo sinal}",
                     r"\makecell{$\Delta_{64}$ com\\o mesmo sinal}"])
    write_tex("tab_robustez", r">{\raggedright\arraybackslash}p{7.0cm}ccc", [head], rows)


def tex_homog_fixed_k() -> None:
    h = pd.read_csv(TAB / "tab_homogeneidade_k_fixo.csv")
    cols = ["32D", "64D", "128D", "256D", "nativa"]
    head = row_head(["Modelo", *cols[:-1], "Nativa"])
    order = [NAME[m] for m in MRL + BASE]

    def block(k: int) -> list[list[str]]:
        g = h[h.k == k].set_index("Modelo").loc[order]
        best = g[cols].max()
        return [[name, *[rf"\textbf{{{num(g.loc[name, c])}}}" if g.loc[name, c] == best[c] else num(g.loc[name, c])
                         for c in cols]] for name in order]

    write_tex("tab_homogeneidade_k10", "lccccc", [head], block(10), {len(MRL)})
    rows, rules = [], set()
    for k in (5, 20):
        if rows:
            rules.add(len(rows))
        rows.append(rf"\multicolumn{{6}}{{l}}{{\textit{{$k = {k}$}}}} \\")
        rows += block(k)
    write_tex("tab_homogeneidade_k5_k20", "lccccc", [head], rows, rules)


def tex_retention() -> None:
    h = pd.read_csv(TAB / "tab_homogeneidade_k_fixo.csv")
    g = h[h.k == 10].set_index("Modelo").loc[[NAME[m] for m in MRL + BASE]]
    cols = ["32D", "64D", "128D", "256D"]
    rows = [[name, *[num(100 * g.loc[name, c] / g.loc[name, "nativa"], 1) for c in cols]] for name in g.index]
    write_tex("tab_retencao_k10", "lcccc", [row_head(["Modelo", *cols])], rows, {len(MRL)})


def tex_raw_silhouette() -> None:
    d = pd.read_csv(RES / "baseline_comparison" / "silhouette_diagnostics.csv")
    d = d[d.k == 2].groupby("model").mean(numeric_only=True)
    order = ["Qwen3-0.6B (raw)", "Qwen3-4B (raw)", "Qwen3-Emb-0.6B", "Qwen3-Emb-4B", "bge-m3", "multilingual-e5-large",
             "nomic-v1", "nomic-v1.5"]
    rows = [[NAME[m], num(d.loc[m, "mean_pairwise_cosine"], 2), num(100 * d.loc[m, "top3_dim_energy_share"], 1),
             num(d.loc[m, "silhouette"], 2), num(d.loc[m, "silhouette_centered"], 2), num(d.loc[m, "silhouette_zscore"], 2),
             num(d.loc[m, "homogeneity"], 2)] for m in order]
    head = [r" & & & \multicolumn{3}{c}{Silhueta ($k = 2$)} & \\", r"\cmidrule(lr){4-6}",
            row_head(["Modelo", r"\makecell{Cosseno\\médio}", r"\makecell{Energia nas 3\\maiores dim. (\%)}",
                      "original", r"\makecell{após\\centrar}", r"\makecell{após\\padronizar}", "Homog."])]
    write_tex("tab_silhueta_crus", "lcccccc", head, rows, {2})


def tex_saturation() -> None:
    m = pd.read_csv(RES / "baseline_comparison" / "means_by_model_dataset_precision.csv")
    thematic = ["recognasumm_train", "multieurlex_pt", "reuters21578"]
    rows = []
    for model in MRL:
        cells = [NAME[model]]
        for ds in thematic:
            h = m[(m.model == model) & (m.dataset == ds)].set_index("precision").homogeneity.sort_index()
            lo, hi = h.iloc[0], h.max()
            cells.append(str(int(h[h >= lo + 0.9 * (hi - lo)].index.min())))
        rows.append(cells)
    write_tex("tab_saturacao", "lccc", [row_head(["Modelo", *[DSH[d] for d in thematic]])], rows)


def eurovoc_label(label: str) -> str:
    code, _, name = label.partition(" ")
    return tex_escape(f"{code} {name.capitalize()}")


def tex_eurlex() -> None:
    s = pd.read_csv(RES / "eda" / "eurlex_inicio_resumo.csv")
    docs = pd.read_csv(RES / "eda" / "eurlex_inicio_docs.csv")
    main, rest = s[(s.primary_label != "Todos") & (s.n >= 10)], s[(s.primary_label != "Todos") & (s.n < 10)]
    total = s[s.primary_label == "Todos"].iloc[0]

    def row(label: str, r) -> list[str]:
        return [label, thousands(r.n), thousands(r.title_tokens_median), num(r.title_in_window_pct, 1),
                num(r.article_in_window_pct, 1)]

    rows = [row(eurovoc_label(r.primary_label), r) for r in main.itertuples()]
    d_rest = docs[docs.primary_label.isin(rest.primary_label)]
    rest_row = pd.Series({"n": len(d_rest), "title_tokens_median": d_rest.title_tokens.median(),
                          "title_in_window_pct": 100 * d_rest.title_in_window.mean(),
                          "article_in_window_pct": 100 * d_rest.article_in_window.mean()})
    rows.append(row(f"Demais ({len(rest)} classes)", rest_row))
    rows.append(row(r"\textbf{Todos}", total))
    head = row_head(["Rótulo primário", "Atos", r"\makecell{Tokens do\\título (med.)}",
                     r"\makecell{Título na\\janela (\%)}", r"\makecell{Artigo 1 na\\janela (\%)}"])
    write_tex("tab_eurlex_inicio", r">{\raggedright\arraybackslash}p{6.4cm}rrrr", [head], rows, {len(rows) - 1})

    ex_rows = []
    for label in main.primary_label.head(5):
        g = docs[(docs.primary_label == label) & docs.title_tokens.notna()]
        med = g.title_tokens.median()
        title = g.iloc[(g.title_tokens - med).abs().argsort().iloc[0]].title
        title = title if len(title) <= 170 else title[:170].rsplit(" ", 1)[0] + " [...]"
        ex_rows.append([eurovoc_label(label), tex_escape(title)])
    write_tex("tab_eurlex_exemplos", r">{\raggedright\arraybackslash}p{3.2cm}>{\raggedright\arraybackslash}p{11cm}",
              [row_head(["Rótulo primário", "Título do ato (antes da fórmula de abertura)"])], ex_rows)


def tex_alt_labels() -> None:
    """Appendix H: Spearman rho (dimension x metric) with the standard and the alternative reference labels."""
    s = pd.read_csv(RES / "extra_gold" / "extra_gold_summary.csv")
    s = s[s.config == "renorm"].set_index(["model", "dataset", "metric"])

    def cell(model: str, ds: str, metric: str) -> str:
        r = s.loc[(model, ds, metric)]
        return num(r.rho, 2) + ("*" if r.p_value_bh < 0.05 else "")

    cols = [("hatebr", "homogeneity"), ("hatebr", "homogeneity_account"),
            ("multieurlex_pt", "homogeneity"), ("multieurlex_pt", "purity_multilabel"),
            ("reuters21578", "homogeneity"), ("reuters21578", "purity_multilabel"),
            ("reddit_toxicity", "homogeneity"), ("reddit_toxicity", "homogeneity_no_uncertain")]
    rows = [[NAME[m], *[cell(m, ds, met) for ds, met in cols]] for m in MRL + BASE]
    med = s.reset_index().groupby(["dataset", "metric"]).mean_native.median()
    note = (r"$\rho$: correlação de Spearman entre dimensão e métrica ($k$ por silhueta); * $p < 0{,}05$ após correção "
            r"de Benjamini e Hochberg sobre todos os testes desta análise. Homogeneidade mediana dos quinze modelos na "
            rf"dimensão nativa: HateBR, ódio {num(med['hatebr', 'homogeneity'])} e perfil "
            rf"{num(med['hatebr', 'homogeneity_account'])}; Reddit-BR, todos {num(med['reddit_toxicity', 'homogeneity'])}"
            rf" e sem incerto {num(med['reddit_toxicity', 'homogeneity_no_uncertain'])}.")
    head = [r" & \multicolumn{2}{c}{HateBR} & \multicolumn{2}{c}{MultiEURLEX} & \multicolumn{2}{c}{Reuters-21578}"
            r" & \multicolumn{2}{c}{Reddit-BR} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
            row_head(["Modelo", "ódio", "perfil", "primário", r"\makecell{pureza\\multirr.}", "primário",
                      r"\makecell{pureza\\multirr.}", "todos", r"\makecell{sem\\incerto}"])]
    write_tex("tab_ap_rotulos", "l" + "c" * 8, head, rows, {len(MRL)}, note)

    d = pd.read_csv(RES / "extra_gold" / "extra_gold_delta64.csv")
    rows = []
    for m, bases in PAIRS.items():
        for b in bases:
            cells = [rf"\makecell[l]{{{NAME[m]} $\times$\\{NAME[b]}}}"]
            for cfg in ("renorm", "fixedk10all"):
                for ds in ("multieurlex_pt", "reuters21578"):
                    g = d[(d.config == cfg) & (d.dataset == ds) & (d.mrl_model == m) & (d.baseline == b)].set_index("metric")
                    cells += [num(g.loc[met, "delta64"], 3, sign=True) for met in ("homogeneity", "purity_multilabel")]
            rows.append(cells)
    head = [r" & \multicolumn{4}{c}{$k$ por silhueta} & \multicolumn{4}{c}{$k = 10$} \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
            r" & \multicolumn{2}{c}{MultiEURLEX} & \multicolumn{2}{c}{Reuters} & \multicolumn{2}{c}{MultiEURLEX}"
            r" & \multicolumn{2}{c}{Reuters} \\",
            row_head(["Par", "homog.", "pureza", "homog.", "pureza", "homog.", "pureza", "homog.", "pureza"])]
    write_tex("tab_ap_rotulos_delta", "l" + "c" * 8, head, rows)


def _adv_mean(folder: str, m: str, b: str, dataset: str | None = None) -> float:
    p = RES / folder / "low_dim_advantage_homogeneity.csv"
    if not p.exists():
        return float("nan")
    adv = pd.read_csv(p)
    adv = adv[(adv.precision == 64) & (adv.mrl_model == m) & (adv.baseline == b)]
    if dataset:
        adv = adv[adv.dataset == dataset]
    return adv.mean_advantage.mean()


def _signed(v: float) -> str:
    s = num(v, 3, sign=True)
    return rf"\textit{{{s}}}" if not pd.isna(v) and round(v, 3) < 0 else s


def tex_sample_size() -> None:
    """B: Delta_64 and 64D homogeneity retention with 300 vs. 1000 documents."""
    cols = [("baseline_comparison", "baseline_comparison_maxdocs1000"),
            ("baseline_comparison_fixedk10_all7", "baseline_comparison_maxdocs1000_fixedk10")]
    rows = []
    for m, bases in PAIRS.items():
        for b in bases:
            rows.append([_pair_label(m, b), *[_signed(_adv_mean(f, m, b)) for pair in cols for f in pair]])
    head = [r" & \multicolumn{2}{c}{$k$ por silhueta} & \multicolumn{2}{c}{$k = 10$} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            row_head(["Par", "300 doc.", "1000 doc.", "300 doc.", "1000 doc."])]
    write_tex("tab_amostra_vantagem", "lcccc", head, rows)

    def retention(folder: str) -> pd.Series:
        p = RES / folder / "means_by_model_dataset_precision.csv"
        if not p.exists():
            return pd.Series(dtype=float)
        m = pd.read_csv(p)
        m = m[m.dataset.isin(DATASET_ORDER)]
        out = {}
        for model, g in m.groupby("model"):
            means = g.groupby("precision").homogeneity.mean()
            native = MODELS[model][2]
            if g.dataset.nunique() == 7 and 64 in means.index and native in means.index:
                out[model] = 100 * means[64] / means[native]
        return pd.Series(out)

    r300, r1000 = retention("baseline_comparison_fixedk10_all7"), retention("baseline_comparison_maxdocs1000_fixedk10")
    rows = [[NAME[m], num(r300.get(m), 1), num(r1000.get(m), 1)] for m in MRL + BASE if m in r1000.index]
    n_mrl = sum(m in r1000.index for m in MRL)
    write_tex("tab_amostra_retencao", "lcc", [row_head(["Modelo", "300 doc.", "1000 doc."])], rows, {n_mrl})

    d = pd.read_csv(RES / "maxdocs_summary.csv").set_index(["model", "dataset", "n"])
    thematic = ["recognasumm_train", "multieurlex_pt", "reuters21578"]

    def c(m: str, ds: str, n: int) -> str:
        r = d.loc[(m, ds, n)]
        return num(r.rho_homogeneity, 2) + ("*" if r.p_homogeneity < 0.05 else "")

    rows = [[NAME[m], *[c(m, ds, n) for ds in thematic for n in (300, 1000)]] for m in MRL + BASE]
    head = [" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{DS[ds]}}}" for ds in thematic) + r" \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
            row_head(["Modelo", *["300", "1000"] * 3])]
    write_tex("tab_ap_amostra_rho", "lcccccc", head, rows, {len(MRL)})


def _homog_by_precision(folder: str, dataset: str) -> pd.DataFrame | None:
    p = RES / folder / "precision_experiment_raw_runs.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    return d[d.dataset == dataset]


def _curve_stats(d: pd.DataFrame, native: int, metric: str = "homogeneity") -> dict:
    means = d.groupby("precision")[metric].mean()
    lo, hi = means.iloc[0], means.max()
    return {"k": int(d.k.iloc[0]), "rho": spearmanr(d.precision, d[metric]).statistic,
            "p": spearmanr(d.precision, d[metric]).pvalue, "h64": means.get(64), "hnat": means.get(native),
            "sat": int(means[means >= lo + 0.9 * (hi - lo)].index.min())}


def tex_noticia() -> None:
    """A: RecognaSumm, summary vs. full news text (k by silhouette)."""
    rows = []
    for m in MRL + BASE:
        a = _homog_by_precision(f"precision_experiment_renorm_{SLUGS[m]}", "recognasumm_train")
        b = _homog_by_precision(f"precision_experiment_noticia_{SLUGS[m]}", "recognasumm_train")
        a10 = _homog_by_precision(f"precision_experiment_fixedk10all_{SLUGS[m]}", "recognasumm_train")
        b10 = _homog_by_precision(f"precision_experiment_noticia_fixedk10_{SLUGS[m]}", "recognasumm_train")
        if a is None or b is None or a10 is None or b10 is None:
            continue
        sa, sb = _curve_stats(a, MODELS[m][2]), _curve_stats(b, MODELS[m][2])
        ta, tb = _curve_stats(a10, MODELS[m][2]), _curve_stats(b10, MODELS[m][2])
        rows.append([NAME[m], f"{sa['k']} / {sb['k']}", num(sa["rho"], 2), num(sb["rho"], 2),
                     f"{sa['sat']} / {sb['sat']}", num(ta["h64"]), num(tb["h64"]), num(ta["hnat"]), num(tb["hnat"])])
    n_mrl = sum(r[0] in {NAME[x] for x in MRL} for r in rows)
    head = [r" & \multicolumn{4}{c}{$k$ por silhueta} & \multicolumn{4}{c}{$k = 10$} \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
            r" & & \multicolumn{2}{c}{$\rho$} & & \multicolumn{2}{c}{Homog. 64D} & \multicolumn{2}{c}{Homog. nativa} \\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
            row_head(["Modelo", "$k$", "resumo", "notícia", "90\\%", "resumo", "notícia", "resumo", "notícia"])]
    write_tex("tab_ap_noticia", "lcccccccc", head, rows, {n_mrl})

    rows = []
    for m, bases in PAIRS.items():
        for b in bases:
            rows.append([_pair_label(m, b), *[_signed(_adv_mean(f, m, b, "recognasumm_train")) for f in (
                "baseline_comparison", "baseline_comparison_noticia",
                "baseline_comparison_fixedk10_all7", "baseline_comparison_noticia_fixedk10")]])
    head = [r" & \multicolumn{2}{c}{$k$ por silhueta} & \multicolumn{2}{c}{$k = 10$} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", row_head(["Par", "resumo", "notícia", "resumo", "notícia"])]
    write_tex("tab_ap_noticia_delta", "lcccc", head, rows)


def tex_instr() -> None:
    """C: Qwen3-Embedding with and without the clustering instruction (k by silhouette)."""
    rows, rules = [], set()
    for m in ("Qwen3-Emb-0.6B", "Qwen3-Emb-4B"):
        folders = {x: RES / f"precision_experiment_{x}_{SLUGS[m]}" / "precision_experiment_raw_runs.csv"
                   for x in ("renorm", "instr", "fixedk10all", "instr_fixedk10")}
        if not all(p.exists() for p in folders.values()):
            continue
        a, b, a10, b10 = (pd.read_csv(p) for p in folders.values())
        if rows:
            rules.add(len(rows))
        rows.append(rf"\multicolumn{{10}}{{l}}{{\textit{{{NAME[m]}}}}} \\")
        nat = MODELS[m][2]
        for ds in DATASET_ORDER:
            ha, hb = (_curve_stats(x[x.dataset == ds], nat) for x in (a, b))
            sa, sb = (_curve_stats(x[x.dataset == ds], nat, "silhouette") for x in (a, b))
            ta, tb = (_curve_stats(x[x.dataset == ds], nat) for x in (a10, b10))
            rows.append([DS[ds], f"{ha['k']} / {hb['k']}", num(ha["rho"], 2), num(hb["rho"], 2), num(sa["rho"], 2),
                         num(sb["rho"], 2), num(sa["hnat"], 2), num(sb["hnat"], 2), num(ta["hnat"]), num(tb["hnat"])])
    head = [r" & \multicolumn{7}{c}{$k$ por silhueta} & \multicolumn{2}{c}{$k = 10$} \\",
            r"\cmidrule(lr){2-8}\cmidrule(lr){9-10}",
            r" & & \multicolumn{2}{c}{$\rho$ homog.} & \multicolumn{2}{c}{$\rho$ silhueta} & "
            r"\multicolumn{2}{c}{Silhueta nativa} & \multicolumn{2}{c}{Homog. nativa} \\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
            row_head(["Conjunto", "$k$", *["sem", "com"] * 4])]
    write_tex("tab_ap_instrucao", "l" + "c" * 9, head, rows, rules)

    rows = []
    for m in ("Qwen3-Emb-0.6B", "Qwen3-Emb-4B"):
        b = PAIRS[m][0]
        rows.append([_pair_label(m, b), *[_signed(_adv_mean(f, m, b)) for f in (
            "baseline_comparison", "baseline_comparison_instr",
            "baseline_comparison_fixedk10_all7", "baseline_comparison_instr_fixedk10")]])
    head = [r" & \multicolumn{2}{c}{$k$ por silhueta} & \multicolumn{2}{c}{$k = 10$} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", row_head(["Par", "sem", "com", "sem", "com"])]
    write_tex("tab_ap_instrucao_delta", "lcccc", head, rows)


def latex_tables() -> None:
    TEX.mkdir(parents=True, exist_ok=True)
    for fn in (tex_datasets, tex_models, tex_model_ids, tex_pairs, tex_k, tex_spearman_qwen, tex_tests_summary,
               tex_fixed_dim, tex_examples, tex_advantage, tex_homog_fixed_k, tex_retention, tex_raw_silhouette,
               tex_saturation, tex_eurlex, tex_alt_labels, tex_sample_size, tex_noticia, tex_instr, tex_robustness):
        try:
            fn()
        except FileNotFoundError as e:
            print(f"  [skip] {fn.__name__}: {e.filename}")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    raw = load_all()
    print("[tcc] tabelas de dados e modelos")
    table_datasets()
    table_models()
    table_k()
    print("[tcc] curvas de precisão")
    fig_precision_curves(raw)
    table_correlations()
    print("[tcc] silhueta em 64D")
    fig_fixed_dim()
    print("[tcc] MRL vs. baselines")
    fig_mrl_vs_baseline_curves(raw)
    fixed_k_section()
    print("[tcc] estabilidade de k e tamanho de amostra")
    k_stability()
    sample_size(raw)
    print("[tcc] fluxograma e apêndice")
    fig_fluxo()
    fig_cap2_embedding()
    fig_cap2_prefixos()
    fig_cap2_topicos()
    fig_k_search_hatebr()
    copy_to_overleaf()
    print("[tcc] tabelas LaTeX")
    latex_tables()
    print(f"[tcc] done -> {RES / 'tcc'}")


if __name__ == "__main__":
    main()
