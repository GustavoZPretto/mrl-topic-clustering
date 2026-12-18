from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA

try:
    from ..core.clustering import HierarchicalTopicClusterer
    from ..core.labeling import TopicNamer
    from ..core.mrl_embedding import MRLEmbedder
    from ..core.topic_evaluator import TopicEvaluator
except ImportError:
    from core.clustering import HierarchicalTopicClusterer
    from core.labeling import TopicNamer
    from core.mrl_embedding import MRLEmbedder
    from core.topic_evaluator import TopicEvaluator


DEFAULT_TEXT_KEYS = ('Noticia', 'texto', 'text', 'content', 'body', 'Sumario', 'summary')
DEFAULT_CATEGORY_KEYS = ('Categoria', 'categoria', 'category', 'label', 'labels', 'classe', 'class', 'topic', 'topico')
MAX_EMBEDDING_DIM = 1024

CLUSTERING_STRATEGIES = ('single', 'bottom_up', 'funnel', 'top_down_context')

STRATEGY_DESCRIPTIONS = {
    'single': 'Cluster once at the selected precision. Good baseline for isolated precision views.',
    'bottom_up': 'Generate micro-topics at max precision, then aggregate centroids at a smaller precision. Coarse categories emerge from fine clusters.',
    'funnel': 'Select a broad topic at low precision, then recluster only its members at max precision. Drill-down into one macro area.',
    'top_down_context': 'Train a small linear probe to map low-precision centroids to broad categories, then refine members at max precision. Context-aware top-down.',
}


@dataclass(frozen=True)
class SnapshotBundle:
    precision: int
    embeddings: np.ndarray
    labels_micro: np.ndarray
    centroides: dict[int, np.ndarray]
    mapa_hierarquia: dict[int, int]
    nomes_micro: dict[int, str]
    metrics: dict[str, Any]
    coords_2d: np.ndarray
    cluster_members: dict[int, list[int]]
    strategy: str = 'single'
    strategy_meta: dict[str, Any] = field(default_factory=dict)
    reduction_method: str = 'mrl'


def extract_text(record: object) -> str:
    if isinstance(record, str):
        return record
    if isinstance(record, dict):
        for key in DEFAULT_TEXT_KEYS:
            value = record.get(key)
            if value:
                return str(value)
        for value in record.values():
            if isinstance(value, str) and value.strip():
                return value
    return str(record)


def extract_category(record: object) -> str | None:
    if isinstance(record, dict):
        for key in DEFAULT_CATEGORY_KEYS:
            value = record.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return str(int(value))
    return None


def load_categories_from_json(uploaded_bytes: bytes) -> list[str | None]:
    payload = json.loads(uploaded_bytes.decode('utf-8'))
    if isinstance(payload, list):
        return [extract_category(item) for item in payload]
    if isinstance(payload, dict):
        for key in ('categorias', 'categories', 'labels', 'labels_gold', 'gold'):
            if key in payload and isinstance(payload[key], list):
                return [str(item) if item is not None else None for item in payload[key]]
        return [extract_category(payload)]
    raise ValueError('Category JSON must be a list of records/labels or a dict with a category list.')


def load_categories_from_jsonl(uploaded_bytes: bytes) -> list[str | None]:
    payload_text = uploaded_bytes.decode('utf-8-sig')
    decoder = json.JSONDecoder()
    categories: list[str | None] = []
    index = 0
    length = len(payload_text)

    while index < length:
        while index < length and payload_text[index].isspace():
            index += 1
        if index >= length:
            break

        record, next_index = decoder.raw_decode(payload_text, index)
        categories.append(extract_category(record))
        index = next_index

    return categories


def parse_pasted_categories(raw_text: str, expected_length: int) -> list[str | None]:
    lines = [line.strip() for line in raw_text.replace(',', '\n').splitlines() if line.strip()]
    if not lines:
        return [None] * expected_length
    if len(lines) == 1 and len(lines[0].split()) > 1:
        # Treat as space/newline separated tokens already handled above; fallback to single list.
        lines = lines[0].split()
    if len(lines) < expected_length:
        lines = lines + [None] * (expected_length - len(lines))
    return (lines[:expected_length] + [None] * expected_length)[:expected_length]


def load_texts_from_json(uploaded_bytes: bytes) -> list[str]:
    payload = json.loads(uploaded_bytes.decode('utf-8'))
    if isinstance(payload, list):
        return [extract_text(item) for item in payload]
    if isinstance(payload, dict):
        for key in ('corpus', 'textos', 'texts', 'documents'):
            if key in payload and isinstance(payload[key], list):
                return [extract_text(item) for item in payload[key]]
        return [extract_text(payload)]
    raise ValueError('JSON input must be a list of texts, a dict containing a text list, or a single record.')


def load_texts_from_jsonl(uploaded_bytes: bytes) -> list[str]:
    payload_text = uploaded_bytes.decode('utf-8-sig')
    decoder = json.JSONDecoder()
    texts: list[str] = []
    index = 0
    length = len(payload_text)

    while index < length:
        while index < length and payload_text[index].isspace():
            index += 1
        if index >= length:
            break

        record, next_index = decoder.raw_decode(payload_text, index)
        if isinstance(record, list):
            texts.extend(extract_text(item) for item in record)
        else:
            texts.append(extract_text(record))
        index = next_index

    if not texts:
        raise ValueError('No JSON records could be parsed from the uploaded file.')

    return texts


def load_corpus_from_path(path_value: str) -> list[str]:
    path = Path(path_value).expanduser()
    suffix = path.suffix.lower()
    if suffix == '.jsonl':
        with open(path, 'rb') as file_handle:
            return load_texts_from_jsonl(file_handle.read())
    if suffix == '.json':
        with open(path, 'rb') as file_handle:
            return load_texts_from_json(file_handle.read())
    if suffix in {'.txt', '.tsv', '.csv'}:
        with open(path, 'r', encoding='utf-8') as file_handle:
            return [line.strip() for line in file_handle if line.strip()]
    raise ValueError('Unsupported file type. Use .json, .jsonl, .txt, .tsv, or .csv.')


def corpus_fingerprint(corpus: list[str]) -> str:
    hasher = hashlib.sha1()
    for texto in corpus:
        hasher.update(texto.encode('utf-8', errors='ignore'))
        hasher.update(b'\0')
    return hasher.hexdigest()[:12]


def embeddings_cache_file(results_dir: Path, corpus: list[str], max_embedding_dim: int, model_name: str) -> Path:
    model_hash = hashlib.md5(model_name.encode()).hexdigest()[:8]
    return results_dir / f'embeddings_{max_embedding_dim}_{model_hash}_{corpus_fingerprint(corpus)}.pkl'


def load_embeddings_for_corpus(results_dir: Path, corpus: list[str], max_embedding_dim: int, model_name: str) -> np.ndarray | None:
    embedding_file = embeddings_cache_file(results_dir, corpus, max_embedding_dim, model_name)
    if not embedding_file.exists():
        return None
    with open(embedding_file, 'rb') as file_handle:
        return pickle.load(file_handle)


def save_embeddings_for_corpus(results_dir: Path, corpus: list[str], embeddings: np.ndarray, max_embedding_dim: int, model_name: str) -> None:
    embedding_file = embeddings_cache_file(results_dir, corpus, max_embedding_dim, model_name)
    with open(embedding_file, 'wb') as file_handle:
        pickle.dump(embeddings, file_handle)


def project_to_2d(embeddings: np.ndarray) -> np.ndarray:
    if embeddings.shape[0] <= 2:
        projected = np.zeros((embeddings.shape[0], 2), dtype=np.float64)
        projected[:, : min(2, embeddings.shape[1])] = embeddings[:, : min(2, embeddings.shape[1])]
        return projected
    return PCA(n_components=2, random_state=42).fit_transform(embeddings)


def _reduce_embeddings(matrix: np.ndarray, n_components: int, method: str) -> np.ndarray:
    """Reduce *matrix* to *n_components* columns.

    ``'mrl'`` slices the first *n_components* columns (Matryoshka truncation —
    prefix dimensions are trained to encode coarser semantics at lower cost).
    ``'pca'`` fits a PCA on the full matrix and projects it — a non-Matryoshka
    baseline that finds the globally most-variant directions instead.
    """
    n_components = min(n_components, matrix.shape[1])
    if method == 'mrl':
        return matrix[:, :n_components]
    safe_k = min(n_components, matrix.shape[0] - 1)
    if safe_k <= 0:
        return matrix[:, :n_components]
    return PCA(n_components=safe_k, random_state=42).fit_transform(matrix)


def get_embeddings_for_corpus(
    corpus: list[str],
    embedder: MRLEmbedder,
    results_dir: Path,
    max_embedding_dim: int,
) -> np.ndarray:
    embeddings = load_embeddings_for_corpus(results_dir, corpus, max_embedding_dim, embedder.model_name)
    if embeddings is None or embeddings.shape[0] != len(corpus) or embeddings.shape[1] < max_embedding_dim:
        embeddings = embedder.gerar_embeddings(corpus, dimensao=max_embedding_dim)
        save_embeddings_for_corpus(results_dir, corpus, embeddings, max_embedding_dim, embedder.model_name)
    return embeddings


def _finalize_snapshot(
    corpus: list[str],
    precision: int,
    embeddings: np.ndarray,
    labels_micro: np.ndarray,
    clusterer: HierarchicalTopicClusterer,
    nomeador: TopicNamer,
    strategy: str,
    strategy_meta: dict[str, Any],
    reduction_method: str = 'mrl',
) -> SnapshotBundle:
    labels_micro = np.asarray(labels_micro)
    centroides = clusterer.calcular_centroides(embeddings, labels_micro)
    # Ward linkage requires at least two centroids; skip macro aggregation otherwise.
    mapa_hierarquia = (
        clusterer.gerar_macro_topicos(centroides, dimensao_macro=min(64, precision))
        if len(centroides) >= 2
        else {int(k): 0 for k in centroides}
    )
    nomes_micro = nomeador.extrair_palavras_chave(corpus, labels_micro)

    evaluator = TopicEvaluator(
        pipeline_results={
            'embeddings': embeddings,
            'labels_micro': labels_micro,
            'centroides': centroides,
            'mapa_hierarquia': mapa_hierarquia,
            'nomes_micro': nomes_micro,
        },
        corpus=corpus,
    )

    metrics = evaluator.evaluate_all_metrics(
        cluster_embeddings=embeddings,
        labels_cluster=labels_micro,
        topicos_palavras_chave=[str(nome).split(' - ') for nome in nomes_micro.values()],
        textos=corpus,
        window_size=20,
    )

    cluster_members = {
        int(label): np.where(labels_micro == label)[0].tolist()
        for label in sorted(set(labels_micro))
        if label != -1
    }

    return SnapshotBundle(
        precision=precision,
        embeddings=embeddings,
        labels_micro=labels_micro,
        centroides=centroides,
        mapa_hierarquia=mapa_hierarquia,
        nomes_micro=nomes_micro,
        metrics=metrics,
        coords_2d=project_to_2d(embeddings),
        cluster_members=cluster_members,
        strategy=strategy,
        strategy_meta=strategy_meta,
        reduction_method=reduction_method,
    )


def build_snapshot_for_precision(
    corpus: list[str],
    precision: int,
    embedder: MRLEmbedder,
    clusterer: HierarchicalTopicClusterer,
    nomeador: TopicNamer,
    results_dir: Path,
    max_embedding_dim: int,
    strategy: str = 'single',
    base_precision: int | None = None,
    focus_cluster: int | None = None,
    context_labels: list[int] | None = None,
    gold_categories: list[str | None] | None = None,
    reduction_method: str = 'mrl',
) -> SnapshotBundle:
    if strategy not in CLUSTERING_STRATEGIES:
        raise ValueError(f'Unknown strategy: {strategy}. Use one of {CLUSTERING_STRATEGIES}.')

    embeddings_full = get_embeddings_for_corpus(corpus, embedder, results_dir, max_embedding_dim)
    precision = min(int(precision), embeddings_full.shape[1])
    base_precision = min(int(base_precision if base_precision is not None else 32), embeddings_full.shape[1])

    if strategy == 'single':
        embeddings = _reduce_embeddings(embeddings_full, precision, reduction_method)
        labels_micro = clusterer.gerar_micro_topicos(embeddings)
        return _finalize_snapshot(
            corpus=corpus,
            precision=precision,
            embeddings=embeddings,
            labels_micro=labels_micro,
            clusterer=clusterer,
            nomeador=nomeador,
            strategy=strategy,
            strategy_meta={'base_precision': None, 'focus_cluster': None},
            reduction_method=reduction_method,
        )

    if strategy == 'bottom_up':
        # Fine micro-topics at max precision, then coarse aggregation at the selected precision.
        embeddings_fino = _reduce_embeddings(embeddings_full, max_embedding_dim, reduction_method)
        labels_fino = clusterer.gerar_micro_topicos(embeddings_fino)
        centroides_fino = clusterer.calcular_centroides(embeddings_fino, labels_fino)

        # Aggregate centroids using the lower selected precision.
        centroid_matrix = np.array([centroides_fino[t] for t in centroides_fino])
        vetores_agregacao = _reduce_embeddings(centroid_matrix, precision, reduction_method)
        from sklearn.preprocessing import StandardScaler
        vetores_norm = StandardScaler().fit_transform(vetores_agregacao)
        from scipy.cluster.hierarchy import linkage, fcluster
        linkage_matrix = linkage(vetores_norm, method='ward', metric='euclidean')
        num_clusters = max(2, len(centroides_fino) // 2)
        macro_labels = fcluster(linkage_matrix, num_clusters, criterion='maxclust') - 1

        mapa_micro_macro = dict(zip(list(centroides_fino.keys()), macro_labels))
        labels_micro = np.array([mapa_micro_macro.get(int(label), -1) for label in labels_fino], dtype=int)
        return _finalize_snapshot(
            corpus=corpus,
            precision=precision,
            embeddings=embeddings_fino,
            labels_micro=labels_micro,
            clusterer=clusterer,
            nomeador=nomeador,
            strategy=strategy,
            strategy_meta={'micro_precision': max_embedding_dim, 'macro_precision': precision},
            reduction_method=reduction_method,
        )

    if strategy == 'funnel':
        # Broad topic at low precision, then drill-down at max precision inside that topic.
        embeddings_base = _reduce_embeddings(embeddings_full, base_precision, reduction_method)
        labels_base = clusterer.gerar_micro_topicos(embeddings_base)
        if focus_cluster is None:
            focus_cluster = int(np.bincount(labels_base[labels_base != -1]).argmax()) if np.any(labels_base != -1) else 0
        mask = labels_base == focus_cluster
        indices = np.where(mask)[0]
        embeddings_at_precision = _reduce_embeddings(embeddings_full, precision, reduction_method)
        if indices.size == 0:
            return _finalize_snapshot(
                corpus=corpus,
                precision=precision,
                embeddings=embeddings_at_precision,
                labels_micro=np.full(len(corpus), -1, dtype=int),
                clusterer=clusterer,
                nomeador=nomeador,
                strategy=strategy,
                strategy_meta={'base_precision': base_precision, 'focus_cluster': int(focus_cluster), 'empty': True},
                reduction_method=reduction_method,
            )

        embeddings_foco = _reduce_embeddings(embeddings_full, max_embedding_dim, reduction_method)[indices]
        labels_foco = clusterer.gerar_micro_topicos(embeddings_foco)
        labels_micro = np.full(len(corpus), -1, dtype=int)
        labels_micro[indices] = labels_foco + 1  # shift to avoid -1 collision with noise
        return _finalize_snapshot(
            corpus=corpus,
            precision=precision,
            embeddings=embeddings_at_precision,
            labels_micro=labels_micro,
            clusterer=clusterer,
            nomeador=nomeador,
            strategy=strategy,
            strategy_meta={'base_precision': base_precision, 'focus_cluster': int(focus_cluster), 'subtopics': int(len(set(labels_foco)) - (1 if -1 in set(labels_foco) else 0))},
            reduction_method=reduction_method,
        )

    # top_down_context: probe low-precision centroids to broad categories, then refine at max precision.
    embeddings_base = _reduce_embeddings(embeddings_full, base_precision, reduction_method)
    labels_base = clusterer.gerar_micro_topicos(embeddings_base)
    centroides_base = clusterer.calcular_centroides(embeddings_base, labels_base)
    ids_base = list(centroides_base.keys())

    from collections import Counter

    # Map gold document categories to base-cluster centroids by majority vote.
    id_to_category: dict[int, str] = {}
    if gold_categories is not None and len(gold_categories) == len(corpus):
        base_cluster_for_doc = {int(i): int(labels_base[i]) for i in range(len(corpus)) if labels_base[i] != -1}
        cluster_to_categories: dict[int, list[str]] = {}
        for doc_idx, cat in enumerate(gold_categories):
            if cat is None or doc_idx not in base_cluster_for_doc:
                continue
            cluster_to_categories.setdefault(base_cluster_for_doc[doc_idx], []).append(cat)

        context_labels = []
        for t in ids_base:
            cats = cluster_to_categories.get(t, [])
            if cats:
                majority = Counter(cats).most_common(1)[0][0]
                id_to_category[len(id_to_category)] = str(majority)
                context_labels.append(len(id_to_category) - 1)
            else:
                context_labels.append(-1)
    elif context_labels is None or len(context_labels) != len(ids_base):
        # Default context categories: split broad clusters into two halves by index as a proxy.
        context_labels = [i % 2 for i in range(len(ids_base))]
        id_to_category = {0: 'cat_0', 1: 'cat_1'}
    else:
        id_to_category = {idx: f'cat_{idx}' for idx in sorted(set(context_labels))}

    from sklearn.linear_model import LogisticRegression
    X_train = np.array([centroides_base[t][:base_precision] for t in ids_base])
    y_train = np.array(context_labels)
    if len(set(y_train)) >= 2 and X_train.shape[0] >= len(set(y_train)):
        probe = LogisticRegression(max_iter=1000)
        probe.fit(X_train, y_train)
    else:
        # Not enough category signal: fall back to a 2-way proxy so downstream steps stay valid.
        probe = None
        id_to_category = {0: 'cat_0', 1: 'cat_1'}

    embeddings_fino = _reduce_embeddings(embeddings_full, max_embedding_dim, reduction_method)
    labels_fino = clusterer.gerar_micro_topicos(embeddings_fino)
    if probe is not None:
        centroides_fino = clusterer.calcular_centroides(embeddings_fino, labels_fino)
        context_pred = {
            int(t): int(probe.predict(centroides_fino[t][:base_precision].reshape(1, -1))[0])
            for t in centroides_fino
        }
    else:
        # Assign fine clusters alternately to the two proxy categories to avoid a single-class collapse.
        fine_ids = [t for t in set(labels_fino.tolist()) if t != -1]
        context_pred = {int(t): i % 2 for i, t in enumerate(fine_ids)}

    labels_micro = np.array([context_pred.get(int(label), -1) for label in labels_fino], dtype=int)
    category_names = {int(k): id_to_category.get(int(v), f'cat_{v}') for k, v in context_pred.items()}
    return _finalize_snapshot(
        corpus=corpus,
        precision=precision,
        embeddings=embeddings_fino,
        labels_micro=labels_micro,
        clusterer=clusterer,
        nomeador=nomeador,
        strategy=strategy,
        strategy_meta={
            'base_precision': base_precision,
            'context_categories': len(set(c for c in context_labels if c is not None)),
            'probe_trained': probe is not None,
            'gold_used': gold_categories is not None and len(gold_categories) == len(corpus),
            'category_names': category_names,
        },
        reduction_method=reduction_method,
    )


def build_snapshot_series(
    corpus: list[str],
    precisions: list[int],
    embedder: MRLEmbedder,
    clusterer: HierarchicalTopicClusterer,
    nomeador: TopicNamer,
    results_dir: Path,
    max_embedding_dim: int,
    strategy: str = 'single',
    base_precision: int | None = None,
    focus_cluster: int | None = None,
    context_labels: list[int] | None = None,
    gold_categories: list[str | None] | None = None,
    reduction_method: str = 'mrl',
) -> dict[int, SnapshotBundle]:
    snapshots: dict[int, SnapshotBundle] = {}
    for precision in sorted(dict.fromkeys(int(value) for value in precisions)):
        snapshots[precision] = build_snapshot_for_precision(
            corpus=corpus,
            precision=precision,
            embedder=embedder,
            clusterer=clusterer,
            nomeador=nomeador,
            results_dir=results_dir,
            max_embedding_dim=max_embedding_dim,
            strategy=strategy,
            base_precision=base_precision,
            focus_cluster=focus_cluster,
            context_labels=context_labels,
            gold_categories=gold_categories,
            reduction_method=reduction_method,
        )
    return snapshots


def trace_topic_lineage(
    snapshots: dict[int, SnapshotBundle],
    base_precision: int,
    base_cluster_id: int,
) -> list[dict[str, Any]]:
    ordered_precisions = sorted(snapshots)
    if base_precision not in snapshots:
        raise ValueError(f'Precision {base_precision} not available in the snapshot series.')

    lineage: list[dict[str, Any]] = []
    previous_members: set[int] | None = None
    root_members = set(snapshots[base_precision].cluster_members.get(int(base_cluster_id), []))

    for precision in ordered_precisions:
        snapshot = snapshots[precision]
        best_cluster = None
        best_overlap = 0
        best_jaccard = 0.0
        best_members: set[int] = set()

        for cluster_id, member_indices in snapshot.cluster_members.items():
            member_set = set(member_indices)
            overlap_base = len(root_members & member_set)
            overlap_previous = len(previous_members & member_set) if previous_members is not None else overlap_base
            denom = len(root_members | member_set) if root_members or member_set else 1
            jaccard = overlap_base / denom
            score = overlap_previous if previous_members is not None else overlap_base
            if score > best_overlap:
                best_cluster = cluster_id
                best_overlap = score
                best_jaccard = jaccard
                best_members = member_set

        if best_cluster is None:
            lineage.append({
                'precision': precision,
                'cluster_id': None,
                'label': None,
                'macro_id': None,
                'size': 0,
                'overlap': 0,
                'jaccard_to_root': 0.0,
            })
            continue

        lineage.append({
            'precision': precision,
            'cluster_id': int(best_cluster),
            'label': snapshot.nomes_micro.get(int(best_cluster), f'topico_{best_cluster}'),
            'macro_id': int(snapshot.mapa_hierarquia.get(int(best_cluster), -1)),
            'size': len(best_members),
            'overlap': int(best_overlap),
            'jaccard_to_root': float(best_jaccard),
        })
        previous_members = best_members

    return lineage


def build_precision_flow(
    snapshots: dict[int, SnapshotBundle],
    min_overlap: int = 1,
) -> dict[str, list[Any]]:
    ordered_precisions = sorted(snapshots)
    node_index_by_key: dict[tuple[int, int], int] = {}
    node_labels: list[str] = []
    node_customdata: list[dict[str, Any]] = []

    sources: list[int] = []
    targets: list[int] = []
    values: list[int] = []
    link_labels: list[str] = []

    for precision in ordered_precisions:
        snapshot = snapshots[precision]
        for cluster_id, members in sorted(snapshot.cluster_members.items()):
            key = (precision, int(cluster_id))
            if key in node_index_by_key:
                continue

            node_index = len(node_labels)
            node_index_by_key[key] = node_index
            label_name = snapshot.nomes_micro.get(int(cluster_id), f'topico_{cluster_id}')
            node_labels.append(f"{precision}d:C{cluster_id}")
            node_customdata.append(
                {
                    'precision': precision,
                    'cluster_id': int(cluster_id),
                    'name': label_name,
                    'size': len(members),
                }
            )

    for left_precision, right_precision in zip(ordered_precisions[:-1], ordered_precisions[1:]):
        left_snapshot = snapshots[left_precision]
        right_snapshot = snapshots[right_precision]

        for left_cluster_id, left_members in left_snapshot.cluster_members.items():
            left_set = set(left_members)
            if not left_set:
                continue

            for right_cluster_id, right_members in right_snapshot.cluster_members.items():
                overlap = len(left_set.intersection(right_members))
                if overlap < min_overlap:
                    continue

                sources.append(node_index_by_key[(left_precision, int(left_cluster_id))])
                targets.append(node_index_by_key[(right_precision, int(right_cluster_id))])
                values.append(int(overlap))
                link_labels.append(f"{left_precision}d:C{left_cluster_id} -> {right_precision}d:C{right_cluster_id} ({overlap})")

    return {
        'node_labels': node_labels,
        'node_customdata': node_customdata,
        'sources': sources,
        'targets': targets,
        'values': values,
        'link_labels': link_labels,
    }