from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import pearsonr
from sklearn.metrics import f1_score, homogeneity_score, roc_auc_score, silhouette_score

try:
    from gensim.corpora import Dictionary
    from gensim.models.coherencemodel import CoherenceModel
except ImportError:  # pragma: no cover - optional dependency fallback
    Dictionary = None
    CoherenceModel = None


class TopicEvaluator:
    """Avalia saídas de um pipeline de modelagem de tópicos hierárquicos.

    A classe foi pensada para trabalhar com resultados do pipeline baseado em
    Matryoshka Representation Learning (MRL), onde diferentes truncamentos dos
    embeddings representam diferentes níveis de granularidade.

    Args:
        pipeline_results: Dicionário com as saídas do pipeline. Tipicamente inclui
            chaves como ``embeddings``, ``labels_micro``, ``mapa_hierarquia`` e
            ``nomes_micro``.
        corpus: Corpus original usado para extrair tópicos e calcular métricas de
            coerência/diversidade textual.
    """

    def __init__(self, pipeline_results: Mapping[str, Any] | None = None, corpus: Sequence[str] | None = None) -> None:
        self.pipeline_results: dict[str, Any] = dict(pipeline_results or {})
        self.corpus = list(corpus) if corpus is not None else None

    @staticmethod
    def _as_numpy_2d(embeddings: ArrayLike) -> NDArray[np.float64]:
        array = np.asarray(embeddings)
        if array.ndim != 2:
            raise ValueError(f"Expected a 2D embedding matrix, got shape {array.shape}.")
        return array.astype(np.float64, copy=False)

    @staticmethod
    def _pairwise_cosine_distances_from_pairs(pair_embeddings: ArrayLike) -> NDArray[np.float64]:
        """Converte pares de embeddings em distâncias de cosseno.

        Aceita uma matriz 3D no formato ``(n_pairs, 2, dim)`` ou uma matriz 2D
        com embeddings empilhados em ordem de pares consecutivos.
        """

        array = np.asarray(pair_embeddings)
        if array.ndim == 3:
            if array.shape[1] != 2:
                raise ValueError(
                    "When embeddings are 3D, the expected shape is (n_pairs, 2, dim)."
                )
            left = array[:, 0, :].astype(np.float64, copy=False)
            right = array[:, 1, :].astype(np.float64, copy=False)
        elif array.ndim == 2:
            if array.shape[0] % 2 != 0:
                raise ValueError(
                    "A 2D embedding matrix must contain an even number of rows when used as consecutive pairs."
                )
            left = array[0::2].astype(np.float64, copy=False)
            right = array[1::2].astype(np.float64, copy=False)
        else:
            raise ValueError(f"Unsupported embeddings shape {array.shape}. Expected 2D or 3D input.")

        left_norm = np.linalg.norm(left, axis=1)
        right_norm = np.linalg.norm(right, axis=1)
        denom = np.clip(left_norm * right_norm, a_min=np.finfo(np.float64).eps, a_max=None)
        cosine_similarity = np.sum(left * right, axis=1) / denom
        return 1.0 - cosine_similarity

    @staticmethod
    def _pairwise_cosine_similarity_from_pairs(pair_embeddings: ArrayLike) -> NDArray[np.float64]:
        distances = TopicEvaluator._pairwise_cosine_distances_from_pairs(pair_embeddings)
        return 1.0 - distances

    @staticmethod
    def _normalize_labels(labels: ArrayLike) -> NDArray[np.int64]:
        array = np.asarray(labels)
        if array.ndim != 1:
            raise ValueError(f"Expected a 1D label vector, got shape {array.shape}.")
        return array.astype(np.int64, copy=False)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower(), flags=re.UNICODE)

    def evaluate_sts_pearson(
        self,
        embeddings: ArrayLike,
        similaridades_reais: ArrayLike,
    ) -> dict[str, float]:
        """Calcula a correlação de Pearson entre distâncias de cosseno e STS real.

        No contexto de MRL, este teste mede se o truncamento do embedding mantém
        a ordem de similaridade semântica esperada. Quanto mais próximo de 1 em
        magnitude, melhor o alinhamento entre a geometria do espaço vetorial e o
        julgamento humano.
        """

        predicoes = self._pairwise_cosine_distances_from_pairs(embeddings)
        reais = np.asarray(similaridades_reais, dtype=np.float64).reshape(-1)
        if predicoes.shape[0] != reais.shape[0]:
            raise ValueError(
                f"Number of predicted pairs ({predicoes.shape[0]}) does not match real scores ({reais.shape[0]})."
            )

        pearson_coefficient, p_value = pearsonr(predicoes, reais)
        return {
            "pearson_r": float(pearson_coefficient),
            "p_value": float(p_value),
        }

    def evaluate_auroc(self, embeddings: ArrayLike, labels_binarios_similaridade: ArrayLike) -> float:
        """Calcula AUROC usando similaridade de cosseno como score contínuo.

        Em tarefas de recuperação/STS, o AUROC mede quão bem o modelo separa
        pares semanticamente próximos dos pares semanticamente distantes.
        """

        scores = self._pairwise_cosine_similarity_from_pairs(embeddings)
        labels = np.asarray(labels_binarios_similaridade).reshape(-1)
        if scores.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Number of predicted pairs ({scores.shape[0]}) does not match binary labels ({labels.shape[0]})."
            )

        unique_labels = np.unique(labels)
        if unique_labels.size < 2:
            raise ValueError("AUROC requires at least two classes in the binary labels.")

        return float(roc_auc_score(labels, scores))

    def evaluate_silhouette(self, embeddings: ArrayLike, labels_cluster: ArrayLike) -> float:
        """Calcula o coeficiente de silhueta, ignorando o ruído (-1).

        Uma silhueta alta indica clusters internamente coesos e bem separados,
        útil para medir a qualidade dos níveis micro da hierarquia.
        """

        X = self._as_numpy_2d(embeddings)
        labels = self._normalize_labels(labels_cluster)
        if X.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Number of embeddings ({X.shape[0]}) does not match number of cluster labels ({labels.shape[0]})."
            )

        mask = labels != -1
        X_valid = X[mask]
        labels_valid = labels[mask]

        if X_valid.shape[0] < 3:
            return float("nan")

        unique_labels = np.unique(labels_valid)
        if unique_labels.size < 2 or unique_labels.size >= X_valid.shape[0]:
            return float("nan")

        return float(silhouette_score(X_valid, labels_valid, metric="cosine"))

    def evaluate_homogeneity(self, labels_cluster: ArrayLike, gold_categories: Sequence[str | None]) -> float:
        """Calcula homogeneidade dos clusters em relacao a categorias externas (gold labels).

        Usa sklearn.metrics.homogeneity_score(labels_true, labels_pred): mede se cada
        cluster contem apenas membros de uma unica classe gold (0 = ruim, 1 = perfeito).
        E baseada em entropia condicional (nao depende do numero absoluto de clusters),
        por isso e comparavel entre precisoes diferentes mesmo quando k e mantido fixo.

        Documentos com categoria ausente (None) e amostras rotuladas como ruido (-1) sao
        excluidos antes do calculo. Retorna nan se restarem menos de 2 classes gold validas.
        """

        labels = self._normalize_labels(labels_cluster)
        categories = list(gold_categories)
        if len(categories) != labels.shape[0]:
            raise ValueError(
                f"Number of gold categories ({len(categories)}) does not match number of cluster labels ({labels.shape[0]})."
            )

        mask = np.array([category is not None for category in categories]) & (labels != -1)
        if mask.sum() < 2:
            return float("nan")

        valid_categories = [categories[i] for i in range(len(categories)) if mask[i]]
        valid_labels = labels[mask]
        if len(set(valid_categories)) < 2:
            return float("nan")

        return float(homogeneity_score(valid_categories, valid_labels))

    def evaluate_level_wise_f1(self, labels_preditos: ArrayLike, labels_reais: ArrayLike) -> dict[str, float]:
        """Calcula F1 macro e micro para comparar níveis hierárquicos.

        Em validação com Golden Dataset, esta métrica mostra o quanto a estrutura
        top-down recupera as classes esperadas em cada nível da taxonomia.
        """

        y_pred = self._normalize_labels(labels_preditos)
        y_true = self._normalize_labels(labels_reais)
        if y_pred.shape[0] != y_true.shape[0]:
            raise ValueError(
                f"Number of predicted labels ({y_pred.shape[0]}) does not match gold labels ({y_true.shape[0]})."
            )

        return {
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        }

    def calculate_topic_diversity(self, topicos_palavras_chave: Sequence[Sequence[str]]) -> float:
        """Calcula a diversidade de tópicos como proporção de palavras únicas.

        Em uma hierarquia MRL saudável, os tópicos de um nível devem ser menos
        redundantes. Um valor alto indica maior cobertura lexical entre tópicos.
        """

        palavras = [palavra for topico in topicos_palavras_chave for palavra in topico]
        if not palavras:
            return float("nan")
        return float(len(set(palavras)) / len(palavras))

    def calculate_npmi(
        self,
        textos: Sequence[str],
        topicos_palavras_chave: Sequence[Sequence[str]],
        window_size: int = 20,
    ) -> dict[str, Any]:
        return self.calculate_topic_coherence(
            textos=textos,
            topicos_palavras_chave=topicos_palavras_chave,
            coherence="c_npmi",
            window_size=window_size,
        )

    def calculate_topic_coherence(
        self,
        textos: Sequence[str],
        topicos_palavras_chave: Sequence[Sequence[str]],
        coherence: str = "c_npmi",
        window_size: int = 20,
    ) -> dict[str, Any]:
        """Estima NPMI com base em coocorrência por janela deslizante.

        O Gensim expõe um conjunto de métricas clássicas de coerência lexical:
        ``u_mass``, ``c_uci``, ``c_npmi`` e ``c_v``. Em termos práticos:

        - ``u_mass``: mais dependente do corpus e do BoW; útil para comparação interna.
        - ``c_uci``: PMI média por pares, sensível à coocorrência local.
        - ``c_npmi``: PMI normalizada; boa escolha para coerência interpretável.
        - ``c_v``: combinação mais robusta e popular em benchmarks recentes.

        A implementação prefere ``gensim.models.CoherenceModel`` e usa um fallback
        manual apenas para ``c_npmi`` caso o pacote não esteja disponível.
        """

        if window_size <= 1:
            raise ValueError("window_size must be greater than 1.")

        tokenized_texts = [self._tokenize(texto) for texto in textos]
        tokenized_texts = [tokens for tokens in tokenized_texts if tokens]
        topics = [[word.lower() for word in topic if word] for topic in topicos_palavras_chave]
        topics = [topic for topic in topics if len(topic) >= 2]

        if not tokenized_texts or not topics:
            return {"mean": float("nan"), "per_topic": [], "coherence": coherence}

        if CoherenceModel is not None and Dictionary is not None:
            dictionary = Dictionary(tokenized_texts)
            if coherence == "u_mass":
                corpus_bow = [dictionary.doc2bow(text) for text in tokenized_texts]
                coherence_model = CoherenceModel(
                    topics=topics,
                    corpus=corpus_bow,
                    dictionary=dictionary,
                    coherence=coherence,
                    processes=1,
                )
            else:
                coherence_model = CoherenceModel(
                    topics=topics,
                    texts=tokenized_texts,
                    dictionary=dictionary,
                    coherence=coherence,
                    window_size=window_size,
                    processes=1,
                )

            mean_coherence = float(coherence_model.get_coherence())
            per_topic_scores = [float(score) for score in coherence_model.get_coherence_per_topic()]
            return {
                "mean": mean_coherence,
                "per_topic": per_topic_scores,
                "window_size": window_size,
                "backend": "gensim",
                "coherence": coherence,
            }

        # Fallback manual implementation if Gensim is unavailable.
        if coherence != "c_npmi":
            raise ImportError(
                "Gensim is required for coherence metrics other than c_npmi. Install gensim to use this metric."
            )

        windows: list[list[str]] = []
        for tokens in tokenized_texts:
            if len(tokens) <= window_size:
                windows.append(tokens)
            else:
                for start in range(0, len(tokens) - window_size + 1):
                    windows.append(tokens[start : start + window_size])

        if not windows:
            return {"mean": float("nan"), "per_topic": [], "coherence": coherence}

        doc_freq = Counter()
        pair_freq = Counter()

        for window in windows:
            unique_terms = set(window)
            doc_freq.update(unique_terms)
            for term_a, term_b in itertools.combinations(sorted(unique_terms), 2):
                pair_freq[(term_a, term_b)] += 1

        total_windows = len(windows)
        per_topic_scores: list[float] = []

        for topic_words in topics:
            unique_words = list(dict.fromkeys(topic_words))
            if len(unique_words) < 2:
                per_topic_scores.append(float("nan"))
                continue

            pair_scores: list[float] = []
            for word_a, word_b in itertools.combinations(sorted(unique_words), 2):
                key = (word_a, word_b)
                cooc = pair_freq.get(key, 0)
                if cooc == 0:
                    continue

                p_ij = cooc / total_windows
                p_i = doc_freq[word_a] / total_windows
                p_j = doc_freq[word_b] / total_windows
                denom = -math.log(p_ij)
                if denom <= 0:
                    continue

                pmi = math.log(p_ij / (p_i * p_j))
                pair_scores.append(pmi / denom)

            per_topic_scores.append(float(np.mean(pair_scores)) if pair_scores else float("nan"))

        valid_scores = [score for score in per_topic_scores if not math.isnan(score)]
        mean_npmi = float(np.mean(valid_scores)) if valid_scores else float("nan")
        return {
            "mean": mean_npmi,
            "per_topic": per_topic_scores,
            "window_size": window_size,
            "num_windows": total_windows,
            "backend": "manual",
            "coherence": coherence,
        }

    def evaluate_all_metrics(
        self,
        sts_embeddings: ArrayLike | None = None,
        similaridades_reais: ArrayLike | None = None,
        auroc_embeddings: ArrayLike | None = None,
        labels_binarios_similaridade: ArrayLike | None = None,
        cluster_embeddings: ArrayLike | None = None,
        labels_cluster: ArrayLike | None = None,
        labels_preditos: ArrayLike | None = None,
        labels_reais: ArrayLike | None = None,
        topicos_palavras_chave: Sequence[Sequence[str]] | None = None,
        textos: Sequence[str] | None = None,
        window_size: int = 20,
    ) -> dict[str, Any]:
        """Gera um relatório consolidado com todas as métricas relevantes.

        O retorno agrupa métricas de:
        - embeddings: STS Pearson e AUROC;
        - clusterização: silhouette e F1;
        - tópicos: diversidade e coerência Gensim;
        - coerência total: suíte ``u_mass``, ``c_uci``, ``c_npmi`` e ``c_v``.
        """

        if labels_cluster is None:
            labels_cluster = self.pipeline_results.get("labels_micro")
        if topicos_palavras_chave is None:
            nomes_micro = self.pipeline_results.get("nomes_micro", {})
            if isinstance(nomes_micro, Mapping):
                topicos_palavras_chave = [str(nome).split(" - ") for nome in nomes_micro.values()]
            else:
                topicos_palavras_chave = []
        if textos is None:
            textos = self.corpus or []

        report: dict[str, Any] = {
            "topic_diversity": self.calculate_topic_diversity(topicos_palavras_chave),
        }

        if textos and topicos_palavras_chave:
            report["topic_coherence"] = {
                metric: self.calculate_topic_coherence(textos, topicos_palavras_chave, coherence=metric, window_size=window_size)
                for metric in ("u_mass", "c_uci", "c_npmi", "c_v")
            }

        if sts_embeddings is not None and similaridades_reais is not None:
            report["sts_pearson"] = self.evaluate_sts_pearson(sts_embeddings, similaridades_reais)
        if auroc_embeddings is not None and labels_binarios_similaridade is not None:
            report["auroc"] = self.evaluate_auroc(auroc_embeddings, labels_binarios_similaridade)
        if cluster_embeddings is None:
            cluster_embeddings = self.pipeline_results.get("embeddings")
        if cluster_embeddings is not None and labels_cluster is not None:
            report["silhouette"] = self.evaluate_silhouette(cluster_embeddings, labels_cluster)
        if labels_preditos is not None and labels_reais is not None:
            report["level_wise_f1"] = self.evaluate_level_wise_f1(labels_preditos, labels_reais)

        return report
