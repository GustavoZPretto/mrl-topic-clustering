import hdbscan
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.preprocessing import StandardScaler
import numpy as np

class HierarchicalTopicClusterer:
    def __init__(
        self,
        min_cluster_size=5,
        min_samples=None,
        cluster_selection_method='leaf',
        allow_single_cluster=True,
        algorithm='hdbscan',
        kmeans_clusters=None,
    ):
        self.min_cluster_size = min_cluster_size
        # HDBSCAN defaults min_samples to min_cluster_size. For high-dimensional
        # L2-normalized embeddings (the MRL vectors) this is far too conservative:
        # the mutual-reachability graph becomes too sparse and every point is
        # labeled noise (the "all-noise" fallback). Use a small default instead.
        self.min_samples = min_samples if min_samples is not None else max(1, min_cluster_size // 10)
        self.cluster_selection_method = cluster_selection_method
        self.allow_single_cluster = allow_single_cluster
        if algorithm not in ('hdbscan', 'kmeans'):
            raise ValueError("algorithm must be 'hdbscan' or 'kmeans'")
        self.algorithm = algorithm
        self.kmeans_clusters = kmeans_clusters
        # Runtime flag used by benchmark scripts to measure fallback frequency.
        self.last_used_fallback = False

    def gerar_micro_topicos(self, embeddings_768: np.ndarray):
        """Agrupa os textos em micro-tópicos usando HDBSCAN ou KMeans na precisão solicitada."""
        self.last_used_fallback = False
        n_samples = embeddings_768.shape[0]
        if self.algorithm == 'kmeans':
            n_clusters = self.kmeans_clusters or max(2, min(20, n_samples // 50))
            n_clusters = min(n_clusters, n_samples)
            if n_samples <= 1:
                return np.zeros(n_samples, dtype=int)
            return KMeans(n_clusters=n_clusters, n_init='auto', random_state=42).fit_predict(embeddings_768)

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            metric='euclidean',
            cluster_selection_method=self.cluster_selection_method,
            allow_single_cluster=self.allow_single_cluster,
        )
        labels = clusterer.fit_predict(embeddings_768)
        # Fallback only when HDBSCAN finds NO valid clusters (everything is noise).
        if len(set(labels) - {-1}) == 0:
            if n_samples <= 1:
                return np.zeros(n_samples, dtype=int)

            fallback_clusters = max(2, min(10, n_samples // max(self.min_cluster_size, 1)))
            fallback_clusters = min(fallback_clusters, n_samples)
            print(
                f"HDBSCAN retornou apenas ruído; usando KMeans com {fallback_clusters} micro-tópicos como fallback."
            )
            self.last_used_fallback = True
            labels = KMeans(n_clusters=fallback_clusters, n_init='auto', random_state=42).fit_predict(embeddings_768)

        return labels

    def find_best_kmeans_k(
        self,
        embeddings: np.ndarray,
        k_min: int = 2,
        k_max: int | None = None,
        step: int = 1,
        random_state: int = 42,
        n_init: int = 10,
    ) -> tuple[int, list[dict]]:
        """Busca o k ideal do KMeans varrendo um intervalo e maximizando a silhueta (cosseno).

        Cada candidato de k usa KMeans(random_state=random_state, n_init=n_init) — os mesmos
        parâmetros deterministas usados em produção — para que o k escolhido reflita
        exatamente o comportamento do clusterer final, sem variabilidade de inicialização.
        Retorna (melhor_k, lista_de_diagnostico) onde cada item de diagnóstico traz
        {'k', 'silhouette', 'inertia'}.
        """
        n_samples = embeddings.shape[0]
        if k_max is None:
            k_max = max(k_min, min(30, n_samples // 5))
        k_max = min(k_max, n_samples - 1)

        diagnostics = []
        best_k, best_score = k_min, -1.0

        for k in range(k_min, k_max + 1, step):
            if k < 2 or k >= n_samples:
                continue
            model = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(embeddings)
            labels = model.labels_
            if len(set(labels)) < 2:
                continue
            score = float(silhouette_score(embeddings, labels, metric='cosine'))
            diagnostics.append({'k': int(k), 'silhouette': score, 'inertia': float(model.inertia_)})
            if score > best_score:
                best_score, best_k = score, k

        return best_k, diagnostics

    def calcular_centroides(self, embeddings: np.ndarray, labels: list) -> dict:
        """Calcula o vetor médio (centróide) para cada cluster formado."""
        labels_unicos = set(labels) - {-1} # -1 é o rótulo de ruído no HDBSCAN
        centroides = {}
        
        for label in labels_unicos:
            indices = np.where(labels == label)[0]
            centroides[label] = np.mean(embeddings[indices], axis=0)
            
        return centroides

    def gerar_macro_topicos(self, centroides_768: dict, dimensao_macro: int = 64):
        """
        Trunca os centróides para uma dimensão menor (ex: 64) e os agrupa 
        usando clustering hierárquico (linkage) para garantir que todos os 
        micro-tópicos sejam agrupados.
        """
        ids_micro_topicos = list(centroides_768.keys())
        if not ids_micro_topicos:
            return {}
        
        # Truncando os centróides para a dimensão macro
        vetores_macro = np.array([centroides_768[t][:dimensao_macro] for t in ids_micro_topicos])
        
        # Normalizar os vetores para melhor clustering
        scaler = StandardScaler()
        vetores_macro_norm = scaler.fit_transform(vetores_macro)
        
        # Usar clustering hierárquico (Ward linkage) em vez de HDBSCAN
        # Ward garante que todos os pontos sejam agrupados
        linkage_matrix = linkage(vetores_macro_norm, method='ward', metric='euclidean')
        
        # Determinar número de clusters baseado na estrutura dos dados
        # Usar distância para corte inteligente
        num_clusters = max(2, len(ids_micro_topicos) // 2)  # Agrupar em ~2 grupos por padrão
        labels_macro = fcluster(linkage_matrix, num_clusters, criterion='maxclust') - 1
        
        # Mapeamento: {ID do Micro-tópico : ID do Macro-tópico}
        mapa_micro_macro = dict(zip(ids_micro_topicos, labels_macro))
        return mapa_micro_macro