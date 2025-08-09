from typing import Tuple, Dict, Any
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from tqdm import tqdm


def run_kmeans(embeddings: np.ndarray, k: int, random_state: int = 42) -> Tuple[np.ndarray, KMeans]:
    model = KMeans(n_clusters=k, random_state=random_state)
    labels = model.fit_predict(embeddings)
    return labels, model


def elbow_distortions(embeddings: np.ndarray, k_min: int = 2, k_max: int = 14, random_state: int = 42):
    distortions = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=random_state)
        km.fit(embeddings)
        distortions.append(km.inertia_)
    return list(range(k_min, k_max + 1)), distortions


def run_dbscan(embeddings: np.ndarray, eps: float, min_samples: int) -> Tuple[np.ndarray, DBSCAN]:
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(embeddings)
    return labels, model


def optimize_dbscan_parameters(
    embeddings: np.ndarray,
    eps_range=None,
    min_samples_range=None,
) -> Tuple[Dict[str, Any], list]:
    if eps_range is None:
        eps_range = np.linspace(0.1, 2.0, 20)
    if min_samples_range is None:
        min_samples_range = range(5, 51, 5)

    best_params = {"eps": None, "min_samples": None, "n_clusters": 0, "noise_ratio": 1.0, "silhouette": -1}
    results = []

    total_iterations = len(eps_range) * len(min_samples_range)
    pbar = tqdm(total=total_iterations, desc="Searching parameters")

    for eps in eps_range:
        for min_samples in min_samples_range:
            db = DBSCAN(eps=eps, min_samples=min_samples)
            labels = db.fit_predict(embeddings)
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = list(labels).count(-1)
            noise_ratio = n_noise / len(labels)

            silhouette = -1
            if n_clusters >= 2 and n_noise < len(labels):
                try:
                    non_noise_mask = labels != -1
                    if np.sum(non_noise_mask) > 1:
                        silhouette = silhouette_score(embeddings[non_noise_mask], labels[non_noise_mask])
                except Exception:
                    silhouette = -1

            results.append({
                'eps': float(eps),
                'min_samples': int(min_samples),
                'n_clusters': int(n_clusters),
                'noise_ratio': float(noise_ratio),
                'silhouette': float(silhouette),
            })

            if (n_clusters >= 2 and noise_ratio < 0.5 and silhouette > best_params['silhouette']):
                best_params = {
                    'eps': float(eps),
                    'min_samples': int(min_samples),
                    'n_clusters': int(n_clusters),
                    'noise_ratio': float(noise_ratio),
                    'silhouette': float(silhouette),
                }

            pbar.update(1)

    pbar.close()
    return best_params, results


def run_hierarchical_linkage(embeddings: np.ndarray, method: str = 'ward'):
    from scipy.cluster.hierarchy import linkage
    return linkage(embeddings, method=method)
