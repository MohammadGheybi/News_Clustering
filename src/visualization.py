from typing import Sequence
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'assets')
os.makedirs(ASSETS_DIR, exist_ok=True)


def plot_elbow(k_values: Sequence[int], distortions: Sequence[float], filename: str = 'elbow.png') -> str:
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, distortions, marker='o')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Distortion (Inertia)')
    plt.title('Elbow Method for Optimal K')
    out = os.path.join(ASSETS_DIR, filename)
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close()
    return out


def plot_pca_scatter(embeddings: np.ndarray, labels: np.ndarray, title: str, filename: str) -> str:
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(embeddings)
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(reduced[:, 0], reduced[:, 1], c=labels, cmap='tab10', s=30, alpha=0.8)
    plt.title(title)
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.colorbar(scatter, label='Cluster')
    out = os.path.join(ASSETS_DIR, filename)
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close()
    return out


def plot_hierarchical_dendrogram(linkage_matrix, filename: str = 'dendrogram.png') -> str:
    from scipy.cluster.hierarchy import dendrogram
    plt.figure(figsize=(10, 7))
    dendrogram(linkage_matrix)
    plt.title('Hierarchical Clustering Dendrogram')
    plt.xlabel('Sample Index')
    plt.ylabel('Distance')
    out = os.path.join(ASSETS_DIR, filename)
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close()
    return out


def plot_dbscan_search_heatmaps(results: list, best_params: dict, filename_prefix: str = 'dbscan_search') -> tuple[str, str]:
    eps_values = sorted(list(set([r['eps'] for r in results])))
    min_samples_values = sorted(list(set([r['min_samples'] for r in results])))
    n_clusters_matrix = np.zeros((len(min_samples_values), len(eps_values)))
    noise_ratio_matrix = np.zeros((len(min_samples_values), len(eps_values)))

    for r in results:
        i = min_samples_values.index(r['min_samples'])
        j = eps_values.index(r['eps'])
        n_clusters_matrix[i, j] = r['n_clusters']
        noise_ratio_matrix[i, j] = r['noise_ratio']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    im1 = ax1.imshow(n_clusters_matrix, aspect='auto')
    ax1.set_title('Number of Clusters')
    ax1.set_xlabel('eps')
    ax1.set_ylabel('min_samples')
    ax1.set_xticks(range(len(eps_values)))
    ax1.set_yticks(range(len(min_samples_values)))
    ax1.set_xticklabels([f'{e:.2f}' for e in eps_values], rotation=45)
    ax1.set_yticklabels(min_samples_values)
    fig.colorbar(im1, ax=ax1)

    im2 = ax2.imshow(noise_ratio_matrix, aspect='auto')
    ax2.set_title('Noise Ratio')
    ax2.set_xlabel('eps')
    ax2.set_ylabel('min_samples')
    ax2.set_xticks(range(len(eps_values)))
    ax2.set_yticks(range(len(min_samples_values)))
    ax2.set_xticklabels([f'{e:.2f}' for e in eps_values], rotation=45)
    ax2.set_yticklabels(min_samples_values)
    fig.colorbar(im2, ax=ax2)

    suptitle = (
        f"Best: eps={best_params.get('eps'):.3f}, min_samples={best_params.get('min_samples')}\n"
        f"(Clusters: {best_params.get('n_clusters')}, Noise: {best_params.get('noise_ratio'):.2%}, "
        f"Silhouette: {best_params.get('silhouette'):.3f})"
    )
    fig.suptitle(suptitle)
    out1 = os.path.join(ASSETS_DIR, f"{filename_prefix}_clusters.png")
    out2 = os.path.join(ASSETS_DIR, f"{filename_prefix}_noise.png")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(out1, dpi=180)
    fig.savefig(out2, dpi=180)
    plt.close(fig)
    return out1, out2
