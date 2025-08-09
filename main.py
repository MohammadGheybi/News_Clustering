import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics import silhouette_score

from src.data_preprocessing import preprocess_text
from src.clustering_models import (
    elbow_distortions, run_kmeans, run_dbscan, optimize_dbscan_parameters, run_hierarchical_linkage
)
from src.visualization import (
    plot_elbow, plot_pca_scatter, plot_hierarchical_dendrogram, plot_dbscan_search_heatmaps
)

DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'dataset.csv')


def ensure_nltk_resources():
    import nltk
    resources = [
        ('tokenizers/punkt', 'punkt'),
        ('taggers/averaged_perceptron_tagger', 'averaged_perceptron_tagger'),
        ('corpora/wordnet', 'wordnet'),
        ('corpora/omw-1.4', 'omw-1.4'),
        ('tokenizers/punkt_tab', 'punkt_tab'),
        ('taggers/averaged_perceptron_tagger_eng', 'averaged_perceptron_tagger_eng'),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name)


def main():
    ensure_nltk_resources()

    data = pd.read_csv(DATA_PATH)
    assert 'document' in data.columns, "dataset.csv must contain a 'document' column"

    data['processed'] = data['document'].apply(preprocess_text)

    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(data['processed'].tolist(), show_progress_bar=True)
    embeddings_array = np.array(embeddings)

    # K-Means + Elbow
    k_values, distortions = elbow_distortions(embeddings_array, 2, 14)
    plot_elbow(k_values, distortions, filename='elbow.png')

    optimal_k = 5
    kmeans_labels, _ = run_kmeans(embeddings_array, optimal_k)
    plot_pca_scatter(embeddings_array, kmeans_labels, f'K-Means (K={optimal_k})', 'kmeans_pca.png')
    print('KMeans silhouette:', round(silhouette_score(embeddings_array, kmeans_labels), 3))

    # DBSCAN search
    best_params, results = optimize_dbscan_parameters(embeddings_array, np.linspace(0.3, 3.0, 20), range(5, 31, 2))
    plot_dbscan_search_heatmaps(results, best_params, filename_prefix='dbscan_search')

    dbscan_labels, _ = run_dbscan(embeddings_array, best_params['eps'], best_params['min_samples'])
    plot_pca_scatter(embeddings_array, dbscan_labels, 'DBSCAN (best params)', 'dbscan_pca.png')
    print('DBSCAN silhouette:', round(silhouette_score(embeddings_array, dbscan_labels), 3))

    # Hierarchical
    linkage_matrix = run_hierarchical_linkage(embeddings_array, method='ward')
    plot_hierarchical_dendrogram(linkage_matrix, filename='dendrogram.png')

    from scipy.cluster.hierarchy import fcluster
    hierarchical_labels = fcluster(linkage_matrix, t=5, criterion='maxclust')
    plot_pca_scatter(embeddings_array, hierarchical_labels, 'Hierarchical (PCA Reduced)', 'hierarchical_pca.png')
    print('Hierarchical silhouette:', round(silhouette_score(embeddings_array, hierarchical_labels), 3))

    # Print sample texts
    def print_samples(labels, name):
        df = pd.DataFrame({'Cluster': labels, 'Text': data['document']})
        for cluster in sorted(set(labels)):
            subset = df[df['Cluster'] == cluster]
            if len(subset) == 0:
                continue
            print(f"\nSamples from {name} cluster {cluster}:")
            print('\n'.join(f"  - {t}" for t in subset['Text'].sample(min(3, len(subset)), random_state=40)))

    print_samples(kmeans_labels, 'KMeans')
    print_samples(dbscan_labels, 'DBSCAN')
    print_samples(hierarchical_labels, 'Hierarchical')


if __name__ == '__main__':
    main()
