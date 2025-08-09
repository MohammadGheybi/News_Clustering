# %% [markdown]
# Mohammad Mahdi Gheybi 
# 810600111

# %% [markdown]
# ## Preprocessing Dataset

# %%
import pandas as pd

data = pd.read_csv('dataset.csv')

# %%
data.info()

# %%
print(data.loc[900]['document'])
data.head(10)

# %%
import re
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet


custom_stop_words = [
    # Prepositions
    'about', 'above', 'across', 'after', 'against', 'along', 'among', 'around', 
    'at', 'before', 'behind', 'below', 'beneath', 'beside', 'between', 
    'beyond', 'by', 'concerning', 'despite', 'down', 'during', 'except', 
    'for', 'from', 'in', 'inside', 'into', 'like', 'near', 'of', 'off', 
    'on', 'onto', 'out', 'outside', 'over', 'past', 'since', 'through', 
    'throughout', 'till', 'to', 'toward', 'under', 'underneath', 'until', 
    'up', 'upon', 'with', 'within', 'without',

    # Pronouns
    'i', 'me', 'my', 'mine', 'myself', 
    'you', 'your', 'yours', 'yourself', 'yourselves',
    'he', 'him', 'his', 'himself',
    'she', 'her', 'hers', 'herself',
    'it', 'its', 'itself',
    'we', 'us', 'our', 'ours', 'ourselves',
    'they', 'them', 'their', 'theirs', 'themselves',
    'this', 'that', 'these', 'those',

    # Conjunctions
    'and', 'or', 'but', 'nor', 'yet', 'so', 'for',

    # Articles and Determiners
    'the', 'a', 'an', 'some', 'any', 'each', 'every', 'either', 'neither', 
    'all', 'both', 'few', 'many', 'several',

    # Other Common Function Words
    'is', 'am', 'are', 'was', 'were', 'be', 'being', 'been', 'do', 'does', 
    'did', 'doing', 'has', 'have', 'had', 'having', 'will', 'shall', 'should', 
    'can', 'could', 'may', 'might', 'must', 'ought', 'would',

    # Miscellaneous
    'not', 'no', 'only', 'own', 'same', 'such', 'than', 'too', 'very'
]

lemmatizer = WordNetLemmatizer()

def get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN  

def preprocess_text(text):
    
    text = text.lower()
    
    text = re.sub(r'[^a-z\s]', '', text)
    
    tokens = nltk.word_tokenize(text)
    processed_tokens = [word for word in tokens if word not in custom_stop_words]
    
    pos_tags = nltk.pos_tag(processed_tokens)
    
    lemmatized_tokens = [
        lemmatizer.lemmatize(word, get_wordnet_pos(tag))
        for word, tag in pos_tags
    ]
    return ' '.join(lemmatized_tokens)


# %%
data['processed'] = data['document'].apply(preprocess_text)

# %%
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

embeddings = model.encode(data['processed'].tolist(), show_progress_bar=True)

embeddings_array = np.array(embeddings)

# %%
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Elbow Method to find optimal K
distortions = []
K_range = range(2, 15) 

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(embeddings_array)
    distortions.append(kmeans.inertia_)

# Plot Elbow Method
plt.figure(figsize=(8, 5))
plt.plot(K_range, distortions, marker='o')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Distortion (Inertia)')
plt.title('Elbow Method for Optimal K')
plt.show()


# %%
optimal_k = 5 
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
kmeans_labels = kmeans.fit_predict(embeddings_array)

# %%
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
reduced_embeddings = pca.fit_transform(embeddings_array)

plt.figure(figsize=(8, 6))
for cluster in range(optimal_k):
    cluster_points = reduced_embeddings[kmeans_labels == cluster]
    plt.scatter(cluster_points[:, 0], cluster_points[:, 1], label=f'Cluster {cluster}')

plt.title(f'K-Means Clustering with K={optimal_k}')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend()
plt.show()

unique, counts = np.unique(kmeans_labels, return_counts=True)
cluster_sizes = dict(zip(unique, counts))
print("Cluster Sizes:", cluster_sizes)


# %%
from sklearn.metrics import silhouette_score

sil_score = silhouette_score(embeddings_array, kmeans_labels)
print(f"Silhouette Score: {sil_score:.2f}")

# %%
kmeans_clusters = pd.DataFrame({
    "Cluster": kmeans_labels,
    "Text": data['document']
})
for cluster in range(optimal_k):  
    print(f"\nSamples from Cluster {cluster}:")
    cluster_data = kmeans_clusters[kmeans_clusters["Cluster"] == cluster]  
    samples = cluster_data["Text"].sample(3, random_state=40).values  
    for i, sample in enumerate(samples, start=1):
        print(f"  {i}. {sample}")

# %%
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
from tqdm import tqdm

def optimize_dbscan_parameters(embeddings_array, eps_range=None, min_samples_range=None):

    if eps_range is None:
        eps_range = np.linspace(0.1, 2.0, 20)
    if min_samples_range is None:
        min_samples_range = range(5, 51, 5)
    
    best_params = {
        'eps': None,
        'min_samples': None,
        'n_clusters': 0,
        'noise_ratio': 1.0,
        'silhouette': -1,
    }
    
    results = []
    
    total_iterations = len(eps_range) * len(min_samples_range)
    pbar = tqdm(total=total_iterations, desc="Searching parameters")
    
    for eps in eps_range:
        for min_samples in min_samples_range:
            dbscan = DBSCAN(eps=eps, min_samples=min_samples)
            labels = dbscan.fit_predict(embeddings_array)
            
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = list(labels).count(-1)
            noise_ratio = n_noise / len(labels)
            
            silhouette = -1
            if n_clusters >= 2 and n_noise < len(labels):
                try:
                    non_noise_mask = labels != -1
                    if np.sum(non_noise_mask) > 1:
                        silhouette = silhouette_score(
                            embeddings_array[non_noise_mask],
                            labels[non_noise_mask]
                        )
                except:
                    silhouette = -1
            
            results.append({
                'eps': eps,
                'min_samples': min_samples,
                'n_clusters': n_clusters,
                'noise_ratio': noise_ratio,
                'silhouette': silhouette
            })
            
            if (n_clusters >= 2 and  
                noise_ratio < 0.5 and  
                silhouette > best_params['silhouette']):  
                best_params = {
                    'eps': eps,
                    'min_samples': min_samples,
                    'n_clusters': n_clusters,
                    'noise_ratio': noise_ratio,
                    'silhouette': silhouette
                }
            
            pbar.update(1)
    
    pbar.close()
    
    plot_parameter_search_results(results, best_params)
    
    return best_params, results

def plot_parameter_search_results(results, best_params):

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
    ax1.set_xticklabels([f'{eps:.2f}' for eps in eps_values], rotation=45)
    ax1.set_yticklabels(min_samples_values)
    plt.colorbar(im1, ax=ax1)
    
    im2 = ax2.imshow(noise_ratio_matrix, aspect='auto')
    ax2.set_title('Noise Ratio')
    ax2.set_xlabel('eps')
    ax2.set_ylabel('min_samples')
    ax2.set_xticks(range(len(eps_values)))
    ax2.set_yticks(range(len(min_samples_values)))
    ax2.set_xticklabels([f'{eps:.2f}' for eps in eps_values], rotation=45)
    ax2.set_yticklabels(min_samples_values)
    plt.colorbar(im2, ax=ax2)
    
    plt.suptitle(f'Best Parameters: eps={best_params["eps"]:.3f}, '
                f'min_samples={best_params["min_samples"]}\n'
                f'(Clusters: {best_params["n_clusters"]}, '
                f'Noise Ratio: {best_params["noise_ratio"]:.2%}, '
                f'Silhouette: {best_params["silhouette"]:.3f})')
    
    plt.tight_layout()
    plt.show()

# %%
eps_range = np.linspace(0.3, 3.0, 20) 
min_samples_range = range(5, 31, 2)     
best_params, all_results = optimize_dbscan_parameters(
    embeddings_array,
    eps_range=eps_range,
    min_samples_range=min_samples_range
)

# %%
from sklearn.cluster import DBSCAN

dbscan = DBSCAN(eps=0.868, min_samples=22)  
dbscan_labels = dbscan.fit_predict(embeddings_array)

labels = dbscan.fit_predict(embeddings_array)
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = list(labels).count(-1)
print(f"Number of clusters: {n_clusters}")
print(f"Number of noise points: {n_noise}")

# %%
plt.figure(figsize=(8, 6))
plt.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], c=dbscan_labels, cmap='plasma', s=30, alpha=0.7)
plt.title('DBSCAN Clustering (PCA Reduced)')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.colorbar(label='Cluster')
plt.show()


# %%
sil_score = silhouette_score(embeddings_array, dbscan_labels)
print(f"Silhouette Score: {sil_score:.2f}")

# %%
dbscan_clusters = pd.DataFrame({
    "Cluster": dbscan_labels,
    "Text": data['document']
})
for cluster in set(dbscan_labels):
    print(f"\nSamples from Cluster {cluster}:")
    cluster_data = dbscan_clusters[dbscan_clusters["Cluster"] == cluster]
    if cluster == -1:
        print("  Noise points (outliers):")
    samples = cluster_data["Text"].sample(min(3, len(cluster_data)), random_state=40).values
    for i, sample in enumerate(samples, start=1):
        print(f"  {i}. {sample}")


# %%
from scipy.cluster.hierarchy import linkage, dendrogram

linkage_matrix = linkage(embeddings_array, method='ward')

plt.figure(figsize=(10, 7))
dendrogram(linkage_matrix)
plt.title('Hierarchical Clustering Dendrogram')
plt.xlabel('Sample Index')
plt.ylabel('Distance')
plt.show()


# %%
from scipy.cluster.hierarchy import fcluster

hierarchical_labels = fcluster(linkage_matrix, t=5, criterion='maxclust')


plt.figure(figsize=(8, 6))
plt.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], c=hierarchical_labels, cmap='cool', s=30, alpha=0.7)
plt.title('Hierarchical Clustering (PCA Reduced)')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.colorbar(label='Cluster')
plt.show()


# %%
sil_score = silhouette_score(embeddings_array, hierarchical_labels)
print(f"Silhouette Score: {sil_score:.2f}")

# %%
hierarchical_clusters = pd.DataFrame({
    "Cluster": hierarchical_labels,
    "Text": data['document']
})

for cluster in range(optimal_k):
    print(f"\nSamples from Cluster {cluster}:")
    cluster_data = hierarchical_clusters[hierarchical_clusters["Cluster"] == cluster]
    samples = cluster_data["Text"].sample(min(3, len(cluster_data)), random_state=30).values
    for i, sample in enumerate(samples, start=1):
        print(f"  {i}. {sample}")


