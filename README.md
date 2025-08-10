# Unsupervised Clustering of News Documents

This project explores the unsupervised clustering of news articles using modern NLP techniques. It involves text preprocessing, sentence embedding with Sentence-Transformers, and a comparative analysis of three major clustering algorithms: K-Means, DBSCAN, and Hierarchical Clustering.

## 📊 The Dataset

The data used in this project is from the well-known **20 Newsgroups dataset**. This classic dataset consists of text documents collected from Usenet newsgroups from the early 1990s. It spans a wide range of topics, from technology and sports to politics and religion. Its diverse and sometimes noisy nature (e.g., headers, quoted text) makes it an excellent benchmark for text clustering and classification tasks.

---

## 📋 Project Pipeline

The project follows a comprehensive machine learning workflow:

1.  **Text Preprocessing**: Raw text from news articles is cleaned, tokenized, and lemmatized using NLTK with Part-of-Speech (POS) tagging to ensure high-quality text representation.
2.  **Sentence Embedding**: The preprocessed text is converted into high-dimensional vectors using the `all-MiniLM-L6-v2` model from the Sentence-Transformers library.
3.  **Model Training & Hyperparameter Tuning**:
    * **K-Means**: The optimal number of clusters (K) is determined using the Elbow Method.
    * **DBSCAN**: A custom grid search is performed to find the optimal `eps` and `min_samples` parameters based on Silhouette Score and noise ratio.
    * **Hierarchical Clustering**: A dendrogram is generated to visualize the data hierarchy.
4.  **Evaluation & Interpretation**:
    * **Quantitative**: The performance of each algorithm is measured using the Silhouette Score.
    * **Qualitative**: Random samples from each identified cluster are saved to text files for manual inspection of thematic coherence.
    * **Visualization**: PCA is used to reduce the embedding dimensionality for 2D visualization of the clusters.

---

## 🛠️ Tech Stack

- **Language:** Python
- **Libraries:** Pandas, NLTK, Scikit-learn, Sentence-Transformers, Matplotlib, TQDM

---

### Installation

1.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```
2.  Download required NLTK data by running the setup script:
    ```bash
    python scripts/download_nltk_data.py
    ```

### Usage

To run the full analysis pipeline from start to finish, execute the main script:
```bash
python main.py