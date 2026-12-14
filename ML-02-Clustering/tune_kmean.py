"""Choose the number of clusters (k) with the Elbow method and the Silhouette score."""
import pandas as pd
from sklearn.metrics import silhouette_score

from k_mean import run_kmeans


def tune_k(X, k_min=2, k_max=10, sil_sample=5000, seed=42):
    """Fit K-Means for each k and return a table of inertia and silhouette."""
    rows = []
    for k in range(k_min, k_max + 1):
        model = run_kmeans(X, k, seed=seed)
        sample_size = sil_sample if len(X) > sil_sample else None
        sil = silhouette_score(X, model.labels_, sample_size=sample_size, random_state=seed)
        rows.append({"k": k, "inertia": model.inertia_, "silhouette": sil})
    return pd.DataFrame(rows)
