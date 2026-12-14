"""K-Means model."""
from sklearn.cluster import KMeans


def run_kmeans(X, k, n_init=10, seed=42):
    """Fit K-Means with k clusters and return the fitted model."""
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)
