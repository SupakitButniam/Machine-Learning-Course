"""Data preparation: standardization and dimensionality reduction (PCA)."""
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def scale_features(X):
    """Standardize every feature to mean 0 and standard deviation 1."""
    return StandardScaler().fit_transform(X)


def reduce_dimensions(X_scaled, variance=0.95, seed=42):
    """Keep as many principal components as needed to explain `variance` of the data."""
    pca = PCA(n_components=variance, random_state=seed)
    X_pca = pca.fit_transform(X_scaled)
    return X_pca, pca


def preprocess(X, variance=0.95, seed=42):
    """Scale and then reduce the dimensions. Returns (X_pca, fitted PCA)."""
    X_scaled = scale_features(X)
    return reduce_dimensions(X_scaled, variance, seed)
