"""Evaluation of the clusters: internal metrics, external metrics and a crosstab."""
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def purity(y_true, labels):
    """Fraction of samples that belong to the majority class of their cluster."""
    ct = pd.crosstab(labels, y_true)
    return ct.max(axis=1).sum() / len(y_true)


def baseline_purity(y_true):
    """Purity of a trivial model that puts everything in the majority class."""
    return pd.Series(y_true).value_counts(normalize=True).max()


def internal_metrics(X, labels, sil_sample=5000, seed=42):
    """Metrics that do not use the true labels."""
    sample_size = sil_sample if len(X) > sil_sample else None
    return {
        "Silhouette": silhouette_score(X, labels, sample_size=sample_size, random_state=seed),
        "Davies-Bouldin (lower=better)": davies_bouldin_score(X, labels),
        "Calinski-Harabasz": calinski_harabasz_score(X, labels),
    }


def external_metrics(y_true, labels):
    """Metrics that compare the clusters with the true classes."""
    return {
        "ARI": adjusted_rand_score(y_true, labels),
        "NMI": normalized_mutual_info_score(y_true, labels),
        "Purity": purity(y_true, labels),
    }


def evaluate(X, y_true, labels, seed=42):
    """Return all metrics in one dictionary (rounded to 3 decimals)."""
    scores = {}
    scores.update(internal_metrics(X, labels, seed=seed))
    scores.update(external_metrics(y_true, labels))
    return {name: round(float(value), 3) for name, value in scores.items()}


def cluster_class_table(y_true, labels):
    """Crosstab: rows = cluster, columns = true class."""
    return pd.crosstab(labels, y_true, rownames=["cluster"], colnames=["true class"])
