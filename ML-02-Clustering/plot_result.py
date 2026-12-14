"""Plots: PCA variance, k selection and the clustering result."""
import matplotlib

matplotlib.use("Agg")  # save figures to files, no display needed
import matplotlib.pyplot as plt
import numpy as np


def plot_pca_variance(pca, save_path):
    plt.figure(figsize=(6, 4))
    plt.plot(np.cumsum(pca.explained_variance_ratio_))
    plt.axhline(0.95, color="red", linestyle="--")
    plt.xlabel("Number of components")
    plt.ylabel("Cumulative explained variance")
    plt.title("PCA explained variance")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_tuning(tune_df, save_path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(tune_df["k"], tune_df["inertia"], "o-")
    ax[0].set_title("Elbow method")
    ax[0].set_xlabel("k")
    ax[0].set_ylabel("Inertia")
    ax[1].plot(tune_df["k"], tune_df["silhouette"], "o-")
    ax[1].set_title("Silhouette score")
    ax[1].set_xlabel("k")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_clusters(X_pca, X, labels, k, save_path, title=""):
    """Left: PCA 2D scatter. Right: mean ECG waveform of each cluster."""
    colors = plt.get_cmap("tab10").colors
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))

    for c in range(k):
        m = labels == c
        ax[0].scatter(X_pca[m, 0], X_pca[m, 1], s=5, color=colors[c % len(colors)],
                      label=f"Cluster {c}")
    ax[0].set_title(f"K-Means (k={k}) on PCA 2D {title}".strip())
    ax[0].set_xlabel("PC1")
    ax[0].set_ylabel("PC2")
    ax[0].legend(markerscale=3)

    for c in range(k):
        m = labels == c
        ax[1].plot(X[m].mean(axis=0), color=colors[c % len(colors)],
                   label=f"Cluster {c} (n={int(m.sum())})")
    ax[1].set_title("Mean ECG waveform per cluster")
    ax[1].set_xlabel("Time step")
    ax[1].set_ylabel("Amplitude")
    ax[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
