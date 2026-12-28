## Explain KNN decisions: plot a test beat next to its nearest training beats
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

NAMES = ["N", "S", "V", "F", "Q"]


def show_neighbors(root, data, k):
    X, y = data["full"]
    X_test, y_test = data["test"]
    scaler = StandardScaler().fit(X)
    model = KNeighborsClassifier(n_neighbors=k, n_jobs=-1).fit(scaler.transform(X), y)
    pred = model.predict(scaler.transform(X_test))

    ## One correct and one wrong example
    cases = [("correct", np.flatnonzero(pred == y_test)), ("wrong", np.flatnonzero(pred != y_test))]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharey=True, squeeze=False)
    for row, (title, found) in zip(axes, cases):
        if len(found) == 0:
            continue
        i = found[0]
        near = model.kneighbors(scaler.transform(X_test[[i]]), n_neighbors=3)[1][0]
        row[0].plot(X_test[i], color="crimson")
        row[0].set_title(f"Test ({title}): actual {NAMES[y_test[i]]}, KNN {NAMES[pred[i]]}")
        for rank, (ax, j) in enumerate(zip(row[1:], near), start=1):
            ax.plot(X[j])
            ax.plot(X_test[i], color="crimson", alpha=.3)
            ax.set_title(f"Neighbor {rank}: class {NAMES[y[j]]}")
    fig.tight_layout()
    fig.savefig(root / "outputs/figures/neighbors.png", dpi=150)
    plt.close(fig)
