## Extra study: can PCA or class balancing improve KNN on ECG beats?
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

NAMES = ["N", "S", "V", "F", "Q"]
MAX_PER_CLASS = 2500


def balance(X, y):
    ## Keep at most MAX_PER_CLASS beats of each class (training data only)
    rng = np.random.default_rng(42)
    keep = np.concatenate([
        rng.choice(np.flatnonzero(y == c), min((y == c).sum(), MAX_PER_CLASS), replace=False)
        for c in np.unique(y)])
    return X[keep], y[keep]


def run_analysis(root, data, k):
    X_test, y_test = data["test"]
    rows = []
    for method, use_pca, use_balance in [("Original", False, False), ("PCA", True, False),
                                         ("Balanced", False, True), ("PCA + Balanced", True, True)]:
        X, y = balance(*data["full"]) if use_balance else data["full"]
        scaler = StandardScaler().fit(X)
        A, B = scaler.transform(X), scaler.transform(X_test)
        if use_pca:
            pca = PCA(n_components=0.95, random_state=42).fit(A)
            A, B = pca.transform(A), pca.transform(B)
        model = KNeighborsClassifier(n_neighbors=k, n_jobs=-1).fit(A, y)
        start = time.perf_counter()
        pred = model.predict(B)
        seconds = time.perf_counter() - start
        recalls = recall_score(y_test, pred, labels=range(5), average=None, zero_division=0)
        rows.append({"method": method, "train_rows": len(y), "features": A.shape[1],
                     "accuracy": accuracy_score(y_test, pred),
                     "f1_macro": f1_score(y_test, pred, average="macro"),
                     **{f"recall_{n}": r for n, r in zip(NAMES, recalls)},
                     "predict_seconds": seconds})
    table = pd.DataFrame(rows)
    table.to_csv(root / "outputs/tables/improvement_comparison.csv", index=False)

    ax = table.set_index("method")[[f"recall_{n}" for n in NAMES]].plot.bar(figsize=(9, 4), rot=0)
    ax.set(ylabel="Test recall", xlabel="")
    ax.legend(NAMES, ncol=5, loc="lower center", bbox_to_anchor=(.5, 1))
    plt.tight_layout()
    plt.savefig(root / "outputs/figures/improvement_recall.png", dpi=150)
    plt.close()

    write_section(root, table, k)


def write_section(root, table, k):
    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + " --- |" * len(cols)]
    for row in table.to_dict("records"):
        cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row.values()]
        lines.append("| " + " | ".join(cells) + " |")

    ## Short findings computed from the real results
    base = table.iloc[0]
    notes = [f"- **{r.method}**: Macro F1 เปลี่ยน {r.f1_macro - base.f1_macro:+.4f} "
             f"ใช้เวลาทำนาย {r.predict_seconds / base.predict_seconds:.2f} เท่าของแบบเดิม"
             for r in table.iloc[1:].itertuples()]
    path = root / "README.md"
    text = path.read_text(encoding="utf-8")
    before, rest = text.split("<!-- ANALYSIS -->")
    after = rest.split("<!-- END ANALYSIS -->")[1]
    body = f"จำแนก 5 คลาส, K = {k}\n\n" + "\n".join(lines) + "\n\n" + "\n".join(notes)
    path.write_text(f"{before}<!-- ANALYSIS -->\n{body}\n<!-- END ANALYSIS -->{after}", encoding="utf-8")
