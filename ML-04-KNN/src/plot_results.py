## Result graphs, workflow image and README results
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from src.train_knn import K_VALUES


def save(fig, root, name):
    fig.tight_layout()
    fig.savefig(root / "outputs/figures" / name, dpi=150)
    plt.close(fig)


def make_plots(root, data, results, summary):
    X, y = data["full"]
    names = results[0]["names"]

    fig, axes = plt.subplots(5, 1, figsize=(8, 10), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(X[y == i][0])
        ax.set_title(f"Class {names[i]}")
    save(fig, root, "ecg_samples.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(names, np.bincount(y, minlength=5))
    ax.set_yscale("log")
    ax.set_title("Training class distribution (log scale)")
    save(fig, root, "class_distribution.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    table = {"K": K_VALUES}
    for r in results:
        ax.plot(K_VALUES, np.array(r["scores"]) * 100, marker="o", label=r["title"])
        table[r["key"]] = r["scores"]
    pd.DataFrame(table).to_csv(root / "outputs/tables/k_comparison.csv", index=False)
    ax.set(xlabel="K", ylabel="Validation macro F1 (%)")
    ax.legend()
    ax.grid(alpha=.3)
    save(fig, root, "k_comparison.png")

    fig, axes = plt.subplots(1, len(results), figsize=(11, 5))
    for ax, r in zip(axes, results):
        m = r["matrix"]
        percent = m / np.maximum(m.sum(axis=1, keepdims=True), 1) * 100
        ConfusionMatrixDisplay(percent, display_labels=r["names"]).plot(
            ax=ax, cmap="Blues", values_format=".1f", colorbar=False,
            im_kw={"vmin": 0, "vmax": 100})
        ax.set_title(r["title"])
    save(fig, root, "confusion_matrices.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    pos = np.arange(len(summary))
    ax.bar(pos - .2, summary.f1_macro * 100, .4, label="KNN")
    ax.bar(pos + .2, summary.baseline_f1_macro * 100, .4, label="Baseline")
    ax.set_xticks(pos, summary.experiment)
    ax.set_ylabel("Test macro F1 (%)")
    ax.legend()
    save(fig, root, "experiment_comparison.png")

    steps = ["Load train / test CSV", "Check missing values", "Stratified train / validation split",
             "StandardScaler (fit on training only)", "Select K by validation macro F1",
             "Refit on full training file", "Predict test set", "Metrics, graphs and CSV"]
    fig, ax = plt.subplots(figsize=(6, 9))
    for i, step in enumerate(steps):
        top = len(steps) - i
        ax.text(.5, top, step, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=.6", fc="#e8f0fe", ec="#3367d6"))
        if i < len(steps) - 1:
            ax.annotate("", (.5, top - .72), (.5, top - .28), arrowprops=dict(arrowstyle="->"))
    ax.set(xlim=(0, 1), ylim=(.4, len(steps) + .6))
    ax.axis("off")
    save(fig, root, "workflow.png")


def table(header, rows):
    lines = [header, ["---"] * len(header)] + rows
    return "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in lines)


def write_readme(root, results, summary):
    f = lambda v: f"{v:.4f}"
    text = "### Classification performance (test set)\n\n"
    text += table(["Experiment", "K", "Accuracy", "Precision", "Recall", "F1 (macro)",
                   "Baseline accuracy", "Baseline F1"],
                  [[s.experiment, s.k, f(s.accuracy), f(s.precision), f(s.recall), f(s.f1_macro),
                    f(s.baseline_accuracy), f(s.baseline_f1_macro)] for s in summary.itertuples()])
    for r in results:
        rows = [[n, f(r["report"][n]["precision"]), f(r["report"][n]["recall"]),
                 f(r["report"][n]["f1-score"]), int(r["report"][n]["support"])] for n in r["names"]]
        text += f"\n\n### {r['title']}\n\n" + table(["Class", "Precision", "Recall", "F1", "Support"], rows)
    text += "\n\n### Validation macro F1 by K\n\n" + table(
        ["K"] + [r["title"] for r in results],
        [[k] + [f(r["scores"][i]) for r in results] for i, k in enumerate(K_VALUES)])

    path = root / "README.md"
    before = path.read_text(encoding="utf-8").split("<!-- RESULTS -->")[0]
    after = path.read_text(encoding="utf-8").split("<!-- END -->")[1]
    path.write_text(f"{before}<!-- RESULTS -->\n{text}\n<!-- END -->{after}", encoding="utf-8")
