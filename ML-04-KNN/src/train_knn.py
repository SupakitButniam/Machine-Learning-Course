## Create labels, select K and evaluate
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

K_VALUES = [3, 5, 7, 11, 15, 21]
TASKS = {
    "five_classes": ("5 classes (N, S, V, F, Q)", ["N", "S", "V", "F", "Q"]),
    "binary": ("2 classes (Normal / Abnormal)", ["Normal", "Abnormal"]),
}


def run_experiment(root, data, key):
    title, names = TASKS[key]
    label = (lambda y: (y != 0).astype(int)) if key == "binary" else (lambda y: y)

    X_train, y_train = data["train"]
    X_val, y_val = data["val"]
    scaler = StandardScaler().fit(X_train)
    A, B = scaler.transform(X_train), scaler.transform(X_val)
    scores = []
    for k in K_VALUES:
        model = KNeighborsClassifier(n_neighbors=k, n_jobs=-1).fit(A, label(y_train))
        scores.append(f1_score(label(y_val), model.predict(B), average="macro"))
        print(f"{key}: K={k} validation macro F1={scores[-1]:.4f}")
    best_k = K_VALUES[scores.index(max(scores))]  ## ties choose the smaller K

    ## Refit on the whole training file, then test once
    X, y = data["full"]
    X_test, y_test = data["test"]
    scaler = StandardScaler().fit(X)
    A, B = scaler.transform(X), scaler.transform(X_test)
    truth = label(y_test)
    pred = KNeighborsClassifier(n_neighbors=best_k, n_jobs=-1).fit(A, label(y)).predict(B)
    base = DummyClassifier(strategy="most_frequent").fit(A, label(y)).predict(B)

    ids = list(range(len(names)))
    report = classification_report(truth, pred, labels=ids, target_names=names,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(root / f"outputs/tables/{key}_report.csv")
    pd.DataFrame({"actual": truth, "predicted": pred}).to_csv(
        root / f"outputs/predictions/{key}_predictions.csv", index=False)

    avg = dict(average="macro", zero_division=0)
    summary = {
        "experiment": title, "k": best_k,
        "accuracy": accuracy_score(truth, pred),
        "precision": precision_score(truth, pred, **avg),
        "recall": recall_score(truth, pred, **avg),
        "f1_macro": f1_score(truth, pred, **avg),
        "f1_weighted": f1_score(truth, pred, average="weighted"),
        "baseline_accuracy": accuracy_score(truth, base),
        "baseline_f1_macro": f1_score(truth, base, **avg),
    }
    return {"key": key, "title": title, "names": names, "scores": scores, "report": report,
            "summary": summary, "matrix": confusion_matrix(truth, pred, labels=ids)}
