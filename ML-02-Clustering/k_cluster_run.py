"""Run the full ECG heartbeat clustering pipeline.

Example:
    python k_cluster_run.py --data-dir ECG-dataset

Outputs: figures/ (plots) and results/ (csv tables).
"""
import argparse
import os

import pandas as pd

import evaluation
import load_data
import plot_result
import preprocess
import tune_kmean
from k_mean import run_kmeans

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser(description="K-Means clustering of ECG heartbeats")
    p.add_argument("--data-dir", default=os.path.join(BASE_DIR, "ECG-dataset"),
                   help="folder that contains mitbih_train.csv (sub-folders are searched)")
    p.add_argument("--fig-dir", default=os.path.join(BASE_DIR, "figures"))
    p.add_argument("--result-dir", default=os.path.join(BASE_DIR, "results"))
    p.add_argument("--sample-size", type=int, default=10000,
                   help="rows in the stratified sample (imbalanced experiment)")
    p.add_argument("--per-class", type=int, default=500,
                   help="rows per class in the balanced experiment")
    p.add_argument("--ks", type=int, nargs="+", default=[2, 5],
                   help="values of k to evaluate")
    p.add_argument("--k-min", type=int, default=2)
    p.add_argument("--k-max", type=int, default=10)
    p.add_argument("--variance", type=float, default=0.95,
                   help="variance kept by PCA")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-balanced", action="store_true",
                   help="skip the extra balanced-sample experiment")
    return p.parse_args()


def run_experiment(name, sample_df, args, tune=False):
    print(f"\n=== Experiment: {name} ({len(sample_df)} rows) ===")
    X, y = load_data.split_xy(sample_df)

    # Data preparation: StandardScaler -> PCA
    X_pca, pca = preprocess.preprocess(X, args.variance, args.seed)
    print(f"PCA components kept: {X_pca.shape[1]}")
    plot_result.plot_pca_variance(pca, os.path.join(args.fig_dir, f"pca_variance_{name}.png"))

    # Choose k (Elbow + Silhouette)
    if tune:
        tune_df = tune_kmean.tune_k(X_pca, args.k_min, args.k_max, seed=args.seed)
        print(tune_df.round(3).to_string(index=False))
        tune_df.to_csv(os.path.join(args.result_dir, f"tuning_{name}.csv"), index=False)
        plot_result.plot_tuning(tune_df, os.path.join(args.fig_dir, f"tuning_{name}.png"))

    # Learning + evaluation
    rows = []
    for k in args.ks:
        model = run_kmeans(X_pca, k, seed=args.seed)
        labels = model.labels_

        scores = {"k": k}
        scores.update(evaluation.evaluate(X_pca, y, labels, seed=args.seed))
        scores["Purity baseline"] = round(float(evaluation.baseline_purity(y)), 3)
        rows.append(scores)

        table = evaluation.cluster_class_table(y, labels)
        table.to_csv(os.path.join(args.result_dir, f"crosstab_{name}_k{k}.csv"))
        print(f"\nCrosstab k={k} (rows = cluster, columns = true class)")
        print(table)

        plot_result.plot_clusters(X_pca, X, labels, k,
                                  os.path.join(args.fig_dir, f"clusters_{name}_k{k}.png"),
                                  title=f"({name})")

    metrics = pd.DataFrame(rows).set_index("k")
    metrics.to_csv(os.path.join(args.result_dir, f"metrics_{name}.csv"))
    print("\nMetrics:")
    print(metrics.to_string())
    return metrics


def main():
    args = parse_args()
    os.makedirs(args.fig_dir, exist_ok=True)
    os.makedirs(args.result_dir, exist_ok=True)

    df = load_data.load_data(args.data_dir)
    counts = load_data.summarize(df)
    counts.to_csv(os.path.join(args.result_dir, "class_distribution.csv"), header=["count"])

    all_metrics = {}
    imbalanced = load_data.stratified_sample(df, args.sample_size, args.seed)
    all_metrics["imbalanced"] = run_experiment("imbalanced", imbalanced, args, tune=True)

    if not args.skip_balanced:
        balanced = load_data.balanced_sample(df, args.per_class, args.seed)
        all_metrics["balanced"] = run_experiment("balanced", balanced, args)
        comparison = pd.concat(all_metrics, names=["experiment"])
        comparison.to_csv(os.path.join(args.result_dir, "comparison.csv"))
        print("\nComparison (imbalanced vs balanced):")
        print(comparison.to_string())


if __name__ == "__main__":
    main()
