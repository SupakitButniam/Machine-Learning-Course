"""Load the ECG Heartbeat dataset (MIT-BIH) and build samples for clustering."""
import os

import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_COL = 187  # columns 0-186 are signal values, column 187 is the class label
LABEL_NAMES = {
    0: "N (Normal)",
    1: "S (Supraventricular)",
    2: "V (Ventricular)",
    3: "F (Fusion)",
    4: "Q (Unknown)",
}


def find_csv(data_dir, filename="mitbih_train.csv"):
    """Return the path of `filename` inside data_dir (sub-folders are searched too)."""
    direct = os.path.join(data_dir, filename)
    if os.path.isfile(direct):
        return direct
    for root, _, files in os.walk(data_dir):
        if filename in files:
            return os.path.join(root, filename)
    raise FileNotFoundError(
        f"Cannot find {filename} under '{data_dir}'. "
        "Download the dataset from Kaggle (shayanfazeli/heartbeat) and pass --data-dir."
    )


def load_data(data_dir, filename="mitbih_train.csv"):
    """Read the CSV file (it has no header row)."""
    path = find_csv(data_dir, filename)
    print(f"Loading {path}")
    return pd.read_csv(path, header=None)


def summarize(df):
    """Print basic information about the raw dataset and return the class counts."""
    print("Shape:", df.shape)
    print("Missing values:", int(df.isna().sum().sum()))
    print("Duplicated rows:", int(df.duplicated().sum()))
    counts = df[LABEL_COL].astype(int).value_counts().sort_index()
    for k, v in counts.items():
        print(f"Class {k} {LABEL_NAMES.get(k, k)}: {v} ({v / len(df) * 100:.1f}%)")
    return counts


def split_xy(df):
    """Separate signal values X from labels y (labels are used for evaluation only)."""
    X = df.iloc[:, :LABEL_COL].values
    y = df.iloc[:, LABEL_COL].astype(int).values
    return X, y


def stratified_sample(df, n=10000, seed=42):
    """Random sample of n rows that keeps the original class proportions."""
    if n >= len(df):
        return df
    sample, _ = train_test_split(df, train_size=n, stratify=df[LABEL_COL], random_state=seed)
    return sample


def balanced_sample(df, per_class=500, seed=42):
    """Random sample with the same number of rows from every class."""
    parts = []
    for c in sorted(df[LABEL_COL].astype(int).unique()):
        rows = df[df[LABEL_COL].astype(int) == c]
        parts.append(rows.sample(n=min(per_class, len(rows)), random_state=seed))
    return pd.concat(parts)
