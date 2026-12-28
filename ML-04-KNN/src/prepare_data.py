## Read, clean and split the data
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


def find_file(root, name):
    ## Search the local _data folder first, then Kaggle inputs
    for base in [root / "data", Path("/kaggle/input")]:
        found = sorted(base.rglob(name)) if base.exists() else []
        if found:
            return found[0]
    raise FileNotFoundError(f"{name} not found. Add the dataset or copy it into data/")


def load_data(root):
    frames, checks = {}, []
    for part in ["train", "test"]:
        df = pd.read_csv(find_file(root, f"mitbih_{part}.csv"), header=None)
        clean = df.dropna()
        checks.append({"file": part, "rows": len(df), "rows_with_missing": len(df) - len(clean)})
        frames[part] = (clean.iloc[:, :-1].to_numpy("float32"), clean.iloc[:, -1].to_numpy(int))
    pd.DataFrame(checks).to_csv(root / "outputs/tables/data_checks.csv", index=False)
    X, y = frames["train"]
    ## Validation comes from the training file only
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    return {"train": (X_train, y_train), "val": (X_val, y_val), "full": (X, y), "test": frames["test"]}
