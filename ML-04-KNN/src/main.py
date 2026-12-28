## Coordinates all experiment steps
from pathlib import Path
import pandas as pd
from src.prepare_data import load_data
from src.train_knn import run_experiment
from src.improve_knn import run_analysis
from src.neighbors import show_neighbors
from src.plot_results import make_plots, write_readme

ROOT = Path(__file__).resolve().parents[1]


def run():
    for name in ["tables", "figures", "predictions"]:
        (ROOT / "outputs" / name).mkdir(parents=True, exist_ok=True)
    data = load_data(ROOT)
    results = [run_experiment(ROOT, data, key) for key in ["five_classes", "binary"]]
    summary = pd.DataFrame([r["summary"] for r in results])
    summary.to_csv(ROOT / "outputs/tables/experiment_summary.csv", index=False)
    make_plots(ROOT, data, results, summary)
    write_readme(ROOT, results, summary)
    run_analysis(ROOT, data, results[0]["summary"]["k"])
    show_neighbors(ROOT, data, results[0]["summary"]["k"])
    print(summary.to_string(index=False))
