"""Generate confusion matrices for CPU and GPU runs.

Usage (PowerShell):
    python .\generate_confusion_matrix.py

This script:
- loads the preprocessed dataset using the project's `Config` settings
- reproduces the train/test split (same `test_size` and `random_state`)
- reads `results.json` files under `outputs/*cpu_baseline*` and `outputs/*gpu_parallel*`
- regenerates and saves confusion matrices into each run's `plots` folder
"""
import os
import json
import glob
import numpy as np
from sklearn.model_selection import train_test_split

from config import Config
from utils import plot_confusion_matrix, load_preprocessed_data


def find_result_files(base_dir: str):
    patterns = [
        os.path.join(base_dir, 'outputs', 'cpu_baseline_*', 'results.json'),
        os.path.join(base_dir, 'outputs', 'gpu_parallel_*', 'results.json'),
    ]
    files = []
    for p in patterns:
        files.extend(glob.glob(p))
    return sorted(files)


def regenerate_cm_for_result(result_path: str, X, y, config: Config):
    run_dir = os.path.dirname(result_path)
    try:
        with open(result_path, 'r') as f:
            results = json.load(f)
    except Exception as e:
        print(f"Could not read {result_path}: {e}")
        return

    y_pred = results.get('y_pred')
    if y_pred is None:
        print(f"No 'y_pred' in {result_path}, skipping")
        return

    y_pred = np.array(y_pred).astype(int)

    # reproduce test split
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=config.data.test_size,
        random_state=config.data.random_state, stratify=y
    )

    if len(y_pred) != len(y_test):
        print(f"Length mismatch for {result_path}: y_pred={len(y_pred)}, y_test={len(y_test)}. Skipping.")
        return

    plots_dir = os.path.join(os.path.dirname(result_path), 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    save_path = os.path.join(plots_dir, 'confusion_matrix_regenerated.png')

    # use project's plotting util
    plot_confusion_matrix(y_test, y_pred, save_path=save_path, normalize=config.analysis.normalize_cm)

    print(f"Regenerated confusion matrix saved: {save_path}")


def main():
    base_dir = os.path.dirname(__file__)
    config = Config()

    # load data
    data_path = config.data.preprocessed_data_path
    if not os.path.exists(data_path):
        print(f"Preprocessed data not found at {data_path}")
        return

    X, y = load_preprocessed_data(data_path)

    result_files = find_result_files(base_dir)
    if not result_files:
        print("No results.json files found for CPU/GPU runs under 'outputs/'.")
        return

    for r in result_files:
        print(f"Processing: {r}")
        regenerate_cm_for_result(r, X, y, config)


if __name__ == '__main__':
    main()
