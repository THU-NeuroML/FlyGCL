"""Aggregate four-session EgoExo-Fitness metrics across independent seeds."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .clego_cl.continual_recorder import compute_cl_auc_from_matrix


METRICS = {
    "ac": ("Acc",),
    "cvsd": ("ranking_acc",),
    "cvsv": ("AUC", "mAP", "Rank-1"),
    "gev": ("Acc", "F1", "w_error_F1"),
}


def _seed_scores(seed_dir: Path, metric: str):
    path = seed_dir / f"continual_A_{metric}.npy"
    matrix = np.load(path, allow_pickle=False)
    if matrix.shape != (4, 4):
        raise ValueError(f"{path}: expected four training sessions and four evaluation sessions")
    seen = matrix[np.tril_indices(4)]
    undefined_auc = metric == "AUC" and np.isnan(seen).any()
    if np.isinf(seen).any() or (not undefined_auc and np.isnan(seen).any()):
        raise ValueError(f"{path}: missing or undefined evaluation for a seen session")
    final = matrix[-1]
    forgetting = [matrix[j:-1, j].max() - final[j] for j in range(len(final) - 1)]
    # An ROC-AUC with only one target class is undefined for that session.
    auc = np.nan if undefined_auc else compute_cl_auc_from_matrix(matrix)
    return final.mean(), np.mean(forgetting), auc


def read_seed_scores(task: str, seed_dir: Path):
    return {metric: _seed_scores(seed_dir, metric) for metric in METRICS[task]}


def summarize(task: str, setting: str, method: str, seed_dirs: dict[int, Path], output: Path):
    """Write percent scores and percentage-point forgetting. Single-seed SEM is blank."""
    task = task.lower()
    if task not in METRICS:
        raise ValueError(f"Unknown EgoExo-Fitness task: {task}")
    if not seed_dirs or len({path.resolve() for path in seed_dirs.values()}) != len(seed_dirs):
        raise ValueError("Provide a distinct result directory for each seed")
    seeds = sorted(seed_dirs)
    scores = [read_seed_scores(task, seed_dirs[seed]) for seed in seeds]
    rows = []
    for metric in METRICS[task]:
        values = np.array([run[metric] for run in scores], dtype=float) * 100
        means = values.mean(axis=0)
        sems = values.std(axis=0, ddof=1) / np.sqrt(len(seeds)) if len(seeds) > 1 else (None,) * 3
        row = dict(task=task, setting=setting, method=method, seeds=",".join(map(str, seeds)), metric=metric)
        for name, mean, sem in zip(("A_last", "F_T", "A_auc"), means, sems):
            row[f"{name}_mean"] = mean if np.isfinite(mean) else None
            row[f"{name}_sem"] = sem if sem is not None and np.isfinite(sem) else None
        rows.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        temp = Path(directory) / "summary.csv"
        with temp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(output)
