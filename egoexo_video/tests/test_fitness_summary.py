import csv

import numpy as np
import pytest

from fitness.clego_cl.continual_recorder import ContinualRecorder
from fitness.summary import summarize


def _write_run(directory, metrics, offset=0):
    scores = ((.8,), (.5, .6), (.7, .4, .9), (.6, .3, .8, .7))
    recorder = ContinualRecorder(task_order=[1, 2, 3, 4])
    for session, row in enumerate(scores, 1):
        seen = {task: value + offset for task, value in enumerate(row, 1)}
        recorder.update_after_task(session, {metric: seen for metric in metrics}, {task: 1 for task in seen})
    recorder.save(directory)


def test_mean_and_sample_sem_from_native_recorder(tmp_path):
    seeds = {43: tmp_path / "second", 42: tmp_path / "first"}
    _write_run(seeds[42], ["ranking_acc"])
    _write_run(seeds[43], ["ranking_acc"], offset=.05)
    output = tmp_path / "summary" / "FlyGCL.csv"
    summarize("cvsd", "ego_only_raan", "FlyGCL", seeds, output)
    with output.open() as handle:
        row, = csv.DictReader(handle)
    assert row["metric"] == "ranking_acc"
    assert row["seeds"] == "42,43"
    assert float(row["A_last_mean"]) == pytest.approx(62.5)
    assert float(row["F_T_mean"]) == pytest.approx(20)
    assert float(row["A_auc_mean"]) == pytest.approx(100 * (.8 + .55 + 2/3 + .6) / 4 + 2.5)
    assert float(row["A_last_sem"]) == pytest.approx(2.5)
    assert float(row["A_auc_sem"]) == pytest.approx(2.5, abs=1e-5)
    assert float(row["F_T_sem"]) == pytest.approx(0, abs=1e-5)


@pytest.mark.parametrize(("task", "metrics"), [
    ("ac", ("Acc",)),
    ("cvsv", ("AUC", "mAP", "Rank-1")),
    ("gev", ("Acc", "F1", "w_error_F1")),
])
def test_single_seed_reports_native_metrics_with_undefined_sem(tmp_path, task, metrics):
    seed_dir = tmp_path / "run"
    _write_run(seed_dir, metrics)
    output = tmp_path / "summary.csv"
    summarize(task, "ego_only", "FlyGCL", {42: seed_dir}, output)
    with output.open() as handle:
        rows = list(csv.DictReader(handle))
    assert {r["metric"] for r in rows} == set(metrics)
    assert all(r["A_last_sem"] == "" for r in rows)


def test_partial_seed_group_cannot_replace_previous_summary(tmp_path):
    seeds = {42: tmp_path / "complete", 43: tmp_path / "partial"}
    _write_run(seeds[42], ["Acc"])
    _write_run(seeds[43], ["Acc"])
    path = seeds[43] / "continual_A_Acc.npy"
    matrix = np.load(path)
    matrix[3, 2] = np.nan
    np.save(path, matrix)
    output = tmp_path / "previous.csv"
    output.write_text("previous complete group")
    with pytest.raises(ValueError, match="missing or undefined"):
        summarize("ac", "ego_only", "FlyGCL", seeds, output)
    assert output.read_text() == "previous complete group"


def test_undefined_roc_auc_preserves_retrieval_results(tmp_path):
    run = tmp_path / "run"
    _write_run(run, ("mAP", "AUC", "Rank-1"))
    path = run / "continual_A_AUC.npy"
    matrix = np.load(path)
    matrix[0, 0] = np.nan
    np.save(path, matrix)
    output = tmp_path / "summary.csv"
    summarize("cvsv", "ego_only", "flygcl", {42: run}, output)
    with output.open() as handle:
        rows = {row["metric"]: row for row in csv.DictReader(handle)}
    assert rows["AUC"]["A_auc_mean"] == ""
    assert float(rows["AUC"]["A_last_mean"]) == pytest.approx(60)
    assert float(rows["mAP"]["A_auc_mean"]) > 0
