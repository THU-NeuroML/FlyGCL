import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from flygcl import runner


ROOT = Path(__file__).resolve().parents[1]


def _environment():
    return {**os.environ, "PYTHONPATH": str(ROOT)}


@pytest.mark.parametrize(("task", "settings"), (("cvsd", 3), ("ac", 2), ("cvsv", 2), ("gev", 2)))
def test_fitness_public_entry_point_from_another_directory(tmp_path, task, settings):
    output = tmp_path / "runs"
    completed = subprocess.run([
        sys.executable, str(ROOT / "reproduce.py"), "fitness", task, "--seeds", "42",
        "--feature-root", "my_features", "--output-root", str(output), "--dry-run",
    ], cwd=tmp_path, capture_output=True, text=True, check=True)
    jobs = completed.stdout.splitlines()
    assert len(jobs) == settings
    assert all(str(tmp_path / "my_features") in job and "--seed 42" in job for job in jobs)
    assert not output.exists()


def test_selected_seed_dry_run_does_not_create_artifacts(tmp_path):
    for benchmark, count in (("skill", 3), ("anticipation", 2)):
        destinations = {
            "manifest-root": tmp_path / "manifests",
            "output-root": tmp_path / "runs",
            "log-root": tmp_path / "logs",
            "summary-root": tmp_path / "summary",
        }
        command = [
            sys.executable, "-m", "flygcl.launch", "--benchmark", benchmark,
            "--config", str(ROOT / "flygcl" / "configs" / f"{benchmark}.yaml"),
            "--device", "cpu", "--num-workers", "0", "--seeds", "42", "--dry-run",
            "--annotation-root", str(tmp_path / "missing-annotations"),
            "--feature-root", str(tmp_path / "missing-features"),
            "--procedure-metadata", str(tmp_path / "missing-metadata.json"),
        ]
        for option, path in destinations.items():
            command.extend((f"--{option}", str(path)))
        result = subprocess.run(command, cwd=tmp_path, env=_environment(), capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        jobs = [line for line in result.stdout.splitlines() if line.startswith("job ")]
        assert len(jobs) == count
        assert all(line.endswith("seed-42") for line in jobs)
        assert all(not path.exists() for path in destinations.values())


def test_runtime_and_data_overrides_are_part_of_completed_run_identity(tmp_path, monkeypatch):
    args = SimpleNamespace(
        config=ROOT / "flygcl" / "configs" / "anticipation.yaml",
        benchmark="anticipation", setting="ego_only", seed=42,
        manifest_root=tmp_path / "manifests", output_root=tmp_path / "runs", force=False,
        device="cpu", num_workers=0, annotation_root=tmp_path / "annotations",
        feature_root=tmp_path / "features", procedure_metadata=tmp_path / "metadata.json",
    )
    observed = []
    monkeypatch.setattr(runner, "_manifest_hash", lambda root: "fixed-manifest-hash")

    def fake_target(config, setting, seed, manifest_root, target):
        observed.append(config)
        return {view: {"A_last": 10.0, "A_auc": 8.0} for view in ("ego", "exo")}

    monkeypatch.setattr(runner, "_run_action_target", fake_target)
    assert runner.run_job(args) == 0
    assert len(observed) == 2
    assert observed[0]["runtime"]["device"] == "cpu"
    assert observed[0]["runtime"]["num_workers"] == 0
    assert observed[0]["data"]["anticipation_annotations"] == str(args.annotation_root)
    assert observed[0]["data"]["anticipation_features"] == str(args.feature_root)
    assert observed[0]["data"]["anticipation_procedures"] == str(args.procedure_metadata)
    assert runner.run_job(args) == 0
    assert len(observed) == 2
    for name, changed in (
        ("device", "cuda"), ("num_workers", 1),
        ("annotation_root", tmp_path / "other-annotations"),
        ("feature_root", tmp_path / "other-features"),
        ("procedure_metadata", tmp_path / "other-metadata.json"),
    ):
        original = getattr(args, name)
        setattr(args, name, changed)
        with pytest.raises(ValueError, match="does not match current inputs"):
            runner.run_job(args)
        setattr(args, name, original)


def test_protocol_generation_uses_anticipation_path_overrides(tmp_path):
    annotation_root = tmp_path / "annotations"
    annotation_root.mkdir()
    for target in ("verbs", "nouns"):
        (annotation_root / f"valid_{target}.txt").write_text("0\n")
    metadata = tmp_path / "procedures.json"
    metadata.write_text(json.dumps([
        {"video_id": f"video-{task}", "task": f"task{task}"} for task in range(1, 9)
    ]))
    for view in ("ego", "exo"):
        for split in ("train", "val", "test"):
            with (annotation_root / f"{view}_{split}_valid.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=(
                    "video_id", "annotation_id", "start_sec", "end_sec", "verb", "noun",
                ))
                writer.writeheader()
                for task in range(1, 9):
                    writer.writerow({
                        "video_id": f"video-{task}", "annotation_id": split,
                        "start_sec": 4.0, "end_sec": 5.0, "verb": "[0]", "noun": "[0]",
                    })
    output = tmp_path / "manifests"
    result = subprocess.run([
        sys.executable, "-m", "flygcl.protocol_cli", "generate",
        "--config", str(ROOT / "flygcl" / "configs" / "anticipation.yaml"),
        "--benchmark", "anticipation", "--seeds", "42", "--output", str(output),
        "--annotation-root", str(annotation_root), "--procedure-metadata", str(metadata),
        "--feature-root", str(tmp_path / "features"),
    ], cwd=tmp_path, env=_environment(), capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = output / "anticipation" / "seed-42"
    protocol = json.loads((manifest / "protocol.json").read_text())
    assert protocol["sources"]["procedure_metadata"] == str(metadata)
    assert protocol["sources"]["ego_train"] == str(annotation_root / "ego_train_valid.csv")
    assert json.loads((manifest / "statistics.json").read_text())["train_samples"] == 16
