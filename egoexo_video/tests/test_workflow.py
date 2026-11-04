import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from flygcl.aggregate import aggregate
from flygcl.protocol import ProtocolConfig


ROOT = Path(__file__).resolve().parents[1]


def test_protocol_matches_the_fixed_gcl_sessions():
    skill = ProtocolConfig.from_yaml(ROOT / "flygcl" / "configs" / "skill.yaml")
    action = ProtocolConfig.from_yaml(ROOT / "flygcl" / "configs" / "anticipation.yaml")
    assert skill.seeds == action.seeds == (42, 43, 44)
    assert (skill.skill.sessions, skill.skill.r_d, skill.skill.r_b) == (4, 0.5, 0.3)
    assert (action.anticipation.sessions, action.anticipation.r_d, action.anticipation.r_b) == (8, 0.5, 0.3)


def test_launch_dry_run_lists_only_flygcl_jobs():
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT)
    expected = {"skill": 9, "anticipation": 6}
    for benchmark, count in expected.items():
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "flygcl.launch",
                "--benchmark",
                benchmark,
                "--config",
                str(ROOT / "flygcl" / "configs" / f"{benchmark}.yaml"),
                "--dry-run",
            ],
            cwd=ROOT,
            env=environment,
            text=True,
            capture_output=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        jobs = [line for line in result.stdout.splitlines() if line.startswith("job ")]
        assert len(jobs) == count
        assert all("FlyGCL" in line for line in jobs)


def test_aggregate_exports_only_the_public_method_name(tmp_path):
    output = tmp_path / "outputs" / "skill" / "ego_only" / "FlyGCL" / "seed-42"
    output.mkdir(parents=True)
    (output / "final_results.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "benchmark": "skill",
                "setting": "ego_only",
                "method": "FlyGCL",
                "seed": 42,
                "metrics": {"A_last": 80.0, "F_T": 1.0, "A_auc": 79.0},
            }
        )
    )
    destination = tmp_path / "summary"
    aggregate(tmp_path / "outputs", destination)

    with (destination / "skill.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["method"] == "FlyGCL"
