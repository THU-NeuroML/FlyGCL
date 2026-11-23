#!/usr/bin/env python3
"""Run the EgoExoLearn and EgoExo-Fitness continual video benchmarks."""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from fitness import launch as fitness_launch


PACKAGE = Path(__file__).resolve().parent
CONFIGS = PACKAGE / "flygcl" / "configs"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    benchmarks = result.add_subparsers(dest="benchmark", required=True)
    skill = benchmarks.add_parser("skill", help="Run continual skill assessment")
    anticipation = benchmarks.add_parser("anticipation", help="Run continual action anticipation")
    for command in (skill, anticipation):
        command.add_argument("--config", type=Path, help="YAML configuration; defaults to flygcl/configs/<benchmark>.yaml")
        command.add_argument("--seeds", nargs="+", type=int, choices=(42, 43, 44),
                             help="Select seeds from the configured 42, 43, 44 runs")
        command.add_argument("--device", help="Override the configured device, for example cuda or cpu")
        command.add_argument("--num-workers", type=int, help="Override the number of data-loader workers")
        command.add_argument("--gpus", help="Comma-separated GPU IDs for parallel runs; otherwise run sequentially")
        command.add_argument("--output-root", type=Path, default=PACKAGE / "flygcl" / "runs")
        command.add_argument("--force", action="store_true", help="Rerun completed jobs")
        command.add_argument("--dry-run", action="store_true", help="List planned jobs without reading datasets or training")
    anticipation.add_argument("--annotation-root", type=Path, help="Directory containing the annotation CSVs and valid label lists")
    anticipation.add_argument("--feature-root", type=Path, help="Directory containing video .pt features")
    anticipation.add_argument("--procedure-metadata", type=Path, help="Path to video_meta_downsampled.json")
    fitness_launch.add_arguments(benchmarks)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.benchmark == "fitness":
        return fitness_launch.run(args)
    config = (args.config or CONFIGS / f"{args.benchmark}.yaml").expanduser().resolve()
    root = args.output_root.expanduser().resolve()
    command = [sys.executable, "-m", "flygcl.launch",
               "--benchmark", args.benchmark, "--config", str(config),
               "--output-root", str(root), "--manifest-root", str(root / "manifests"),
               "--log-root", str(root / "logs"), "--summary-root", str(root / "summary")]
    for name in ("device", "num_workers", "gpus"):
        value = getattr(args, name)
        if value is not None:
            command.extend(("--" + name.replace("_", "-"), str(value)))
    if args.seeds is not None:
        command.extend(("--seeds", *map(str, args.seeds)))
    if args.benchmark == "anticipation":
        for name in ("annotation_root", "feature_root", "procedure_metadata"):
            value = getattr(args, name)
            if value is not None:
                command.extend(("--" + name.replace("_", "-"), str(value.expanduser().resolve())))
    for name in ("force", "dry_run"):
        if getattr(args, name):
            command.append("--" + name.replace("_", "-"))
    print("[run] " + shlex.join(command), flush=True)
    return subprocess.run(command, cwd=PACKAGE, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
