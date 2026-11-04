from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from .aggregate import aggregate
from .protocol import ProtocolConfig, load_config


@dataclass(frozen=True)
class Job:
    benchmark: str
    setting: str
    seed: int

    @property
    def key(self) -> str:
        return f"{self.benchmark}/{self.setting}/FlyGCL/seed-{self.seed}"


def build_jobs(benchmark: str, config: ProtocolConfig, seeds=None) -> tuple[Job, ...]:
    settings = (
        ("ego_exo_rn", "ego_exo_tl", "ego_only")
        if benchmark == "skill"
        else ("ego_exo", "ego_only")
    )
    return tuple(
        Job(benchmark, setting, seed)
        for setting in settings
        for seed in (config.seeds if seeds is None else seeds)
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=("skill", "anticipation"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gpus", help="Comma-separated physical GPU IDs for parallel runs")
    parser.add_argument("--device", help="PyTorch device; defaults to the configuration")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--seeds", nargs="+", type=int, choices=(42, 43, 44))
    parser.add_argument("--manifest-root", type=Path, default=Path("flygcl/runs/manifests"))
    parser.add_argument("--output-root", type=Path, default=Path("flygcl/runs"))
    parser.add_argument("--log-root", type=Path, default=Path("flygcl/runs/logs"))
    parser.add_argument("--summary-root", type=Path, default=Path("flygcl/runs/summary"))
    parser.add_argument("--file-prefix")
    parser.add_argument("--annotation-root", type=Path)
    parser.add_argument("--feature-root", type=Path)
    parser.add_argument("--procedure-metadata", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = ProtocolConfig.from_yaml(args.config)
    effective_config = load_config(
        args.config, device=args.device, num_workers=args.num_workers,
        annotation_root=args.annotation_root, feature_root=args.feature_root,
        procedure_metadata=args.procedure_metadata,
    )
    seeds = tuple(dict.fromkeys(args.seeds or config.seeds))
    jobs = build_jobs(args.benchmark, config, seeds)
    for job in jobs:
        print(f"job {job.key}")
    if args.dry_run:
        return 0
    data_arguments = []
    for name in ("annotation_root", "feature_root", "procedure_metadata"):
        value = getattr(args, name)
        if value is not None:
            data_arguments.extend((f"--{name.replace('_', '-')}", str(value)))
    runtime_arguments = []
    if args.device is not None:
        runtime_arguments.extend(("--device", args.device))
    if args.num_workers is not None:
        runtime_arguments.extend(("--num-workers", str(args.num_workers)))
    requested_device = str(effective_config["runtime"]["device"])
    if requested_device == "cpu" or args.gpus is None:
        gpus = (None,)
    else:
        gpus = tuple(value.strip() for value in args.gpus.split(",") if value.strip())
        if not gpus:
            parser.error("--gpus requires at least one GPU ID")
        if requested_device != "cuda":
            parser.error("use --device cuda with --gpus; GPU IDs are selected by --gpus")
    subprocess.run(
        [sys.executable, "-m", "flygcl.protocol_cli", "generate", "--config", str(args.config),
         "--benchmark", args.benchmark, "--output", str(args.manifest_root),
         "--seeds", *map(str, seeds), *data_arguments],
        check=True,
    )
    log_root = args.log_root
    log_root.mkdir(parents=True, exist_ok=True)

    def run(index_job):
        index, job = index_job
        command = [sys.executable, "-m", "flygcl.runner", "--config", str(args.config),
                   "--benchmark", job.benchmark, "--setting", job.setting, "--seed", str(job.seed),
                   "--manifest-root", str(args.manifest_root), "--output-root", str(args.output_root),
                   *runtime_arguments, *data_arguments]
        if args.force:
            command.append("--force")
        environment = dict(os.environ)
        gpu = gpus[index % len(gpus)]
        if gpu is not None:
            environment["CUDA_VISIBLE_DEVICES"] = gpu
        log_path = log_root / f"{job.benchmark}__{job.setting}__FlyGCL__seed-{job.seed}.log"
        with log_path.open("w") as handle:
            completed = subprocess.run(command, env=environment, stdout=handle, stderr=subprocess.STDOUT)
        return job, completed.returncode, log_path

    failures = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        futures = [executor.submit(run, item) for item in enumerate(jobs)]
        for future in as_completed(futures):
            job, returncode, log_path = future.result()
            print(f"completed {job.key} returncode={returncode} log={log_path}", flush=True)
            if returncode:
                failures.append((job.key, returncode, str(log_path)))
    if failures:
        raise RuntimeError(f"training workers failed: {failures}")
    aggregate(args.output_root, args.summary_root, method_filter={"FlyGCL"}, file_prefix=args.file_prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
