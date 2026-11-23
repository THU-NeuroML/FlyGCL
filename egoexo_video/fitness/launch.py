"""Launch an EgoExo-Fitness experiment using its task-specific trainer."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

from .config_registry import FITNESS_ROOT, METHODS, SETTINGS, get_run_spec


SEEDS = (42, 43, 44)
OUTPUT = FITNESS_ROOT.parent / "flygcl" / "runs" / "fitness"


def add_arguments(commands):
    parser = commands.add_parser("fitness", help="Run EgoExo-Fitness")
    parser.add_argument("task", choices=SETTINGS, help="Fitness task")
    parser.add_argument("--setting", help="Input setting (default: all settings for the task)")
    parser.add_argument("--method", choices=METHODS, default="flygcl")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--feature-root", type=Path, help="Directory of visual features")
    parser.add_argument("--exo-feature-root", type=Path, help="Separate exo feature directory for CVSD, CVSV or GEV")
    parser.add_argument("--annotation-file", type=Path, help="Override the AC action annotation JSON")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="CPU training is available for AC")
    parser.add_argument("--num-workers", type=int, help="Data-loader workers")
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--dry-run", action="store_true", help="Print the jobs without reading data or training")


def _trainer_args(args, spec):
    flags = list(spec.extra_args)
    for option, path in (("--root_path", args.feature_root), ("--exo_root_path", args.exo_feature_root),
                         ("--annotation_file", args.annotation_file)):
        if path is not None:
            flags.extend((option, str(path.expanduser().resolve())))
    if args.num_workers is not None:
        flags.extend(("--workers", str(args.num_workers)))
    return flags


def _run_setting(args, setting, output):
    spec = get_run_spec(args.task, setting, args.method)
    flags = _trainer_args(args, spec)
    command = [sys.executable, str(spec.script), "--config", str(spec.config), *flags]
    group = output / args.task / setting / args.method
    if args.dry_run:
        for seed in args.seeds:
            print(shlex.join([*command, "--seed", str(seed), "--output_root", str(group)]))
        return

    from filelock import FileLock
    from .clego_cl.config_utils import load_yaml_config
    from .summary import read_seed_scores, summarize

    config = load_yaml_config(str(spec.config))
    inputs = {"config": config, "arguments": flags, "device": args.device}
    env = os.environ.copy()
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""

    group.mkdir(parents=True, exist_ok=True)
    with FileLock(str(group / ".lock")):
        record = group / "run_config.json"
        if any(group.glob("seed_*")):
            if not record.exists():
                raise ValueError(f"Existing seed directories have no run_config.json in {group}")
            if json.loads(record.read_text()) != inputs:
                raise ValueError(f"Existing results use different inputs in {group}. Select another --output-root.")
        else:
            record.write_text(json.dumps(inputs, indent=2) + "\n")

        for seed in dict.fromkeys(args.seeds):
            target = group / f"seed_{seed}"
            if target.is_dir():
                print(f"Using completed run {target}", flush=True)
                continue
            with TemporaryDirectory(prefix=f".seed-{seed}-", dir=group) as staging:
                print(f"Running {args.task}/{setting}/{args.method}, seed {seed}", flush=True)
                subprocess.run([*command, "--seed", str(seed), "--output_root", staging],
                               cwd=FITNESS_ROOT, env=env, check=True)
                trained = Path(staging, target.name)
                read_seed_scores(args.task, trained)
                trained.rename(target)

        completed = {s: group / f"seed_{s}" for s in SEEDS if (group / f"seed_{s}").is_dir()}
        summarize(args.task, setting, args.method, completed,
                  output / "summary" / args.task / setting / f"{args.method}.csv")


def run(args: argparse.Namespace) -> int:
    settings = SETTINGS[args.task]
    if args.setting is not None and args.setting not in settings:
        raise SystemExit(f"Choose a setting for {args.task} from: {', '.join(settings)}")
    if args.exo_feature_root is not None and args.task == "ac":
        raise SystemExit("AC reads ego and exo recordings from the same --feature-root.")
    if args.annotation_file is not None and args.task != "ac":
        raise SystemExit("--annotation-file applies to action classification (ac).")
    if args.num_workers is not None and args.num_workers < 0:
        raise SystemExit("--num-workers must be nonnegative")
    if args.device == "cpu" and args.task != "ac":
        raise SystemExit(f"{args.task.upper()} training requires CUDA.")
    if args.device == "cuda" and not args.dry_run:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable. AC also supports --device cpu.")

    output = args.output_root.expanduser().resolve()
    try:
        for setting in (args.setting,) if args.setting is not None else settings:
            _run_setting(args, setting, output)
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
    except subprocess.CalledProcessError as error:
        return error.returncode
    return 0
