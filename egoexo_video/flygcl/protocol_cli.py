from __future__ import annotations

import argparse
import json
from pathlib import Path

from .anticipation_protocol import build_anticipation_stream
from .audit import audit_root, summarize_root
from .manifest import write_manifest
from .protocol import ProtocolConfig, load_config
from .skill_protocol import build_skill_stream


def _load(args):
    ProtocolConfig.from_yaml(args.config)
    return load_config(
        args.config,
        annotation_root=args.annotation_root,
        feature_root=args.feature_root,
        procedure_metadata=args.procedure_metadata,
    )


def generate(args):
    config = _load(args)
    benchmarks = ("skill", "anticipation") if args.benchmark == "all" else (args.benchmark,)
    for benchmark in benchmarks:
        builder = build_skill_stream if benchmark == "skill" else build_anticipation_stream
        for seed in args.seeds:
            target = args.output / benchmark / f"seed-{seed}"
            index = write_manifest(builder(config, seed), target)
            print(f"generated {target} sha256={index.manifest_sha256}")
    return 0


def audit(args):
    reports = audit_root(args.root)
    for report in reports:
        print(json.dumps(report, sort_keys=True))
    return 0 if reports and all(report["passed"] for report in reports) else 1


def summarize(args):
    for row in summarize_root(args.root):
        print(json.dumps(row, sort_keys=True))
    return 0


def parser():
    result = argparse.ArgumentParser()
    commands = result.add_subparsers(dest="command", required=True)
    command = commands.add_parser("generate")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--benchmark", choices=("skill", "anticipation", "all"), default="all")
    command.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    command.add_argument("--output", type=Path, default=Path("flygcl/runs/manifests"))
    command.add_argument("--annotation-root", type=Path)
    command.add_argument("--feature-root", type=Path)
    command.add_argument("--procedure-metadata", type=Path)
    command.set_defaults(func=generate)
    for name, function in (("audit", audit), ("summarize", summarize)):
        command = commands.add_parser(name)
        command.add_argument("--root", type=Path, default=Path("flygcl/runs/manifests"))
        command.set_defaults(func=function)
    return result


def main():
    args = parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
