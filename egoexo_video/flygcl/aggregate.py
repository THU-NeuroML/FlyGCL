from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def mean_sem(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sem = float(values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0
    return mean, sem


def _results(root):
    for path in sorted(root.rglob("final_results.json")):
        value = json.loads(path.read_text())
        if value.get("status") == "complete":
            yield path, value


def aggregate(
    root: Path,
    destination: Path,
    method_filter: set[str] | None = None,
    file_prefix: str | None = None,
):
    destination.mkdir(parents=True, exist_ok=True)
    grouped = {}
    for path, result in _results(root):
        if method_filter is not None and result["method"] not in method_filter:
            continue
        key = (result["benchmark"], result["setting"], result["method"])
        grouped.setdefault(key, []).append(result)
    skill_rows, action_rows = [], []
    for (benchmark, setting, method), runs in sorted(grouped.items()):
        seeds = sorted(run["seed"] for run in runs)
        if benchmark == "skill":
            row = {"setting": setting, "method": method, "seeds": ",".join(map(str, seeds))}
            for metric in ("A_last", "F_T", "A_auc"):
                row[f"{metric}_mean"], row[f"{metric}_sem"] = mean_sem([run["metrics"][metric] for run in runs])
            skill_rows.append(row)
        else:
            row = {"setting": setting, "method": method, "seeds": ",".join(map(str, seeds))}
            for metric in ("A_last", "A_auc"):
                for cell in ("Ego-V", "Ego-N", "Exo-V", "Exo-N", "Avg"):
                    row[f"{metric}_{cell}_mean"], row[f"{metric}_{cell}_sem"] = mean_sem([run["metrics"][metric][cell] for run in runs])
            action_rows.append(row)
    prefix = f"{file_prefix}_" if file_prefix else ""
    for filename, rows in ((f"{prefix}skill.csv", skill_rows), (f"{prefix}anticipation.csv", action_rows)):
        path = destination / filename
        if rows:
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
    summary = {"complete_runs": sum(len(values) for values in grouped.values()), "groups": len(grouped),
               "skill_groups": len(skill_rows), "action_groups": len(action_rows)}
    (destination / "coverage.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("flygcl/runs"))
    parser.add_argument("--summary-root", type=Path, default=Path("flygcl/runs/summary"))
    parser.add_argument("--method", action="append", dest="methods")
    parser.add_argument("--file-prefix")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    summary = aggregate(
        args.root,
        args.summary_root,
        method_filter=set(args.methods) if args.methods else None,
        file_prefix=args.file_prefix,
    )
    print(json.dumps(summary, sort_keys=True))
    return 0 if not args.require_complete or summary["complete_runs"] in {6, 9, 15} else 1


if __name__ == "__main__":
    raise SystemExit(main())
