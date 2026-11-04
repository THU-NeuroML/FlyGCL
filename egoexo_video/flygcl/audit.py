from __future__ import annotations

import json
from pathlib import Path

from .manifest import verify_manifest


def audit_root(root: Path):
    reports = []
    for protocol in sorted(root.rglob("protocol.json")):
        manifest_root = protocol.parent
        verification = verify_manifest(manifest_root)
        reports.append({"path": str(manifest_root), **verification})
    return reports


def summarize_root(root: Path):
    rows = []
    for protocol_path in sorted(root.rglob("protocol.json")):
        protocol = json.loads(protocol_path.read_text())
        units = json.loads((protocol_path.parent / "semantic_units.json").read_text())
        stats = json.loads((protocol_path.parent / "statistics.json").read_text())
        rows.append({
            "benchmark": protocol["benchmark"], "seed": protocol["seed"],
            "sessions": protocol["sessions"], "disjoint_units": len(units["disjoint"]),
            "recurring_units": len(units["recurring"]),
            "configured_r_b": stats["configured_moved_ratio"],
            "effective_r_b": stats["effective_moved_ratio"],
            "samples": stats["train_samples"],
        })
    return rows
