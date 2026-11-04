from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from .schemas import BenchmarkStream


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _public(payload):
    return {key: value for key, value in payload.items() if not key.startswith("_")}


@dataclass(frozen=True)
class ManifestIndex:
    root: Path
    files: dict[str, str]
    manifest_sha256: str


def write_manifest(stream: BenchmarkStream, output_dir: Path) -> ManifestIndex:
    output_dir.mkdir(parents=True, exist_ok=True)
    source_hashes = {}
    for name, raw_path in sorted(stream.sources.items()):
        path = Path(raw_path)
        source_hashes[name] = _sha(path.read_bytes()) if path.is_file() else "missing"
    protocol = {
        "schema": "egoexolearn-gcl/v1", "benchmark": stream.benchmark,
        "seed": stream.seed, "sessions": stream.sessions, "r_d": stream.r_d,
        "r_b": stream.r_b, "sources": dict(stream.sources), "source_sha256": source_hashes,
        "single_pass": True, "oracle_task_identity": False,
    }
    units = {"disjoint": list(stream.partition.disjoint), "recurring": list(stream.partition.recurring)}
    rows = [
        {
            "sample_id": row.sample_id, "semantic_unit": row.semantic_unit,
            "home_session": row.home_session, "assigned_session": row.assigned_session,
            "moved": row.moved, "payload": _public(row.payload),
        }
        for row in stream.train
    ]
    recurring = set(stream.partition.recurring)
    recurring_rows = [row for row in rows if row["semantic_unit"] in recurring]
    stats = {
        "train_samples": len(rows),
        "session_counts": {str(i): sum(row["assigned_session"] == i for row in rows) for i in range(stream.sessions)},
        "configured_moved_ratio": stream.r_b,
        "effective_moved_ratio": sum(row["moved"] for row in recurring_rows) / max(len(recurring_rows), 1),
        "removed_train_overlap": len(stream.metadata.get("removed_train_overlap", [])),
    }
    checks = {
        "session_count": stream.sessions >= 2,
        "ratios": stream.r_d == 0.5 and stream.r_b == 0.3,
        "unique_samples": len({row["sample_id"] for row in rows}) == len(rows),
        "valid_sessions": all(0 <= row["assigned_session"] < stream.sessions for row in rows),
        "disjoint_stationary": all(row["home_session"] == row["assigned_session"] for row in rows if row["semantic_unit"] in stream.partition.disjoint),
        "moved_leave_home": all(row["home_session"] != row["assigned_session"] for row in rows if row["moved"]),
        "source_files": all(value != "missing" for value in source_hashes.values()),
    }
    audit = {"passed": all(checks.values()), "checks": checks}
    payloads = {
        "protocol.json": _json_bytes(protocol),
        "semantic_units.json": _json_bytes(units),
        "train_stream.jsonl": b"".join(_json_bytes(row) for row in rows),
        "eval_sessions.json": _json_bytes(stream.eval_sessions),
        "statistics.json": _json_bytes(stats),
        "audit.json": _json_bytes(audit),
    }
    if not audit["passed"]:
        raise ValueError(f"manifest audit failed: {checks}")
    digests = {}
    for name, data in payloads.items():
        path = output_dir / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes(data)
        temporary.replace(path)
        digests[name] = _sha(data)
    checksum_data = "".join(f"{digest}  {name}\n" for name, digest in sorted(digests.items())).encode()
    (output_dir / "checksums.sha256").write_bytes(checksum_data)
    digests["checksums.sha256"] = _sha(checksum_data)
    manifest_hash = _sha("".join(f"{key}:{value}\n" for key, value in sorted(digests.items())).encode())
    return ManifestIndex(output_dir, digests, manifest_hash)


def verify_manifest(root: Path) -> dict[str, Any]:
    expected = {}
    for line in (root / "checksums.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        expected[name] = digest
    actual = {name: _sha((root / name).read_bytes()) for name in expected}
    audit = json.loads((root / "audit.json").read_text())
    return {"passed": audit["passed"] and expected == actual, "expected": expected, "actual": actual}
