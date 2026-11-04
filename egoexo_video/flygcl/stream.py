from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from typing import Any, Iterable, Mapping, Sequence


def _digest(seed: int, *parts: object) -> bytes:
    value = "\x1f".join([str(seed), *(str(p) for p in parts)])
    return hashlib.sha256(value.encode()).digest()


def _uniform(seed: int, *parts: object) -> float:
    return int.from_bytes(_digest(seed, *parts)[:8], "big") / 2**64


@dataclass(frozen=True)
class SourceSample:
    sample_id: str
    semantic_unit: str
    home_session: int
    payload: Mapping[str, Any]


@dataclass(frozen=True)
class UnitPartition:
    disjoint: tuple[str, ...]
    recurring: tuple[str, ...]


@dataclass(frozen=True)
class AssignedSample:
    sample_id: str
    semantic_unit: str
    home_session: int
    assigned_session: int
    moved: bool
    payload: Mapping[str, Any]


def partition_units(units: Sequence[str], r_d: float, seed: int) -> UnitPartition:
    if len(set(units)) != len(units):
        raise ValueError("semantic units must be unique")
    if not 0 <= r_d <= 1:
        raise ValueError("r_d must be in [0,1]")
    ordered = sorted(units, key=lambda unit: _digest(seed, "unit", unit))
    cut = round(len(ordered) * r_d)
    return UnitPartition(tuple(sorted(ordered[:cut])), tuple(sorted(ordered[cut:])))


def assign_stream(
    samples: Iterable[SourceSample],
    partition: UnitPartition,
    sessions: int,
    r_b: float,
    seed: int,
) -> tuple[AssignedSample, ...]:
    if sessions < 2 or not 0 <= r_b <= 1:
        raise ValueError("invalid stream parameters")
    rows = tuple(samples)
    counts = Counter(row.sample_id for row in rows)
    seen: defaultdict[str, int] = defaultdict(int)
    disjoint = set(partition.disjoint)
    recurring = set(partition.recurring)
    if disjoint & recurring:
        raise ValueError("unit partitions overlap")
    result = []
    for row in rows:
        if row.semantic_unit not in disjoint | recurring:
            raise ValueError(f"unpartitioned semantic unit: {row.semantic_unit}")
        if not 0 <= row.home_session < sessions:
            raise ValueError(f"invalid home session: {row.home_session}")
        seen[row.sample_id] += 1
        sample_id = row.sample_id
        if counts[row.sample_id] > 1:
            sample_id = f"{sample_id}#occurrence={seen[row.sample_id]}"
        assignment_key = row.payload.get("_assignment_key", sample_id)
        moved = row.semantic_unit in recurring and _uniform(seed, "move/v1", assignment_key) < r_b
        assigned = row.home_session
        if moved:
            alternatives = [i for i in range(sessions) if i != row.home_session]
            assigned = alternatives[int.from_bytes(_digest(seed, "destination/v1", assignment_key)[:8], "big") % len(alternatives)]
        result.append(AssignedSample(sample_id, row.semantic_unit, row.home_session, assigned, moved, row.payload))
    result.sort(key=lambda row: (row.assigned_session, _digest(seed, "within-session/v1", row.sample_id)))
    return tuple(result)
