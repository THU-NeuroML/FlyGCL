from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .stream import AssignedSample, UnitPartition


@dataclass(frozen=True)
class BenchmarkStream:
    benchmark: str
    seed: int
    sessions: int
    r_d: float
    r_b: float
    partition: UnitPartition
    train: tuple[AssignedSample, ...]
    eval_sessions: Mapping[str, Mapping[str, list[str]]]
    sources: Mapping[str, str]
    metadata: Mapping[str, Any] = field(default_factory=dict)

