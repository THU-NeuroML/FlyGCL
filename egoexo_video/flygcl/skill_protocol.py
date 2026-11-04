from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


# Official four-session order: 06, 18, 20, and the 13/14/15 group.
SKILL_ACTIONS = ("06", "18", "20", "13", "14", "15")
SKILL_HOME = {"06": 0, "18": 1, "20": 2, "13": 3, "14": 3, "15": 3}


@dataclass(frozen=True)
class SkillPair:
    better: str
    worse: str
    action: str


def _action(clip_id: str) -> str:
    action = clip_id.split("_", 1)[0]
    if action not in SKILL_ACTIONS:
        raise ValueError(f"unsupported skill action: {action}")
    return action


def parse_skill_pairs(path: Path) -> tuple[SkillPair, ...]:
    pairs = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 2:
            raise ValueError(f"{path}:{line_no}: expected two clip ids")
        left, right = fields
        action = _action(left)
        if _action(right) != action:
            raise ValueError(f"{path}:{line_no}: cross-action pair")
        pairs.append(SkillPair(left, right, action))
    return tuple(pairs)


def skill_home_session(action: str) -> int:
    try:
        return SKILL_HOME[action]
    except KeyError as exc:
        raise ValueError(f"unsupported skill action: {action}") from exc


def build_skill_stream(config, seed: int):
    from .schemas import BenchmarkStream
    from .stream import SourceSample, assign_stream, partition_units

    raw = config if isinstance(config, dict) else config
    data = raw["data"]
    train_path = Path(data["skill_train_pairs"])
    val_path = Path(data["skill_val_pairs"])
    train_pairs = parse_skill_pairs(train_path)
    val_pairs = parse_skill_pairs(val_path)
    partition = partition_units(list(SKILL_ACTIONS), 0.5, seed)

    def source_rows(pairs):
        return [
            SourceSample(
                f"{pair.better}||{pair.worse}", pair.action,
                skill_home_session(pair.action),
                {"better": pair.better, "worse": pair.worse},
            )
            for pair in pairs
        ]

    assigned = assign_stream(source_rows(train_pairs), partition, 4, 0.3, seed)
    eval_by_session = {str(i): [] for i in range(4)}
    for row in source_rows(val_pairs):
        eval_by_session[str(row.home_session)].append(row.sample_id)
    sources = {"train_pairs": str(train_path), "val_pairs": str(val_path)}
    return BenchmarkStream("skill", seed, 4, 0.5, 0.3, partition, assigned, {"val": eval_by_session}, sources)
