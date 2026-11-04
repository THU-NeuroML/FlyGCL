from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


class ProtocolError(ValueError):
    pass


def load_config(
    path: Path,
    *,
    device: str | None = None,
    num_workers: int | None = None,
    annotation_root: Path | None = None,
    feature_root: Path | None = None,
    procedure_metadata: Path | None = None,
) -> dict:
    config = yaml.safe_load(path.read_text())
    if device is not None:
        config["runtime"]["device"] = device
    if num_workers is not None:
        if num_workers < 0:
            raise ValueError("num_workers must be nonnegative")
        config["runtime"]["num_workers"] = num_workers
    for key, value in (
        ("anticipation_annotations", annotation_root),
        ("anticipation_features", feature_root),
        ("anticipation_procedures", procedure_metadata),
    ):
        if value is not None:
            config["data"][key] = str(value)
    return config


@dataclass(frozen=True)
class StreamConfig:
    sessions: int
    r_d: float
    r_b: float


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    grad_clip: float = 5.0


@dataclass(frozen=True)
class ProtocolConfig:
    seeds: tuple[int, ...]
    skill: StreamConfig
    anticipation: StreamConfig
    training: TrainingConfig

    @classmethod
    def from_yaml(cls, path: Path) -> "ProtocolConfig":
        raw = yaml.safe_load(path.read_text())
        skill = StreamConfig(**raw["skill"])
        anticipation = StreamConfig(**raw["anticipation"])
        training = TrainingConfig(**raw["training"])
        cfg = cls(tuple(raw["seeds"]), skill, anticipation, training)
        cfg._validate()
        return cfg

    def _validate(self) -> None:
        if self.seeds != (42, 43, 44):
            raise ProtocolError("EgoExoLearn protocol requires seeds 42, 43, 44")
        expected = ((self.skill, 4), (self.anticipation, 8))
        for stream, sessions in expected:
            if (stream.sessions, stream.r_d, stream.r_b) != (sessions, 0.5, 0.3):
                raise ProtocolError("EgoExoLearn protocol requires fixed T, r_d=.5 and r_b=.3")
        if self.training.epochs != 1 or self.training.batch_size != 32:
            raise ProtocolError("EgoExoLearn protocol is one pass with batch size 32")
