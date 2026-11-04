from __future__ import annotations

import hashlib
import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


ACTION_GROUPS: "OrderedDict[str, Tuple[str, ...]]" = OrderedDict(
    [("06", ("06",)), ("18", ("18",)), ("20", ("20",)), ("131415", ("13", "14", "15"))]
)
ACTION_TO_TASK = {
    action: task_id
    for task_id, actions in enumerate(ACTION_GROUPS.values())
    for action in actions
}


@dataclass(frozen=True)
class VideoToken:
    raw: str
    action: str

    @property
    def feature_name(self) -> str:
        return f"{self.raw}.npz"


@dataclass(frozen=True)
class SkillPair:
    better: VideoToken
    worse: VideoToken

    @property
    def sample_id(self) -> str:
        return f"{self.better.raw}||{self.worse.raw}"


def parse_token(raw: str) -> VideoToken:
    raw = raw.strip()
    parts = raw.split("_")
    if len(parts) < 4 or parts[0] not in ACTION_TO_TASK:
        raise ValueError(f"invalid EgoExoLearn token: {raw!r}")
    return VideoToken(raw=raw, action=parts[0])


def read_pairs(path: str | Path) -> List[SkillPair]:
    pairs: List[SkillPair] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.replace(",", " ").split()
            if not fields:
                continue
            if len(fields) != 2:
                raise ValueError(f"{path}:{line_number}: expected two video tokens")
            better, worse = map(parse_token, fields)
            if ACTION_TO_TASK[better.action] != ACTION_TO_TASK[worse.action]:
                raise ValueError(f"{path}:{line_number}: pair crosses action groups")
            pairs.append(SkillPair(better, worse))
    return pairs


def load_feature(path: str | Path, expected_dim: int = 1024) -> torch.Tensor:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as archive:
        if "arr_0" not in archive:
            raise KeyError(f"{path} does not contain arr_0")
        array = archive["arr_0"].astype(np.float32, copy=False)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2 or array.shape[-1] != expected_dim:
        raise ValueError(f"expected [T,{expected_dim}] in {path}, found {array.shape}")
    return torch.from_numpy(np.ascontiguousarray(array))


class ExoPools:
    def __init__(self, root: str | Path, seed: int = 42, val_ratio: float = 0.2):
        self.root = Path(root)
        self.seed = int(seed)
        self.pools: Dict[str, Dict[str, List[Path]]] = {"train": {}, "val": {}}
        for task_id, group_name in enumerate(ACTION_GROUPS):
            files = sorted((self.root / group_name).glob("*.npz"))
            if len(files) < 2:
                raise ValueError(f"need at least two exo features for {group_name}")
            generator = random.Random(self.seed + task_id * 1009)
            generator.shuffle(files)
            validation_count = min(
                len(files) - 1, max(1, int(round(len(files) * float(val_ratio))))
            )
            self.pools["val"][group_name] = sorted(files[:validation_count])
            self.pools["train"][group_name] = sorted(files[validation_count:])

    def choose(self, task_id: int, split: str, sample_id: str) -> Path:
        group = list(ACTION_GROUPS)[int(task_id)]
        candidates = self.pools[split][group]
        digest = hashlib.sha256(
            f"{self.seed}:{split}:{sample_id}".encode("utf-8")
        ).digest()
        return candidates[int.from_bytes(digest[:8], "big") % len(candidates)]


class SkillDataset(Dataset):
    def __init__(
        self,
        pairs: Sequence[SkillPair],
        ego_root: str | Path,
        exo_pools: ExoPools,
        split: str,
        task_id: int,
        view: str,
        expected_dim: int = 1024,
        exo_references: int = 1,
    ):
        del exo_references
        self.pairs = [
            pair
            for pair in pairs
            if ACTION_TO_TASK[pair.better.action] == int(task_id)
        ]
        self.ego_root = Path(ego_root)
        self.exo_pools = exo_pools
        self.split = split
        self.task_id = int(task_id)
        self.view = view
        self.expected_dim = int(expected_dim)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> Dict[str, object]:
        pair = self.pairs[index]
        result: Dict[str, object] = {
            "better": load_feature(
                self.ego_root / pair.better.feature_name, self.expected_dim
            ),
            "worse": load_feature(
                self.ego_root / pair.worse.feature_name, self.expected_dim
            ),
            "label": 1.0,
            "sample_id": pair.sample_id,
        }
        if self.view == "ego_exo":
            path = self.exo_pools.choose(self.task_id, self.split, pair.sample_id)
            result["exo"] = load_feature(path, self.expected_dim)
            result["exo_id"] = path.stem
        return result


def collate_records(records: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    output: Dict[str, object] = {}
    for key in records[0]:
        values = [record[key] for record in records]
        if torch.is_tensor(values[0]):
            output[key] = torch.stack(values)  # type: ignore[arg-type]
        elif isinstance(values[0], (int, float)):
            dtype = torch.long if isinstance(values[0], int) else torch.float32
            output[key] = torch.tensor(values, dtype=dtype)
        else:
            output[key] = values
    return output


@dataclass(frozen=True)
class AnticipationRecord:
    video_id: str
    start_sec: float
    end_sec: float
    labels: tuple[int, ...]
    view: str
    split: str
    home_session: int = -1
    primary_label: int = -1


def find_feature(feature_root: Path, video_id: str) -> Path:
    direct = feature_root / f"{video_id}.pt"
    if direct.is_file():
        return direct
    gazed = feature_root / f"{video_id}_50.pt"
    return gazed if gazed.is_file() else direct


class AnticipationDataset(Dataset):
    def __init__(
        self,
        records: Sequence[AnticipationRecord],
        feature_root: Path,
        classes: int,
        segments: int = 10,
        feature_fps: float = 5.0,
        anticipation_gap: float = 1.0,
        context_seconds: float = 2.0,
        cache_videos: int = 8,
    ):
        self.records = list(records)
        self.feature_root = Path(feature_root)
        self.classes = int(classes)
        self.segments = int(segments)
        self.feature_fps = float(feature_fps)
        self.anticipation_gap = float(anticipation_gap)
        self.context_seconds = float(context_seconds)
        self.cache_videos = max(int(cache_videos), 0)
        self._feature_cache: "OrderedDict[str, torch.Tensor]" = OrderedDict()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        record = self.records[index]
        path = find_feature(self.feature_root, record.video_id)
        feature = self._feature_cache.pop(record.video_id, None)
        if feature is None:
            try:
                feature = torch.load(path, map_location="cpu", weights_only=True)
            except TypeError:
                feature = torch.load(path, map_location="cpu")
            if isinstance(feature, dict):
                feature = feature.get("features", feature.get("feature"))
            feature = torch.as_tensor(feature, dtype=torch.float32)
        if self.cache_videos:
            self._feature_cache[record.video_id] = feature
            while len(self._feature_cache) > self.cache_videos:
                self._feature_cache.popitem(last=False)
        if feature.ndim != 2:
            raise ValueError(f"expected [T,D] feature in {path}")
        end_second = record.start_sec - self.anticipation_gap
        start_second = end_second - self.context_seconds
        start = max(0, int(start_second * self.feature_fps))
        end = min(
            feature.shape[0], max(start + 1, int(end_second * self.feature_fps) + 1)
        )
        clip = feature[start:end]
        if clip.shape[0] != self.segments:
            clip = F.interpolate(
                clip.transpose(0, 1).unsqueeze(0),
                size=self.segments,
                mode="linear",
                align_corners=False,
            ).squeeze(0).transpose(0, 1)
        labels = torch.zeros(self.classes, dtype=torch.float32)
        labels[list(record.labels)] = 1.0
        return {
            "feature": clip,
            "label": labels,
            "view": 0 if record.view == "ego" else 1,
            "sample_id": f"{record.view}:{record.video_id}:{record.start_sec:.3f}",
        }
