from __future__ import annotations

import json
import ast
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


def load_procedure_map(path: Path) -> dict[str, int]:
    raw = json.loads(path.read_text())
    if isinstance(raw, dict):
        raw = raw.get("videos", raw.get("data", list(raw.values())))
    result = {}
    for row in raw:
        uid = row.get("video_uid", row.get("video_id"))
        task = str(row["task"])
        if not task.startswith("task") or not task[4:].isdigit():
            raise ValueError(f"invalid task: {task}")
        index = int(task[4:])
        if index not in range(1, 9):
            raise ValueError(f"EgoExoLearn protocol supports task1..task8, got {task}")
        result[str(uid)] = index - 1
    return result


@dataclass(frozen=True)
class AnticipationEvent:
    sample_id: str
    event_id: str
    video_id: str
    annotation_id: str
    start_sec: float
    end_sec: float
    verb_labels: tuple[int, ...]
    noun_labels: tuple[int, ...]
    view: str
    split: str
    home_session: int


def _valid_map(values):
    return {int(raw): index for index, raw in enumerate(values)}


def parse_anticipation_csv(path: Path, view: str, split: str, procedures, valid_verbs, valid_nouns):
    verbs, nouns = _valid_map(valid_verbs), _valid_map(valid_nouns)
    raw_rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for line_no, row in enumerate(csv.DictReader(handle), 2):
            video = row["video_id"]
            if video not in procedures:
                raise ValueError(f"{path}:{line_no}: missing procedure metadata for {video}")
            start, end = float(row["start_sec"]), float(row["end_sec"])
            if start < 3.0:
                continue
            verb = tuple(sorted({verbs[int(x)] for x in ast.literal_eval(row["verb"]) if int(x) in verbs}))
            noun = tuple(sorted({nouns[int(x)] for x in ast.literal_eval(row["noun"]) if int(x) in nouns}))
            if not verb and not noun:
                continue
            annotation = row.get("annotation_id", "")
            event_id = f"{video}:{annotation}:{start:.6f}:{end:.6f}"
            base_id = f"{view}:{event_id}"
            raw_rows.append((base_id, event_id, video, annotation, start, end, verb, noun))
    counts = Counter(row[0] for row in raw_rows)
    seen = defaultdict(int)
    events = []
    for base_id, event_id, video, annotation, start, end, verb, noun in raw_rows:
        seen[base_id] += 1
        sample_id = base_id if counts[base_id] == 1 else f"{base_id}#occurrence={seen[base_id]}"
        events.append(AnticipationEvent(sample_id, event_id, video, annotation, start, end, verb, noun, view, split, procedures[video]))
    return tuple(events)


def _read_ids(path: Path):
    return [int(line) for line in path.read_text().splitlines() if line.strip()]


def build_anticipation_stream(config, seed: int):
    from .schemas import BenchmarkStream
    from .stream import SourceSample, assign_stream, partition_units

    data = config["data"]
    root = Path(data["anticipation_annotations"])
    procedures = load_procedure_map(Path(data["anticipation_procedures"]))
    verbs = _read_ids(root / "valid_verbs.txt")
    nouns = _read_ids(root / "valid_nouns.txt")
    parsed = {}
    for split in ("train", "val", "test"):
        parsed[split] = tuple(
            event
            for view in ("ego", "exo")
            for event in parse_anticipation_csv(root / f"{view}_{split}_valid.csv", view, split, procedures, verbs, nouns)
        )
    protected = {event.event_id for split in ("val", "test") for event in parsed[split]}
    removed = [event.sample_id for event in parsed["train"] if event.event_id in protected]
    train = [event for event in parsed["train"] if event.event_id not in protected]
    partition = partition_units([str(i) for i in range(8)], 0.5, seed)
    source = [
        SourceSample(
            event.sample_id, str(event.home_session), event.home_session,
            {
                "_assignment_key": event.event_id,
                "video_id": event.video_id,
                "annotation_id": event.annotation_id,
                "start_sec": event.start_sec,
                "end_sec": event.end_sec,
                "verb_labels": list(event.verb_labels),
                "noun_labels": list(event.noun_labels),
                "view": event.view,
            },
        )
        for event in train
    ]
    assigned = assign_stream(source, partition, 8, 0.3, seed)
    eval_sessions = {}
    for split in ("val", "test"):
        members = {str(i): [] for i in range(8)}
        for event in parsed[split]:
            members[str(event.home_session)].append(event.sample_id)
        eval_sessions[split] = members
    sources = {
        "procedure_metadata": str(data["anticipation_procedures"]),
        **{f"{view}_{split}": str(root / f"{view}_{split}_valid.csv") for split in ("train", "val", "test") for view in ("ego", "exo")},
        "valid_verbs": str(root / "valid_verbs.txt"),
        "valid_nouns": str(root / "valid_nouns.txt"),
    }
    return BenchmarkStream("anticipation", seed, 8, 0.5, 0.3, partition, assigned, eval_sessions, sources, {"removed_train_overlap": removed})
