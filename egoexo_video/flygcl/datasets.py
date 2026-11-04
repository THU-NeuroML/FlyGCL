from __future__ import annotations

from pathlib import Path

from torch.utils.data import Dataset

from .data import AnticipationDataset, AnticipationRecord, ExoPools, load_feature


class SkillManifestDataset(Dataset):
    def __init__(self, rows, ego_root: Path, exo_pools: ExoPools, setting: str):
        self.rows = list(rows)
        self.ego_root = Path(ego_root)
        self.exo_pools = exo_pools
        self.setting = setting

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        payload = row["payload"]
        result = {
            "better": load_feature(self.ego_root / f"{payload['better']}.npz"),
            "worse": load_feature(self.ego_root / f"{payload['worse']}.npz"),
            "label": 1.0,
            "sample_id": row["sample_id"],
        }
        if self.setting != "ego_only":
            path = self.exo_pools.choose(
                int(row["home_session"]), "train", row["sample_id"]
            )
            result["exo"] = load_feature(path)
            result["exo_id"] = path.stem
        return result


class ManifestAnticipationDataset(AnticipationDataset):
    def __init__(self, records, sample_ids, feature_root, classes, segments):
        super().__init__(records, feature_root, classes, segments)
        self.sample_ids = tuple(sample_ids)

    def __getitem__(self, index):
        result = super().__getitem__(index)
        result["sample_id"] = self.sample_ids[index]
        return result


class DiagnosticAnticipationDataset(AnticipationDataset):
    def __getitem__(self, index):
        result = super().__getitem__(index)
        result["home_session"] = int(self.records[index].home_session)
        return result


def action_record(row, target: str):
    payload = row["payload"]
    labels = tuple(payload[f"{target}_labels"])
    return AnticipationRecord(
        payload["video_id"],
        float(payload["start_sec"]),
        float(payload["end_sec"]),
        labels,
        payload["view"],
        "train",
        int(row["home_session"]),
        min(labels) if labels else -1,
    )


def action_dataset(rows, target: str, feature_root: Path, classes: int, segments=10):
    selected = [row for row in rows if row["payload"][f"{target}_labels"]]
    return ManifestAnticipationDataset(
        [action_record(row, target) for row in selected],
        [row["sample_id"] for row in selected],
        feature_root,
        classes,
        segments,
    )


def diagnostic_action_dataset(records, feature_root, classes, segments=10):
    return DiagnosticAnticipationDataset(records, feature_root, classes, segments)
