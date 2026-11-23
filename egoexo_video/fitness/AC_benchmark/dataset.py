from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.utils.data as data


OFFICIAL_PAIR_MODES = {"paired_official_mixed", "ego_anchor_exo_aux"}


@dataclass
class ACRecord:
    feature_key: str
    label: int
    action_name: str
    video_id: str
    view: str = "unknown"
    raw_view: str = "unknown"
    subset: str = "unknown"
    start_frame: Optional[int] = None
    end_frame: Optional[int] = None
    pair_group_id: str = ""
    ann_idx: int = -1
    segment_time: Optional[Tuple[float, float]] = None


def _canonical_view(text: str) -> str:
    low = str(text or "").lower()
    if "ego" in low:
        return "ego"
    if "exo" in low:
        return "exo"
    return "unknown"


def _official_pair_group_id(video_id: str, view: str) -> str:
    key = str(video_id)
    raw_view = str(view or "")
    if raw_view and key.endswith("_" + raw_view):
        return key[: -len(raw_view) - 1]
    parts = key.split("_")
    if len(parts) >= 3 and parts[-2] in {"ego", "exo"}:
        return "_".join(parts[:-2])
    return key


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class ACDataSet(data.Dataset):
    """Feature-level EgoExo-Fitness action classification dataset.

    Supported inputs, in priority order:
    1. list_file rows: ``feature_key label [action_name] [view]`` or
       ``feature_key action_name [view]``.
    2. ActivityNet-style annotations with labelled action segments.
    3. Interpretable action judgements keyed by action ID.
    """

    def __init__(
        self,
        root_path: str,
        list_file: Optional[str] = None,
        annotation_file: Optional[str] = None,
        split: str = "train",
        action_select: str = "all",
        num_clip: int = 10,
        input_size: Optional[int] = None,
        use_exo: bool = False,
        exo_root_path: Optional[str] = None,
        allow_multi_label_first: bool = False,
        ac_multiview_mode: str = "single",
        paired_same_subset_only: bool = True,
    ) -> None:
        self.root_path = root_path
        self.list_file = list_file
        self.annotation_file = annotation_file
        self.split = split
        self.action_select = action_select
        self.num_clip = int(num_clip)
        self.input_size = None if input_size is None else int(input_size)
        self.use_exo = bool(use_exo)
        self.exo_root_path = exo_root_path
        self.allow_multi_label_first = bool(allow_multi_label_first)
        self.ac_multiview_mode = str(ac_multiview_mode or "single").lower()
        self.paired_same_subset_only = bool(paired_same_subset_only)

        self.records: List[ACRecord] = []
        self.classes: List[str] = []
        self.targets: List[int] = []
        self._paired_aux_records: List[List[ACRecord]] = []
        self.pairing_stats: Dict[str, object] = {}
        self._activitynet_all_records: List[ACRecord] = []
        self._normalized_all_pair_records: List[ACRecord] = []
        self._parse()

    def _parse(self) -> None:
        if self.list_file and os.path.exists(self.list_file):
            records = self._parse_list_file(self.list_file)
        elif self.annotation_file and os.path.exists(self.annotation_file):
            records = self._parse_annotation_file(self.annotation_file)
        else:
            raise FileNotFoundError(
                "[ACDataSet] No usable annotation source found. Provide either "
                f"list_file (got {self.list_file!r}) or annotation_file "
                f"(got {self.annotation_file!r}). The AC benchmark does not "
                "guess train/val splits or labels."
            )

        all_classes = sorted({r.action_name for r in records})
        class_to_idx = {name: i for i, name in enumerate(all_classes)}

        # Always normalize labels to contiguous ids from action_name. Official
        # action IDs may be 1-based or sparse, which would otherwise break CE.
        normalized: List[ACRecord] = []
        for r in records:
            label = class_to_idx[r.action_name]
            normalized.append(
                ACRecord(
                    r.feature_key,
                    label,
                    r.action_name,
                    r.video_id,
                    r.view,
                    r.raw_view,
                    r.subset,
                    r.start_frame,
                    r.end_frame,
                    r.pair_group_id,
                    r.ann_idx,
                    r.segment_time,
                )
            )
        self._normalized_all_pair_records = []
        if self._activitynet_all_records:
            for r in self._activitynet_all_records:
                if r.action_name not in class_to_idx:
                    continue
                self._normalized_all_pair_records.append(
                    ACRecord(
                        r.feature_key,
                        class_to_idx[r.action_name],
                        r.action_name,
                        r.video_id,
                        r.view,
                        r.raw_view,
                        r.subset,
                        r.start_frame,
                        r.end_frame,
                        r.pair_group_id,
                        r.ann_idx,
                        r.segment_time,
                    )
                )

        if self.action_select and str(self.action_select).strip().lower() != "all":
            selected = [x.strip() for x in str(self.action_select).split(",") if x.strip()]
            selected_set = set(selected)
            # Accept either class names or integer class ids.
            selected_ids = {int(x) for x in selected if x.lstrip("-").isdigit()}
            normalized = [
                r
                for r in normalized
                if r.action_name in selected_set or int(r.label) in selected_ids
            ]

        if self.ac_multiview_mode in OFFICIAL_PAIR_MODES and self.list_file:
            raise ValueError(
                f"[ACDataSet] {self.ac_multiview_mode} requires official ActivityNet-style "
                "annotation metadata; list_file rows do not contain pair_group/ann_idx."
            )

        if self.ac_multiview_mode == "ego_anchor_exo_aux":
            normalized = [r for r in normalized if r.view == "ego"]

        if not self.use_exo and self.ac_multiview_mode not in OFFICIAL_PAIR_MODES:
            normalized = [r for r in normalized if r.view in ("ego", "unknown")]

        if not normalized:
            raise RuntimeError(
                f"[ACDataSet] Empty dataset after filtering action_select={self.action_select!r}."
            )

        # Preserve label ids already assigned by the global class list.
        self.records = normalized
        self.classes = all_classes
        self.targets = [int(r.label) for r in self.records]
        self._paired_aux_records = [[] for _ in self.records]
        if self.ac_multiview_mode in OFFICIAL_PAIR_MODES:
            self._build_official_pairs()
        print(
            f"[ACDataSet] split={self.split} records={len(self.records)} "
            f"classes={len(self.classes)} action_select={self.action_select} "
            f"mode={self.ac_multiview_mode}"
        )
        if self.ac_multiview_mode in OFFICIAL_PAIR_MODES:
            print(f"[ACDataSet pairing] {self.pairing_stats}")

    def _parse_list_file(self, list_file: str) -> List[ACRecord]:
        records: List[ACRecord] = []
        with open(list_file, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    raise ValueError(
                        f"[ACDataSet] {list_file}:{line_no} expects at least "
                        "'feature_key label/action_name'."
                    )
                feature_key = parts[0]
                second = parts[1]
                if second.lstrip("-").isdigit():
                    label = int(second)
                    action_name = parts[2] if len(parts) >= 3 else f"class_{label}"
                    view = parts[3] if len(parts) >= 4 else _canonical_view(feature_key)
                    start_frame = int(parts[4]) if len(parts) >= 6 else None
                    end_frame = int(parts[5]) if len(parts) >= 6 else None
                else:
                    label = -1
                    action_name = second
                    view = parts[2] if len(parts) >= 3 else _canonical_view(feature_key)
                    start_frame = int(parts[3]) if len(parts) >= 5 else None
                    end_frame = int(parts[4]) if len(parts) >= 5 else None
                records.append(
                    ACRecord(
                        feature_key=feature_key,
                        label=label,
                        action_name=action_name,
                        video_id=os.path.splitext(os.path.basename(feature_key))[0],
                        view=_canonical_view(view),
                        raw_view=str(view),
                        subset=str(self.split).lower(),
                        start_frame=start_frame,
                        end_frame=end_frame,
                    )
                )
        return records

    def _parse_annotation_file(self, annotation_file: str) -> List[ACRecord]:
        ann = _load_json(annotation_file)
        if "database" in ann:
            return self._parse_activitynet_database(ann)
        # Official README shows interpretable_action_judgement.json as a dict
        # keyed by single action IDs such as "ThEnUZ_action_1".
        return self._parse_interpretable_judgement(ann)

    def _parse_activitynet_database(self, ann: dict) -> List[ACRecord]:
        database = ann.get("database")
        if not isinstance(database, dict):
            raise ValueError("[ACDataSet] ActivityNet annotation missing dict field 'database'.")
        classes = ann.get("classes", [])
        class_to_idx = {str(c): i for i, c in enumerate(classes)}
        records: List[ACRecord] = []
        all_records: List[ACRecord] = []
        for video_id, item in database.items():
            subset = item.get("subset", None)
            if subset is None:
                raise ValueError(
                    f"[ACDataSet] {video_id} has no 'subset'. Please provide a list_file "
                    "or add explicit split handling for this annotation schema."
                )
            split_aliases = {str(self.split).lower()}
            if str(self.split).lower() in {"val", "valid", "validation"}:
                split_aliases.add("test")
            keep_split = str(subset).lower() in split_aliases
            anns = item.get("annotations", [])
            if not isinstance(anns, list) or len(anns) == 0:
                raise ValueError(f"[ACDataSet] {video_id} has no annotations.")
            actor = item.get("actor", None)
            view = item.get("view", None)
            raw_view = str(view or item.get("view", video_id))
            if actor is None or view is None:
                # Older ActivityNet-style files may already use a feature key
                # as the database id. Keep that path, but fail clearly if it
                # cannot be loaded later.
                feature_key = video_id
            else:
                feature_key = os.path.join(str(actor), str(view), "clip_vit_b32_vid_frame_feat.pth")

            for ann_idx, a in enumerate(anns):
                if not isinstance(a, dict) or a.get("label") is None:
                    raise ValueError(f"[ACDataSet] {video_id} annotation {ann_idx} missing label.")
                action_name = str(a["label"])
                label = class_to_idx.get(action_name, -1)
                start_frame = end_frame = None
                segment_time = None
                fps = float(a.get("fps", item.get("fps", 30)))
                if "segment_time" in a and len(a["segment_time"]) == 2:
                    segment_time = (float(a["segment_time"][0]), float(a["segment_time"][1]))
                    start_frame = int(round(float(a["segment_time"][0]) * fps))
                    end_frame = int(round(float(a["segment_time"][1]) * fps))
                elif "segment" in a and len(a["segment"]) == 2 and item.get("seq_st") is not None:
                    segment_time = (float(a["segment"][0]), float(a["segment"][1]))
                    start_frame = int(item["seq_st"] + round(float(a["segment"][0]) * fps))
                    end_frame = int(item["seq_st"] + round(float(a["segment"][1]) * fps))
                else:
                    raise ValueError(
                        f"[ACDataSet] {video_id} annotation {ann_idx} has no usable "
                        "segment_time or segment+seq_st fields."
                    )
                rec = ACRecord(
                    feature_key=feature_key,
                    label=label,
                    action_name=action_name,
                    video_id=f"{video_id}#ann{ann_idx}",
                    view=_canonical_view(raw_view),
                    raw_view=raw_view,
                    subset=str(subset).lower(),
                    start_frame=start_frame,
                    end_frame=end_frame,
                    pair_group_id=_official_pair_group_id(video_id, raw_view),
                    ann_idx=int(ann_idx),
                    segment_time=segment_time,
                )
                all_records.append(rec)
                if keep_split:
                    records.append(rec)
        self._activitynet_all_records = all_records
        return records

    def _parse_interpretable_judgement(self, ann: dict) -> List[ACRecord]:
        records: List[ACRecord] = []
        for key, item in ann.items():
            if not isinstance(item, dict):
                continue
            anns = item.get("annotations", [])
            if not anns:
                continue
            first = anns[0]
            action_name = first.get("action_name") if isinstance(first, dict) else None
            if action_name is None:
                raise ValueError(
                    f"[ACDataSet] {key} missing annotations[0].action_name; "
                    "cannot infer AC label."
                )
            records.append(
                ACRecord(
                    feature_key=key,
                    label=-1,
                    action_name=str(action_name),
                    video_id=key,
                    view=_canonical_view(item.get("frame_root", key)),
                    raw_view=_canonical_view(item.get("frame_root", key)),
                    subset=str(self.split).lower(),
                )
            )
        if not records:
            raise ValueError(
                "[ACDataSet] Unsupported annotation JSON. Supply an ActivityNet annotation file "
                "or an explicit list of labelled examples."
            )
        return records

    def _pair_key(self, rec: ACRecord, view_type: str, *, same_subset: bool = True) -> Tuple[object, ...]:
        subset_key = rec.subset if same_subset else "*"
        return (subset_key, rec.pair_group_id, int(rec.ann_idx), str(view_type))

    @staticmethod
    def _segment_match(a: Optional[Tuple[float, float]], b: Optional[Tuple[float, float]], tol: float = 1e-4) -> bool:
        if a is None or b is None:
            return True
        return abs(float(a[0]) - float(b[0])) <= tol and abs(float(a[1]) - float(b[1])) <= tol

    def _build_official_pairs(self) -> None:
        pair_index: Dict[Tuple[object, ...], List[ACRecord]] = {}
        pair_index_any_subset: Dict[Tuple[object, ...], List[ACRecord]] = {}
        all_pair_records = self._normalized_all_pair_records or self.records
        for rec in all_pair_records:
            if rec.view not in {"ego", "exo"} or not rec.pair_group_id or int(rec.ann_idx) < 0:
                continue
            pair_index.setdefault(self._pair_key(rec, rec.view, same_subset=True), []).append(rec)
        for rec in all_pair_records:
            if rec.view not in {"ego", "exo"} or not rec.pair_group_id or int(rec.ann_idx) < 0:
                continue
            pair_index_any_subset.setdefault(self._pair_key(rec, rec.view, same_subset=False), []).append(rec)

        aux_records: List[List[ACRecord]] = []
        paired = 0
        blocked = 0
        missing = 0
        aux_view_total = 0
        for rec in self.records:
            if self.ac_multiview_mode == "ego_anchor_exo_aux":
                opp = "exo" if rec.view == "ego" else "unknown"
            else:
                opp = "exo" if rec.view == "ego" else "ego" if rec.view == "exo" else "unknown"
            candidates: List[ACRecord] = []
            any_subset_candidates: List[ACRecord] = []
            if opp != "unknown" and rec.pair_group_id and int(rec.ann_idx) >= 0:
                candidates = pair_index.get(self._pair_key(rec, opp, same_subset=True), [])
                any_subset_candidates = pair_index_any_subset.get(self._pair_key(rec, opp, same_subset=False), [])
            valid = [
                c
                for c in candidates
                if c.label == rec.label
                and c.action_name == rec.action_name
                and self._segment_match(c.segment_time, rec.segment_time)
            ]
            if valid:
                paired += 1
                aux_view_total += len(valid)
            else:
                cross_only = [
                    c
                    for c in any_subset_candidates
                    if c.subset != rec.subset
                    and c.label == rec.label
                    and c.action_name == rec.action_name
                    and self._segment_match(c.segment_time, rec.segment_time)
                ]
                if cross_only:
                    blocked += 1
                else:
                    missing += 1
            aux_records.append(valid)

        self._paired_aux_records = aux_records
        total = max(len(self.records), 1)
        self.pairing_stats = {
            "mode": self.ac_multiview_mode,
            "paired_official_mixed": self.ac_multiview_mode == "paired_official_mixed",
            "ego_anchor_exo_aux": self.ac_multiview_mode == "ego_anchor_exo_aux",
            "anchors": int(len(self.records)),
            "paired_anchors": int(paired),
            "aux_missing": int(missing),
            "aux_cross_subset_blocked": int(blocked),
            "aux_coverage": float(paired / total),
            "aux_view_count_mean": float(aux_view_total / max(paired, 1)),
            "same_subset_only": bool(self.paired_same_subset_only),
        }

    def _feature_candidates(self, key: str) -> List[str]:
        roots = [self.root_path]
        if self.use_exo and self.exo_root_path and self.exo_root_path not in roots:
            roots.append(self.exo_root_path)
        candidates: List[str] = []
        if os.path.isabs(key):
            candidates.extend([key, key + ".npz", key + ".npy", key + ".pth", key + ".pt"])
        for root in roots:
            if not root:
                continue
            candidates.extend(
                [
                    os.path.join(root, key),
                    os.path.join(root, key + ".npz"),
                    os.path.join(root, key + ".npy"),
                    os.path.join(root, key + ".pth"),
                    os.path.join(root, key + ".pt"),
                    os.path.join(root, os.path.basename(key)),
                    os.path.join(root, os.path.basename(key) + ".npz"),
                    os.path.join(root, os.path.basename(key) + ".npy"),
                    os.path.join(root, os.path.basename(key) + ".pth"),
                    os.path.join(root, os.path.basename(key) + ".pt"),
                ]
            )
        return list(dict.fromkeys(candidates))

    def _load_features(self, key: str, start_frame: Optional[int] = None, end_frame: Optional[int] = None) -> np.ndarray:
        for path in self._feature_candidates(key):
            if not os.path.exists(path):
                continue
            if path.endswith(".npz"):
                obj = np.load(path)
                arr = obj["arr_0"] if "arr_0" in obj else obj[list(obj.keys())[0]]
            elif path.endswith(".npy"):
                arr = np.load(path)
            elif path.endswith(".pth") or path.endswith(".pt"):
                obj = torch.load(path, map_location="cpu")
                if isinstance(obj, dict):
                    if "clip_feat" in obj:
                        arr = obj["clip_feat"]
                    elif "arr_0" in obj:
                        arr = obj["arr_0"]
                    else:
                        raise ValueError(
                            f"[ACDataSet] Torch feature {path} dict missing 'clip_feat'. "
                            f"Available keys: {list(obj.keys())[:10]}"
                        )
                else:
                    arr = obj
            else:
                continue
            if torch.is_tensor(arr):
                arr = arr.detach().cpu().numpy()
            arr = np.asarray(arr, dtype=np.float32)
            while arr.ndim > 2 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.ndim != 2:
                raise ValueError(f"[ACDataSet] Feature {path} must be [T,D] or [D], got {arr.shape}.")
            if start_frame is not None and end_frame is not None:
                s = max(0, int(start_frame))
                e = min(int(end_frame), int(arr.shape[0]))
                if e <= s:
                    raise ValueError(
                        f"[ACDataSet] Bad segment for {path}: start={start_frame}, "
                        f"end={end_frame}, feature_len={arr.shape[0]}."
                    )
                arr = arr[s:e]
            if self.input_size is not None and int(arr.shape[-1]) != self.input_size:
                raise ValueError(
                    f"[ACDataSet] Feature dim mismatch for {path}: expected "
                    f"{self.input_size}, got {arr.shape[-1]}."
                )
            return self._sample_frames(arr, self.num_clip)
        raise FileNotFoundError(
            f"[ACDataSet] Cannot find feature for key={key!r}. Tried examples: "
            f"{self._feature_candidates(key)[:6]}"
        )

    @staticmethod
    def _sample_frames(features: np.ndarray, target_len: int) -> np.ndarray:
        if int(target_len) <= 0:
            return features
        t = int(features.shape[0])
        if t == target_len:
            return features
        if t <= 0:
            raise ValueError("[ACDataSet] Empty temporal feature.")
        idx = np.linspace(0, t - 1, int(target_len), dtype=int)
        return features[idx]

    def __getitem__(self, index: int) -> Dict[str, object]:
        rec = self.records[int(index)]
        feat = self._load_features(rec.feature_key, rec.start_frame, rec.end_frame)
        item = {
            "video_feat": torch.from_numpy(feat),
            "label": torch.tensor(int(rec.label), dtype=torch.long),
            "target": torch.tensor(int(rec.label), dtype=torch.long),
            "action_name": rec.action_name,
            "video_id": rec.video_id,
            "view": rec.view,
            "anchor_view": rec.view,
            "raw_view": rec.raw_view,
            "pair_group_id": rec.pair_group_id,
            "pair_annotation_index": torch.tensor(int(rec.ann_idx), dtype=torch.long),
            "start_frame": torch.tensor(-1 if rec.start_frame is None else int(rec.start_frame), dtype=torch.long),
            "end_frame": torch.tensor(-1 if rec.end_frame is None else int(rec.end_frame), dtype=torch.long),
        }
        if self.ac_multiview_mode in OFFICIAL_PAIR_MODES:
            aux_recs = self._paired_aux_records[int(index)] if self._paired_aux_records else []
            aux_feats = [self._load_features(a.feature_key, a.start_frame, a.end_frame) for a in aux_recs]
            if aux_feats:
                aux_feat = np.mean(np.stack(aux_feats, axis=0), axis=0).astype(np.float32)
                aux_mask = 1.0
                aux_view_type = aux_recs[0].view
            else:
                aux_feat = np.zeros_like(feat, dtype=np.float32)
                aux_mask = 0.0
                aux_view_type = "none"
            item.update(
                {
                    "aux_feat": torch.from_numpy(aux_feat),
                    "aux_mask": torch.tensor(aux_mask, dtype=torch.float32),
                    "aux_view_count": torch.tensor(len(aux_feats), dtype=torch.long),
                    "aux_view_type": aux_view_type,
                }
            )
        return item

    def __len__(self) -> int:
        return len(self.records)


def get_metrics(logits: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    logits = np.asarray(logits)
    labels = np.asarray(labels).astype(np.int64)
    if logits.ndim != 2:
        raise ValueError(f"get_metrics expects logits [N,C], got {logits.shape}")
    pred = logits.argmax(axis=1)
    return {"Acc": float((pred == labels).mean()) if labels.size else float("nan")}
