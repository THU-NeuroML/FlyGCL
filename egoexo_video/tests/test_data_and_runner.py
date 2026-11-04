from pathlib import Path

import numpy as np
import torch
from torch import nn

from flygcl.data import (
    AnticipationDataset,
    AnticipationRecord,
    ExoPools,
    SkillDataset,
    read_pairs,
)
from flygcl.runner import _train, build_model


def _write_npz(path: Path, value: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, np.full((5, 8), value, dtype=np.float32))


def test_skill_dataset_loads_ego_pairs_and_action_matched_exo(tmp_path):
    pair_file = tmp_path / "pairs.txt"
    pair_file.write_text("06_a_b_c 06_d_e_f\n")
    ego_root = tmp_path / "ego"
    _write_npz(ego_root / "06_a_b_c.npz", 1.0)
    _write_npz(ego_root / "06_d_e_f.npz", 0.0)
    exo_root = tmp_path / "exo"
    _write_npz(exo_root / "06" / "first.npz", 0.5)
    _write_npz(exo_root / "06" / "second.npz", 0.6)
    for group in ("18", "20", "131415"):
        _write_npz(exo_root / group / "first.npz", 0.5)
        _write_npz(exo_root / group / "second.npz", 0.6)

    dataset = SkillDataset(
        read_pairs(pair_file),
        ego_root,
        ExoPools(exo_root),
        "val",
        0,
        "ego_exo",
        expected_dim=8,
    )
    sample = dataset[0]
    assert sample["better"].shape == sample["worse"].shape == sample["exo"].shape == (5, 8)


def test_anticipation_dataset_extracts_fixed_length_context(tmp_path):
    torch.save(torch.randn(30, 8), tmp_path / "video.pt")
    record = AnticipationRecord(
        "video", 4.0, 5.0, (1,), "ego", "train", home_session=0, primary_label=1
    )
    sample = AnticipationDataset([record], tmp_path, classes=3, segments=10)[0]
    assert sample["feature"].shape == (10, 8)
    assert sample["label"].tolist() == [0.0, 1.0, 0.0]
    assert sample["view"] == 0


def test_runner_builds_only_the_requested_flygcl_benchmark():
    skill = build_model("skill", "ego_only", 8, 1, 4, {}, 42)
    action = build_model("anticipation", "ego_only", 8, 3, 8, {}, 42, target="noun")
    assert skill.__class__.__name__ == "FlyGCLSkillModel"
    assert action.__class__.__name__ == "FlyGCLActionModel"


def test_training_loop_accepts_direct_scalar_loss():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))

        def begin_task(self, session):
            self.session = session

        def task_loss(self, batch, session):
            return self.weight.square() * batch["feature"].mean()

        def update_ema(self):
            pass

        def update_statistics(self, batch, session):
            pass

        def finish_session(self, session):
            pass

    model = Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    history = _train(
        model,
        [{"feature": torch.ones(2, 1), "sample_id": ["a", "b"]}],
        optimizer,
        torch.device("cpu"),
        0,
        1.0,
    )
    assert history["steps"] == 1
    assert history["duplicate_samples"] == 0
