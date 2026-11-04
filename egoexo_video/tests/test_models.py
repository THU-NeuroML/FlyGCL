import torch

from flygcl.models import FlyGCLActionModel, FlyGCLSkillModel


def _config(**overrides):
    config = {
        "temporal_dim": 4,
        "attention_hidden_dim": 8,
        "num_filters": 2,
        "analytic_expansion_dim": 12,
        "router_expansion_dim": 12,
        "ridge": 1.0,
        "bottleneck": 4,
        "router_score_scale": 4.0,
        "router_temperature": 1.0,
        "entropy_threshold": 0.85,
        "global_weight": 0.25,
        "expert_weight": 1.0,
        "prototype_weight": 0.2,
        "prior_tau": 0.0,
        "distill_weight": 0.1,
        "cross_view_weight": 0.1,
        "negative_focal_gamma": 2.0,
        "ema_rates": [0.9, 0.99],
        "maturity_start_experts": 1,
        "maturity_full_experts": 3,
        "untrained_view_weight": 0.75,
        "noun_prototypes_per_class": 2,
        "noun_prototype_spawn_similarity": 0.8,
        "reliability_temperature": 0.5,
        "reliability_min_scale": 0.25,
        "reliability_max_scale": 1.5,
        "reliability_min_observations": 1,
        "skill_triplet_weight": 1.0,
        "relation_hidden_dim": 8,
        "rn_weight": 0.5,
    }
    config.update(overrides)
    return config


def _skill_batch(setting, rows=3):
    batch = {
        "better": torch.randn(rows, 5, 8),
        "worse": torch.randn(rows, 5, 8),
    }
    if setting != "ego_only":
        batch["exo"] = torch.randn(rows, 1, 5, 8)
    return batch


def test_skill_model_is_antisymmetric_and_replay_free():
    model = FlyGCLSkillModel(8, 4, _config(), 42, "ego_exo_rn")
    model.begin_task(0)
    batch = _skill_batch("ego_exo_rn")
    swapped = {**batch, "better": batch["worse"], "worse": batch["better"]}

    torch.testing.assert_close(
        model.forward_batch(batch, 0, True),
        -model.forward_batch(swapped, 0, True),
        atol=1e-6,
        rtol=1e-6,
    )
    model.task_loss(batch, 0).backward()
    model.update_ema()
    model.update_statistics(batch, 0)
    model.finish_session(0)

    torch.testing.assert_close(
        model.forward_batch(batch, 0, False),
        -model.forward_batch(swapped, 0, False),
        atol=1e-6,
        rtol=1e-6,
    )
    assert model.state_audit()["stored_examples"] == 0


def test_skill_transfer_loss_updates_temporal_attention():
    model = FlyGCLSkillModel(8, 4, _config(), 42, "ego_exo_tl")
    loss = model.transfer_loss(_skill_batch("ego_exo_tl"))
    loss.backward()
    gradients = [parameter.grad for parameter in model.encoder.attention.parameters()]
    assert any(gradient is not None and gradient.abs().sum() > 0 for gradient in gradients)


def test_action_model_trains_both_prediction_targets_without_replay():
    for target in ("verb", "noun"):
        model = FlyGCLActionModel(
            input_dim=8,
            classes=3,
            sessions=8,
            cfg=_config(),
            seed=42,
            setting="ego_exo",
            target=target,
        )
        model.begin_task(0)
        batch = {
            "feature": torch.randn(4, 5, 8),
            "label": torch.eye(3)[torch.tensor([0, 1, 2, 0])],
            "view": torch.tensor([0, 1, 0, 1]),
        }
        model.task_loss(batch, 0).backward()
        model.update_ema()
        model.update_statistics(batch, 0)
        model.finish_session(0)

        assert model.forward_batch(batch, 0, False).shape == (4, 3)
        assert model.state_audit()["stored_examples"] == 0
