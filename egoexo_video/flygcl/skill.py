"""Replay-free FlyGCL model for pairwise skill ranking."""

from __future__ import annotations

from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .action_base import CalibratedSoftRouter, MultiTimescaleExpert


def _module_bytes(module: nn.Module) -> int:
    tensors = list(module.parameters()) + list(module.buffers())
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


class TemporalQualityEncoder(nn.Module):
    """Trainable multi-filter temporal attention for skill assessment."""

    retains_examples = False

    def __init__(self, input_dim: int, hidden_dim: int, filters: int):
        super().__init__()
        if filters < 1:
            raise ValueError("num_filters must be positive")
        self.attention = nn.ModuleList(
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
            for _ in range(filters)
        )

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        if feature.ndim != 3:
            raise ValueError(f"expected [B,T,D], got {tuple(feature.shape)}")
        weights = torch.stack(
            [torch.softmax(branch(feature), dim=1) for branch in self.attention],
            dim=1,
        )
        return (feature.unsqueeze(1) * weights).sum(dim=2).mean(dim=1)


class PairwiseRidgeRegressor(nn.Module):
    """Odd analytic rank head represented only by sufficient statistics."""

    retains_examples = False

    def __init__(
        self,
        input_dim: int,
        expansion_dim: int,
        ridge: float = 1.0,
        seed: int = 42,
    ):
        super().__init__()
        generator = torch.Generator().manual_seed(int(seed))
        projection = torch.randn(
            input_dim, expansion_dim, generator=generator
        ) / float(input_dim) ** 0.5
        self.register_buffer("projection", projection)
        self.register_buffer("gram", torch.zeros(expansion_dim, expansion_dim))
        self.register_buffer("cross", torch.zeros(expansion_dim, 1))
        self.register_buffer("weights", torch.zeros(expansion_dim, 1))
        self.register_buffer("samples_seen", torch.zeros((), dtype=torch.long))
        self.ridge = float(ridge)

    def features(self, difference: torch.Tensor) -> torch.Tensor:
        # tanh has no bias and is odd, so the predicted ranking margin is
        # anti-symmetric by construction.
        return torch.tanh(difference @ self.projection)

    @torch.no_grad()
    def collect(self, difference: torch.Tensor) -> None:
        values = difference.detach()
        augmented = torch.cat((values, -values), dim=0)
        targets = torch.cat(
            (
                values.new_ones((values.shape[0], 1)),
                -values.new_ones((values.shape[0], 1)),
            ),
            dim=0,
        )
        phi = self.features(augmented).to(self.gram.dtype)
        self.gram.add_(phi.T @ phi)
        self.cross.add_(phi.T @ targets.to(phi.dtype))
        self.samples_seen.add_(augmented.shape[0])

    @torch.no_grad()
    def solve(self) -> None:
        identity = torch.eye(
            self.gram.shape[0], device=self.gram.device, dtype=self.gram.dtype
        )
        self.weights.copy_(
            torch.linalg.solve(self.gram + self.ridge * identity, self.cross)
        )

    def forward(self, difference: torch.Tensor) -> torch.Tensor:
        return (self.features(difference) @ self.weights).squeeze(-1)

    def state_bytes(self) -> int:
        return sum(value.numel() * value.element_size() for value in self.buffers())


class PairwiseReliability(nn.Module):
    """Causal expert calibration measured with pairwise logistic loss."""

    retains_examples = False

    def __init__(
        self,
        temperature: float = 0.5,
        min_scale: float = 0.25,
        max_scale: float = 1.5,
        min_observations: int = 32,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError("reliability_temperature must be positive")
        self.temperature = float(temperature)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.min_observations = int(min_observations)
        self.register_buffer("loss_sum", torch.zeros(2))
        self.register_buffer("observations", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def collect(self, global_margin: torch.Tensor, expert_margin: torch.Tensor) -> None:
        self.loss_sum[0].add_(F.softplus(-global_margin.detach()).sum())
        self.loss_sum[1].add_(F.softplus(-expert_margin.detach()).sum())
        self.observations.add_(global_margin.numel())

    def expert_scale(self) -> torch.Tensor:
        if int(self.observations.item()) < self.min_observations:
            return self.loss_sum.new_ones(())
        means = self.loss_sum / self.observations.clamp_min(1)
        return ((means[0] - means[1]) / self.temperature).clamp(
            -10.0, 10.0
        ).exp().clamp(self.min_scale, self.max_scale)

    def state_bytes(self) -> int:
        return sum(value.numel() * value.element_size() for value in self.buffers())


class FlyGCLSkillModel(nn.Module):
    """FlyGCL ranker for the continual skill assessment benchmark."""

    retains_examples = False

    def __init__(
        self,
        input_dim: int,
        sessions: int,
        cfg: Mapping[str, object],
        seed: int,
        setting: str,
    ):
        super().__init__()
        if setting not in {"ego_exo_rn", "ego_exo_tl", "ego_only"}:
            raise ValueError(f"unsupported skill setting: {setting}")
        self.input_dim = int(input_dim)
        self.sessions = int(sessions)
        self.setting = setting
        self.cfg = dict(cfg)
        self.encoder = TemporalQualityEncoder(
            input_dim,
            int(cfg.get("attention_hidden_dim", 512)),
            int(cfg.get("num_filters", 3)),
        )
        ridge = float(cfg.get("ridge", 1.0))
        self.global_rank = PairwiseRidgeRegressor(
            input_dim,
            int(cfg.get("analytic_expansion_dim", 512)),
            ridge,
            seed + 101,
        )
        self.router = CalibratedSoftRouter(
            input_dim,
            int(cfg.get("router_expansion_dim", 512)),
            sessions,
            ridge,
            float(cfg.get("router_score_scale", 8.0)),
            float(cfg.get("router_temperature", 1.0)),
            float(cfg.get("entropy_threshold", 0.85)),
            seed + 211,
        )
        ema_rates = tuple(float(value) for value in cfg.get("ema_rates", (0.9, 0.99)))
        if len(ema_rates) != 2:
            raise ValueError("FlyGCL requires fast and slow EMA rates")
        self.experts = nn.ModuleList(
            MultiTimescaleExpert(
                input_dim,
                1,
                int(cfg.get("bottleneck", 128)),
                ema_rates,
            )
            for _ in range(sessions)
        )
        for expert in self.experts:
            expert.online.requires_grad_(False)
        relation_hidden = int(cfg.get("relation_hidden_dim", 256))
        self.relation = nn.Sequential(
            nn.Linear(3 * input_dim, relation_hidden),
            nn.GELU(),
            nn.Linear(relation_hidden, 1),
        )
        self.reliability = PairwiseReliability(
            float(cfg.get("reliability_temperature", 0.5)),
            float(cfg.get("reliability_min_scale", 0.25)),
            float(cfg.get("reliability_max_scale", 1.5)),
            int(cfg.get("reliability_min_observations", 32)),
        )
        self.register_buffer("pairs_seen", torch.zeros((), dtype=torch.long))
        self.current_task = -1
        self.active_experts = 0

    @staticmethod
    def _flatten_exo(exo: torch.Tensor) -> torch.Tensor:
        return exo.reshape(exo.shape[0], -1, exo.shape[-1])

    def encode_pair(
        self, batch: Mapping[str, object]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        better = self.encoder(batch["better"])  # type: ignore[index]
        worse = self.encoder(batch["worse"])  # type: ignore[index]
        reference = None
        if self.setting != "ego_only" and "exo" in batch:
            reference = self.encoder(
                self._flatten_exo(batch["exo"])  # type: ignore[arg-type]
            )
        return better, worse, reference

    @staticmethod
    def pair_query(better: torch.Tensor, worse: torch.Tensor) -> torch.Tensor:
        return 0.5 * (better + worse)

    @staticmethod
    def _view(embedding: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            embedding.shape[0], device=embedding.device, dtype=torch.long
        )

    def begin_task(self, task: int) -> None:
        if not 0 <= int(task) < self.sessions:
            raise ValueError(f"task out of range: {task}")
        self.current_task = int(task)
        current = self.experts[self.current_task]
        if self.current_task > 0:
            current.online.load_state_dict(
                self.experts[self.current_task - 1].online.state_dict()
            )
            current.reset_ema()
        current.online.requires_grad_(True)
        current.online.train(self.training)

    def _relation_margin(
        self,
        better: torch.Tensor,
        worse: torch.Tensor,
        reference: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.setting != "ego_exo_rn" or reference is None:
            return better.new_zeros(better.shape[0])
        difference = better - worse
        positive = torch.cat((difference, reference, difference * reference), dim=1)
        negative_difference = -difference
        negative = torch.cat(
            (negative_difference, reference, negative_difference * reference), dim=1
        )
        return 0.5 * (
            self.relation(positive).squeeze(-1)
            - self.relation(negative).squeeze(-1)
        )

    def _current_margin(
        self,
        better: torch.Tensor,
        worse: torch.Tensor,
        reference: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.current_task < 0:
            raise RuntimeError("begin_task must be called before training")
        expert = self.experts[self.current_task]
        view = self._view(better)
        expert.mark_view_valid(view)
        margin = (
            expert.online.predict(better, view).squeeze(-1)
            - expert.online.predict(worse, view).squeeze(-1)
        )
        return margin + float(self.cfg.get("rn_weight", 1.0)) * self._relation_margin(
            better, worse, reference
        )

    def _routed_expert_margins(
        self,
        better: torch.Tensor,
        worse: torch.Tensor,
    ) -> tuple[list[torch.Tensor], object]:
        decision = self.router.decide(
            self.pair_query(better, worse), self.active_experts
        )
        variants = [better.new_zeros(better.shape[0]) for _ in range(3)]
        view = self._view(better)
        for rank in range(decision.indices.shape[1]):
            routes = decision.indices[:, rank]
            for expert_index in range(self.active_experts):
                rows = routes.eq(expert_index)
                if not rows.any():
                    continue
                predictions_better = self.experts[expert_index].predictions(
                    better[rows], view[rows]
                )
                predictions_worse = self.experts[expert_index].predictions(
                    worse[rows], view[rows]
                )
                contribution = decision.weights[rows, rank]
                for output, score_better, score_worse in zip(
                    variants, predictions_better, predictions_worse
                ):
                    output[rows] = output[rows] + contribution * (
                        score_better.squeeze(-1) - score_worse.squeeze(-1)
                    )
        return variants, decision

    def _components(
        self,
        better: torch.Tensor,
        worse: torch.Tensor,
        reference: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        global_margin = self.global_rank(better - worse)
        expert_online = torch.zeros_like(global_margin)
        expert_fast = torch.zeros_like(global_margin)
        expert_slow = torch.zeros_like(global_margin)
        gate = torch.zeros_like(global_margin)
        if self.active_experts:
            variants, decision = self._routed_expert_margins(better, worse)
            expert_online, expert_fast, expert_slow = variants
            gate = 1.0 - decision.fallback
        relation = float(self.cfg.get("rn_weight", 1.0)) * self._relation_margin(
            better, worse, reference
        )
        fused = (
            float(self.cfg.get("global_weight", 0.25)) * global_margin
            + float(self.cfg.get("expert_weight", 1.0))
            * gate
            * self.reliability.expert_scale()
            * expert_fast
            + relation
        )
        return {
            "fused": fused,
            "global": global_margin,
            "expert_online": expert_online,
            "expert_fast": expert_fast,
            "expert_slow": expert_slow,
            "relation": relation,
        }

    def forward_batch(
        self,
        batch: Mapping[str, object],
        task: int = 0,
        training: bool = True,
    ) -> torch.Tensor:
        better, worse, reference = self.encode_pair(batch)
        if training:
            return self._current_margin(better, worse, reference)
        return self._components(better, worse, reference)["fused"]

    def transfer_loss(self, batch: Mapping[str, object]) -> torch.Tensor:
        better, worse, reference = self.encode_pair(batch)
        if reference is None:
            return better.sum() * 0.0
        positive_distance = (reference - better).square().sum(dim=1).sqrt()
        negative_distance = (reference - worse).square().sum(dim=1).sqrt()
        return F.softplus(positive_distance - negative_distance).mean()

    def task_loss(self, batch: Mapping[str, object], task: int = 0) -> torch.Tensor:
        better, worse, reference = self.encode_pair(batch)
        margin = self._current_margin(better, worse, reference)
        loss = F.softplus(-margin).mean()
        distill_weight = float(self.cfg.get("distill_weight", 0.1))
        if self.active_experts and distill_weight:
            with torch.no_grad():
                previous = self._components(better, worse, reference)["fused"]
            loss = loss + distill_weight * F.mse_loss(margin, previous)
        if self.setting == "ego_exo_tl" and reference is not None:
            positive_distance = (reference - better).square().sum(dim=1).sqrt()
            negative_distance = (reference - worse).square().sum(dim=1).sqrt()
            loss = loss + float(self.cfg.get("skill_triplet_weight", 1.0)) * (
                F.softplus(positive_distance - negative_distance).mean()
            )
        return loss

    def distill_vector(
        self,
        batch: Mapping[str, object],
        task: int = 0,
        training: bool = True,
    ) -> torch.Tensor:
        return self.forward_batch(batch, task, training).unsqueeze(1)

    @torch.no_grad()
    def update_ema(self) -> None:
        if self.current_task >= 0:
            self.experts[self.current_task].update_ema()

    @torch.no_grad()
    def update_statistics(self, batch: Mapping[str, object], task: int) -> None:
        better, worse, reference = self.encode_pair(batch)
        difference = better - worse
        if self.active_experts:
            components = self._components(better, worse, reference)
            self.reliability.collect(
                components["global"], components["expert_fast"]
            )
        self.global_rank.collect(difference)
        routes = torch.full(
            (better.shape[0],),
            int(task),
            device=better.device,
            dtype=torch.long,
        )
        self.router.collect(self.pair_query(better, worse), routes)
        self.pairs_seen.add_(better.shape[0])
        self.experts[int(task)].mark_view_valid(self._view(better))

    @torch.no_grad()
    def finish_session(self, task: int) -> None:
        self.global_rank.solve()
        self.router.solve()
        self.experts[int(task)].freeze()
        self.active_experts = max(self.active_experts, int(task) + 1)
        self.current_task = -1

    def diagnostics(self) -> dict[str, object]:
        return {
            "benchmark": "skill",
            "setting": self.setting,
            "active_experts": self.active_experts,
            "pairs_seen": int(self.pairs_seen.item()),
            "analytic_samples_seen": int(self.global_rank.samples_seen.item()),
            "router_samples_seen": int(self.router.samples_seen.item()),
            "reliability_observations": int(self.reliability.observations.item()),
        }

    def state_audit(self) -> dict[str, object]:
        components = {
            "encoder": _module_bytes(self.encoder),
            "global_rank": self.global_rank.state_bytes(),
            "router": self.router.state_bytes(),
            "experts": sum(_module_bytes(expert) for expert in self.experts),
            "relation": _module_bytes(self.relation),
            "reliability": self.reliability.state_bytes(),
            "counts": self.pairs_seen.numel() * self.pairs_seen.element_size(),
        }
        return {
            "stored_examples": 0,
            "samples_seen": int(self.global_rank.samples_seen.item()),
            "state_bytes": int(sum(components.values())),
            "state_bytes_by_component": components,
        }
