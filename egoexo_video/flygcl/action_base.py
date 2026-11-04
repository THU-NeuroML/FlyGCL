"""Replay-free action anticipation components used by FlyGCL."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .core import ClassViewPrototypeBank, OnlineRidgeClassifier


class SemanticTemporalDescriptor(nn.Module):
    """Preserve CLIP semantics and append a fixed temporal summary."""

    retains_examples = False

    def __init__(self, input_dim: int, temporal_dim: int = 256, seed: int = 42):
        super().__init__()
        self.input_dim = int(input_dim)
        self.temporal_dim = int(temporal_dim)
        generator = torch.Generator().manual_seed(int(seed))
        projection = torch.randn(
            3 * self.input_dim, self.temporal_dim, generator=generator
        ) / float(3 * self.input_dim) ** 0.5
        self.register_buffer("projection", projection)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        if feature.ndim != 3:
            raise ValueError(f"expected [B,T,D], got {tuple(feature.shape)}")
        if feature.shape[-1] != self.input_dim:
            raise ValueError(
                f"expected feature dimension {self.input_dim}, got {feature.shape[-1]}"
            )
        mean = feature.mean(dim=1)
        std = feature.std(dim=1, unbiased=False)
        if feature.shape[1] > 1:
            motion = feature.diff(dim=1).mean(dim=1)
            displacement = feature[:, -1] - feature[:, 0]
        else:
            motion = torch.zeros_like(mean)
            displacement = torch.zeros_like(mean)
        semantic = F.normalize(mean, dim=-1)
        temporal_source = torch.cat(
            tuple(F.normalize(value, dim=-1) for value in (std, motion, displacement)),
            dim=-1,
        )
        temporal = F.normalize(temporal_source @ self.projection, dim=-1)
        return F.normalize(torch.cat((semantic, temporal), dim=-1), dim=-1)

    def state_bytes(self) -> int:
        return self.projection.numel() * self.projection.element_size()


@dataclass(frozen=True)
class RoutingDecision:
    indices: torch.Tensor
    weights: torch.Tensor
    entropy: torch.Tensor
    fallback: torch.Tensor
    margin: torch.Tensor


class CalibratedSoftRouter(nn.Module):
    """Analytic task-free router used by FlyGCL."""

    retains_examples = False

    def __init__(
        self,
        input_dim: int,
        expansion_dim: int,
        routes: int,
        ridge: float = 1.0,
        score_scale: float = 8.0,
        temperature: float = 1.0,
        entropy_threshold: float = 0.85,
        seed: int = 42,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0 <= entropy_threshold < 1:
            raise ValueError("entropy_threshold must be in [0, 1)")
        self.routes = int(routes)
        self.score_scale = float(score_scale)
        self.temperature = float(temperature)
        self.entropy_threshold = float(entropy_threshold)
        self.classifier = OnlineRidgeClassifier(
            input_dim, expansion_dim, routes, ridge=ridge, seed=seed
        )

    @property
    def samples_seen(self) -> torch.Tensor:
        return self.classifier.samples_seen

    @torch.no_grad()
    def collect(self, x: torch.Tensor, labels: torch.Tensor) -> None:
        targets = F.one_hot(
            labels.to(device=x.device, dtype=torch.long), num_classes=self.routes
        ).to(x.dtype)
        self.classifier.collect(x, targets)

    @torch.no_grad()
    def solve(self) -> None:
        self.classifier.solve()

    def decide(self, x: torch.Tensor, active_experts: int) -> RoutingDecision:
        if not 1 <= active_experts <= self.routes:
            raise ValueError(
                f"active_experts must be in [1, {self.routes}], got {active_experts}"
            )
        scores = self.classifier(x)[:, :active_experts]
        probabilities = torch.softmax(
            scores * self.score_scale / self.temperature, dim=1
        )
        width = min(2, active_experts)
        selected, indices = probabilities.topk(width, dim=1)
        weights = selected / selected.sum(dim=1, keepdim=True).clamp_min(1e-12)
        if active_experts == 1:
            entropy = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
            fallback = torch.zeros_like(entropy)
            margin = torch.ones_like(entropy)
        else:
            entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(
                dim=1
            ) / math.log(active_experts)
            fallback = (
                (entropy - self.entropy_threshold)
                / (1.0 - self.entropy_threshold)
            ).clamp(0.0, 1.0)
            margin = selected[:, 0] - selected[:, 1]
        return RoutingDecision(indices, weights, entropy, fallback, margin)

    def state_bytes(self) -> int:
        return self.classifier.state_bytes()


class ReplayFreeExpert(nn.Module):
    """Residual adapter and view-aware heads without stored examples."""

    retains_examples = False

    def __init__(self, dimension: int, classes: int, bottleneck: int):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.LayerNorm(dimension),
            nn.Linear(dimension, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, dimension),
        )
        self.shared_head = nn.Linear(dimension, classes)
        self.view_heads = nn.ModuleList(
            [nn.Linear(dimension, classes), nn.Linear(dimension, classes)]
        )
        for head in self.view_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.adapter(x)

    def predict(
        self,
        x: torch.Tensor,
        view: torch.Tensor,
        use_view_residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        embedding = self.encode(x)
        logits = self.shared_head(embedding)
        view = view.to(device=x.device, dtype=torch.long)
        if use_view_residual is None:
            use_view_residual = torch.ones_like(view, dtype=torch.bool)
        else:
            use_view_residual = use_view_residual.to(
                device=x.device, dtype=torch.bool
            )
        for view_index, head in enumerate(self.view_heads):
            rows = use_view_residual & view.eq(view_index)
            if rows.any():
                logits = logits.index_add(
                    0, rows.nonzero(as_tuple=False).flatten(), head(embedding[rows])
                )
        return logits

    def forward(self, x: torch.Tensor, view: torch.Tensor) -> torch.Tensor:
        return self.predict(x, view)


class MultiTimescaleExpert(nn.Module):
    """Online expert plus frozen fast and slow EMA snapshots."""

    retains_examples = False

    def __init__(
        self,
        dimension: int,
        classes: int,
        bottleneck: int,
        ema_rates: tuple[float, ...] = (0.9, 0.99),
    ):
        super().__init__()
        self.online = ReplayFreeExpert(dimension, classes, bottleneck)
        self.ema_rates = tuple(float(rate) for rate in ema_rates)
        self.ema = nn.ModuleList(
            [copy.deepcopy(self.online) for _ in self.ema_rates]
        )
        for model in self.ema:
            model.requires_grad_(False)
        self.register_buffer("view_valid", torch.zeros(2, dtype=torch.bool))
        self.register_buffer("ema_initialized", torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def mark_view_valid(self, view: torch.Tensor) -> None:
        for view_index in view.detach().to(dtype=torch.long).unique().tolist():
            if 0 <= view_index < self.view_valid.numel():
                self.view_valid[view_index] = True

    def forward(self, x: torch.Tensor, view: torch.Tensor) -> torch.Tensor:
        return self.online(x, view)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.online.encode(x)

    def predictions(
        self, x: torch.Tensor, view: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        view = view.to(device=x.device, dtype=torch.long)
        valid = self.view_valid.to(device=x.device)[view]
        return (self.online.predict(x, view, valid),) + tuple(
            model.predict(x, view, valid) for model in self.ema
        )

    def predict(self, x: torch.Tensor, view: torch.Tensor) -> torch.Tensor:
        return torch.stack(self.predictions(x, view), dim=0).mean(dim=0)

    @torch.no_grad()
    def update_ema(self) -> None:
        online_parameters = dict(self.online.named_parameters())
        first_update = not bool(self.ema_initialized.item())
        for rate, model in zip(self.ema_rates, self.ema):
            for name, target in model.named_parameters():
                if first_update:
                    target.copy_(online_parameters[name])
                else:
                    target.mul_(rate).add_(online_parameters[name], alpha=1.0 - rate)
            for name, target in model.named_buffers():
                target.copy_(dict(self.online.named_buffers())[name])
        self.ema_initialized.fill_(True)

    @torch.no_grad()
    def reset_ema(self) -> None:
        state = self.online.state_dict()
        for model in self.ema:
            model.load_state_dict(state)
        self.ema_initialized.fill_(False)

    def freeze(self) -> None:
        self.requires_grad_(False)
        self.eval()

    def state_bytes(self) -> int:
        tensors = list(self.parameters()) + list(self.buffers())
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


class BaseActionModel(nn.Module):
    """Calibrated task-free and replay-free continual anticipation model."""

    def __init__(
        self,
        input_dim: int,
        classes: int,
        sessions: int,
        cfg: Mapping[str, object],
        seed: int,
        setting: str,
    ):
        super().__init__()
        if setting not in {"ego_exo", "ego_only"}:
            raise ValueError(f"unsupported anticipation setting: {setting}")
        self.classes = int(classes)
        self.sessions = int(sessions)
        self.setting = setting
        self.cfg = dict(cfg)
        self.dimension = int(input_dim) + int(cfg.get("temporal_dim", 256))
        ridge = float(cfg.get("ridge", 1.0))
        self.descriptor = SemanticTemporalDescriptor(
            input_dim, int(cfg.get("temporal_dim", 256)), seed
        )
        self.global_classifier = OnlineRidgeClassifier(
            self.dimension,
            int(cfg.get("analytic_expansion_dim", 512)),
            classes,
            ridge,
            seed + 101,
        )
        self.router = CalibratedSoftRouter(
            self.dimension,
            int(cfg.get("router_expansion_dim", 512)),
            sessions,
            ridge,
            float(cfg.get("router_score_scale", 8.0)),
            float(cfg.get("router_temperature", 1.0)),
            float(cfg.get("entropy_threshold", 0.85)),
            seed + 211,
        )
        ema_rates = tuple(float(x) for x in cfg.get("ema_rates", (0.9, 0.99)))
        self.experts = nn.ModuleList(
            MultiTimescaleExpert(
                self.dimension,
                classes,
                int(cfg.get("bottleneck", 128)),
                ema_rates,
            )
            for _ in range(sessions)
        )
        for expert in self.experts:
            expert.online.requires_grad_(False)
        self.prototypes = ClassViewPrototypeBank(classes, self.dimension, views=2)
        self.register_buffer("class_counts", torch.zeros(classes))
        self.register_buffer("samples_seen", torch.zeros((), dtype=torch.long))
        self.register_buffer("route_decisions", torch.zeros((), dtype=torch.long))
        self.register_buffer("route_entropy_sum", torch.zeros(()))
        self.register_buffer("route_margin_sum", torch.zeros(()))
        self.register_buffer("route_fallback_sum", torch.zeros(()))
        self.register_buffer("route_top1_correct", torch.zeros((), dtype=torch.long))
        self.register_buffer("route_top2_correct", torch.zeros((), dtype=torch.long))
        self.current_task = -1
        self.active_experts = 0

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

    def _descriptor(self, batch: Mapping[str, object]) -> torch.Tensor:
        return self.descriptor(batch["feature"])  # type: ignore[index]

    def _view_allowed(self, view: torch.Tensor) -> torch.Tensor:
        return view.eq(0) if self.setting == "ego_only" else torch.ones_like(
            view, dtype=torch.bool
        )

    @staticmethod
    def _standardize_logits(logits: torch.Tensor) -> torch.Tensor:
        centered = logits - logits.mean(dim=1, keepdim=True)
        scale = centered.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
        return centered / scale

    def _prior_correction(self, descriptor: torch.Tensor) -> torch.Tensor:
        result = descriptor.new_zeros((descriptor.shape[0], self.classes))
        seen = self.class_counts.gt(0)
        if not seen.any():
            return result
        prior = self.class_counts[seen] / self.class_counts[seen].sum()
        result[:, seen] = -float(self.cfg.get("prior_tau", 0.1)) * prior.log()
        return result

    def _routed_variants(
        self,
        descriptor: torch.Tensor,
        view: torch.Tensor,
        decision: RoutingDecision,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        variants = [
            descriptor.new_zeros((descriptor.shape[0], self.classes))
            for _ in range(1 + len(self.experts[0].ema))
        ]
        for rank in range(decision.indices.shape[1]):
            routes = decision.indices[:, rank]
            for expert_index in range(self.active_experts):
                rows = routes.eq(expert_index)
                if not rows.any():
                    continue
                predictions = self.experts[expert_index].predictions(
                    descriptor[rows], view[rows]
                )
                for variant, prediction in zip(variants, predictions):
                    variant[rows] = variant[rows] + (
                        decision.weights[rows, rank, None] * prediction
                    )
        mixed = torch.stack(variants, dim=0).mean(dim=0)
        return mixed, variants

    def _components(
        self, descriptor: torch.Tensor, view: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], RoutingDecision | None]:
        raw_global = self.global_classifier(descriptor)
        raw_prototype = self.prototypes.logits(
            descriptor, view, self._view_allowed(view)
        )
        global_logits = self._standardize_logits(raw_global)
        prototype_logits = self._standardize_logits(raw_prototype)
        zeros = torch.zeros_like(global_logits)
        expert_logits = zeros
        variants = [zeros, zeros, zeros]
        decision = None
        gate = descriptor.new_zeros((descriptor.shape[0], 1))
        if self.active_experts:
            decision = self.router.decide(descriptor, self.active_experts)
            raw_expert, raw_variants = self._routed_variants(
                descriptor, view, decision
            )
            expert_logits = self._standardize_logits(raw_expert)
            variants = [self._standardize_logits(value) for value in raw_variants]
            gate = 1.0 - decision.fallback[:, None]
        prior = self._prior_correction(descriptor)
        global_weight = float(self.cfg.get("global_weight", 1.0))
        expert_weight = float(self.cfg.get("expert_weight", 0.6))
        prototype_weight = float(self.cfg.get("prototype_weight", 0.2))
        fused = (
            global_weight * global_logits
            + expert_weight * gate * expert_logits
            + prototype_weight * prototype_logits
            + prior
        )
        names = ("expert_online", "expert_fast", "expert_slow")
        components = {
            "fused": fused,
            "global_only": global_logits + prior,
            "expert_only": expert_logits + prior,
            "global_prototype": (
                global_weight * global_logits
                + prototype_weight * prototype_logits
                + prior
            ),
        }
        components.update(dict(zip(names, variants)))
        return components, decision

    def _oracle_expert_logits(
        self,
        descriptor: torch.Tensor,
        view: torch.Tensor,
        oracle_routes: torch.Tensor,
    ) -> torch.Tensor:
        mixed = torch.zeros(
            descriptor.shape[0], self.classes, device=descriptor.device
        )
        routes = oracle_routes.to(device=descriptor.device, dtype=torch.long)
        valid = routes.ge(0) & routes.lt(self.active_experts)
        for expert_index in range(self.active_experts):
            rows = valid & routes.eq(expert_index)
            if rows.any():
                mixed[rows] = self.experts[expert_index].predict(
                    descriptor[rows], view[rows]
                )
        return self._standardize_logits(mixed)

    @torch.no_grad()
    def _record_route_diagnostics(
        self,
        decision: RoutingDecision,
        oracle_routes: torch.Tensor,
    ) -> None:
        routes = oracle_routes.to(device=decision.indices.device, dtype=torch.long)
        valid = routes.ge(0) & routes.lt(self.active_experts)
        if not valid.any():
            return
        count = valid.sum()
        self.route_decisions.add_(count)
        self.route_entropy_sum.add_(decision.entropy[valid].sum())
        self.route_margin_sum.add_(decision.margin[valid].sum())
        self.route_fallback_sum.add_(decision.fallback[valid].sum())
        self.route_top1_correct.add_(
            decision.indices[valid, 0].eq(routes[valid]).sum()
        )
        self.route_top2_correct.add_(
            decision.indices[valid].eq(routes[valid, None]).any(dim=1).sum()
        )

    def forward_batch(
        self,
        batch: Mapping[str, object],
        task: int = 0,
        training: bool = True,
    ) -> torch.Tensor:
        descriptor = self._descriptor(batch)
        view = batch["view"].to(dtype=torch.long)  # type: ignore[union-attr]
        if training:
            if self.current_task < 0:
                raise RuntimeError("begin_task must be called before training")
            return self.experts[self.current_task](descriptor, view)
        return self._components(descriptor, view)[0]["fused"]

    def _asymmetric_loss(
        self, logits: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        positives = self.class_counts + labels.detach().sum(dim=0)
        observations = float(self.samples_seen.item() + labels.shape[0])
        positive_weight = ((observations - positives) / positives.clamp_min(1)).clamp(
            1.0, 50.0
        )
        positive = -positive_weight * labels * F.logsigmoid(logits)
        probability = torch.sigmoid(logits)
        gamma = float(self.cfg.get("negative_focal_gamma", 2.0))
        negative = -(1.0 - labels) * probability.pow(gamma) * F.logsigmoid(-logits)
        return (positive + negative).mean()

    def _cross_view_loss(
        self, embedding: torch.Tensor, labels: torch.Tensor, view: torch.Tensor
    ) -> torch.Tensor:
        if self.setting == "ego_only" or embedding.shape[0] < 2:
            return embedding.sum() * 0.0
        pairs = view[:, None].ne(view[None, :]) & (labels @ labels.T).gt(0)
        if not pairs.any():
            return embedding.sum() * 0.0
        similarity = F.normalize(embedding, dim=-1) @ F.normalize(
            embedding, dim=-1
        ).T
        return (1.0 - similarity[pairs]).mean()

    def task_loss(self, batch: Mapping[str, object], task: int = 0) -> torch.Tensor:
        descriptor = self._descriptor(batch)
        labels = batch["label"].to(dtype=descriptor.dtype)  # type: ignore[union-attr]
        view = batch["view"].to(dtype=torch.long)  # type: ignore[union-attr]
        if self.current_task < 0:
            raise RuntimeError("begin_task must be called before training")
        expert = self.experts[self.current_task]
        expert.mark_view_valid(view)
        logits = expert.online.predict(descriptor, view)
        loss = self._asymmetric_loss(logits, labels)
        if self.active_experts and float(self.cfg.get("distill_weight", 0.25)):
            with torch.no_grad():
                previous = self._components(descriptor, view)[0]["fused"]
            loss = loss + float(self.cfg.get("distill_weight", 0.25)) * F.mse_loss(
                logits, previous
            )
        cross_view_weight = float(self.cfg.get("cross_view_weight", 0.0))
        if cross_view_weight and self.setting == "ego_exo":
            loss = loss + cross_view_weight * self._cross_view_loss(
                expert.online.encode(descriptor), labels, view
            )
        return loss

    def distill_vector(
        self,
        batch: Mapping[str, object],
        task: int = 0,
        training: bool = True,
    ) -> torch.Tensor:
        return self.forward_batch(batch, task, training)

    @torch.no_grad()
    def update_ema(self) -> None:
        if self.current_task >= 0:
            self.experts[self.current_task].update_ema()

    @torch.no_grad()
    def update_statistics(self, batch: Mapping[str, object], task: int) -> None:
        descriptor = self._descriptor(batch)
        labels = batch["label"].to(dtype=descriptor.dtype)  # type: ignore[union-attr]
        view = batch["view"].to(dtype=torch.long)  # type: ignore[union-attr]
        self.global_classifier.collect(descriptor, labels)
        routes = torch.full(
            (descriptor.shape[0],),
            int(task),
            device=descriptor.device,
            dtype=torch.long,
        )
        self.router.collect(descriptor, routes)
        self.prototypes.collect(descriptor, labels, view)
        self.class_counts.add_(labels.sum(dim=0))
        self.samples_seen.add_(descriptor.shape[0])
        self.experts[int(task)].mark_view_valid(view)

    @torch.no_grad()
    def finish_session(self, task: int) -> None:
        self.global_classifier.solve()
        self.router.solve()
        self.experts[int(task)].freeze()
        self.active_experts = max(self.active_experts, int(task) + 1)
        self.current_task = -1

    @torch.no_grad()
    def diagnostic_batch(
        self,
        batch: Mapping[str, object],
        oracle_routes: torch.Tensor | None = None,
    ) -> dict[str, object]:
        descriptor = self._descriptor(batch)
        view = batch["view"].to(dtype=torch.long)  # type: ignore[union-attr]
        components, decision = self._components(descriptor, view)
        result: dict[str, object] = {"logits": components}
        if oracle_routes is not None and decision is not None:
            self._record_route_diagnostics(decision, oracle_routes)
            oracle_expert = self._oracle_expert_logits(
                descriptor, view, oracle_routes
            )
            global_logits = self._standardize_logits(
                self.global_classifier(descriptor)
            )
            prototype_logits = self._standardize_logits(
                self.prototypes.logits(
                    descriptor, view, self._view_allowed(view)
                )
            )
            components["oracle_route"] = (
                float(self.cfg.get("global_weight", 1.0)) * global_logits
                + float(self.cfg.get("expert_weight", 0.6)) * oracle_expert
                + float(self.cfg.get("prototype_weight", 0.2)) * prototype_logits
                + self._prior_correction(descriptor)
            )
        return result

    def diagnostics(self) -> dict[str, object]:
        decisions = int(self.route_decisions.item())
        denominator = max(decisions, 1)
        return {
            "active_experts": self.active_experts,
            "samples_seen": int(self.samples_seen.item()),
            "router_samples_seen": int(self.router.samples_seen.item()),
            "valid_views": [
                expert.view_valid.detach().cpu().tolist()
                for expert in self.experts[: self.active_experts]
            ],
            "router": {
                "decisions": decisions,
                "top1_accuracy": float(self.route_top1_correct.item()) / denominator,
                "top2_coverage": float(self.route_top2_correct.item()) / denominator,
                "mean_entropy": float(self.route_entropy_sum.item()) / denominator,
                "mean_margin": float(self.route_margin_sum.item()) / denominator,
                "mean_fallback": float(self.route_fallback_sum.item()) / denominator,
            },
        }

    def state_audit(self) -> dict[str, object]:
        diagnostic_buffers = (
            self.class_counts,
            self.samples_seen,
            self.route_decisions,
            self.route_entropy_sum,
            self.route_margin_sum,
            self.route_fallback_sum,
            self.route_top1_correct,
            self.route_top2_correct,
        )
        components = {
            "descriptor": self.descriptor.state_bytes(),
            "global_classifier": self.global_classifier.state_bytes(),
            "router": self.router.state_bytes(),
            "prototypes": self.prototypes.state_bytes(),
            "experts": sum(expert.state_bytes() for expert in self.experts),
            "model_counts": sum(
                tensor.numel() * tensor.element_size()
                for tensor in diagnostic_buffers
            ),
        }
        return {
            "stored_examples": 0,
            "samples_seen": int(self.samples_seen.item()),
            "state_bytes": int(sum(components.values())),
            "state_bytes_by_component": components,
        }
