"""Target-aware replay-free FlyGCL model for action anticipation."""

from __future__ import annotations

from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .action_reliable import ReliableActionModel


class NounStaticDescriptor(nn.Module):
    """Permutation-invariant CLIP summary for object-centric noun prediction."""

    retains_examples = False

    def __init__(self, input_dim: int, static_dim: int = 256, seed: int = 42):
        super().__init__()
        self.input_dim = int(input_dim)
        self.static_dim = int(static_dim)
        generator = torch.Generator().manual_seed(int(seed))
        projection = torch.randn(
            3 * self.input_dim, self.static_dim, generator=generator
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
        deviation = feature.std(dim=1, unbiased=False)
        maximum = feature.amax(dim=1)
        semantic = F.normalize(0.7 * mean + 0.3 * maximum, dim=-1)
        static_source = torch.cat(
            tuple(F.normalize(value, dim=-1) for value in (mean, deviation, maximum)),
            dim=-1,
        )
        static = F.normalize(static_source @ self.projection, dim=-1)
        return F.normalize(torch.cat((semantic, static), dim=-1), dim=-1)

    def state_bytes(self) -> int:
        return self.projection.numel() * self.projection.element_size()


class MultiCentroidPrototypeBank(nn.Module):
    """Fixed-capacity class/view centroids represented only by statistics."""

    retains_examples = False

    def __init__(
        self,
        classes: int,
        dimension: int,
        views: int = 2,
        prototypes_per_class: int = 3,
        spawn_similarity: float = 0.8,
    ):
        super().__init__()
        if prototypes_per_class < 1:
            raise ValueError("prototypes_per_class must be positive")
        if not -1.0 <= spawn_similarity <= 1.0:
            raise ValueError("spawn_similarity must be in [-1, 1]")
        self.views = int(views)
        self.prototypes_per_class = int(prototypes_per_class)
        self.spawn_similarity = float(spawn_similarity)
        shape = (int(classes), self.prototypes_per_class, int(dimension))
        self.register_buffer("global_sum", torch.zeros(shape))
        self.register_buffer("global_count", torch.zeros(shape[:2]))
        self.register_buffer("view_sum", torch.zeros((self.views,) + shape))
        self.register_buffer("view_count", torch.zeros((self.views,) + shape[:2]))
        self.register_buffer("samples_seen", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def _collect_row(
        self,
        sums: torch.Tensor,
        counts: torch.Tensor,
        value: torch.Tensor,
        target: torch.Tensor,
    ) -> None:
        occupied = counts.gt(0)
        centers = sums / counts.clamp_min(1)[..., None]
        similarities = torch.einsum(
            "d,gkd->gk", F.normalize(value, dim=0), F.normalize(centers, dim=-1)
        ).masked_fill(~occupied, -torch.inf)
        nearest = similarities.argmax(dim=-1)
        maximum = similarities.amax(dim=-1)
        has_occupied = occupied.any(dim=1)
        has_empty = (~occupied).any(dim=1)
        first_empty = (~occupied).to(torch.long).argmax(dim=1)
        spawn = (
            target
            & has_empty
            & (~has_occupied | maximum.lt(self.spawn_similarity))
        )
        assignment = torch.where(spawn, first_empty, nearest)
        weights = F.one_hot(
            assignment, num_classes=self.prototypes_per_class
        ).to(value.dtype) * target[:, None].to(value.dtype)
        sums.add_(weights[..., None] * value)
        counts.add_(weights)

    @torch.no_grad()
    def collect(
        self, x: torch.Tensor, labels: torch.Tensor, view: torch.Tensor
    ) -> None:
        values = x.detach().to(self.global_sum.dtype)
        targets = labels.detach().to(device=x.device).gt(0)
        views = view.detach().to(device=x.device, dtype=torch.long)
        valid_samples = targets.any(dim=1)
        valid_view = views.ge(0) & views.lt(self.views)
        view_selector = F.one_hot(
            views.clamp(0, self.views - 1), num_classes=self.views
        ).to(torch.bool)
        view_targets = (
            view_selector[:, :, None]
            & valid_view[:, None, None]
            & targets[:, None, :]
        ).reshape(values.shape[0], self.views * targets.shape[1])
        view_sums = self.view_sum.reshape(
            self.views * targets.shape[1],
            self.prototypes_per_class,
            values.shape[1],
        )
        view_counts = self.view_count.reshape(
            self.views * targets.shape[1], self.prototypes_per_class
        )
        for row in range(values.shape[0]):
            self._collect_row(
                self.global_sum, self.global_count, values[row], targets[row]
            )
            self._collect_row(
                view_sums, view_counts, values[row], view_targets[row]
            )
        self.samples_seen.add_(int(valid_samples.sum().item()))

    @staticmethod
    def _maximum_similarity(
        x: torch.Tensor, sums: torch.Tensor, counts: torch.Tensor
    ) -> torch.Tensor:
        centers = sums / counts.clamp_min(1)[..., None]
        similarities = torch.einsum(
            "bd,ckd->bck", F.normalize(x, dim=-1), F.normalize(centers, dim=-1)
        )
        similarities = similarities.masked_fill(~counts.gt(0)[None], -torch.inf)
        result = similarities.amax(dim=-1)
        return torch.where(counts.gt(0).any(dim=-1)[None], result, 0.0)

    def logits(
        self,
        x: torch.Tensor,
        view: torch.Tensor,
        allow_view: torch.Tensor,
    ) -> torch.Tensor:
        result = self._maximum_similarity(x, self.global_sum, self.global_count)
        view = view.to(device=x.device, dtype=torch.long)
        allow_view = allow_view.to(device=x.device, dtype=torch.bool)
        for view_index in range(self.views):
            rows = allow_view & view.eq(view_index)
            if rows.any():
                evidence = self._maximum_similarity(
                    x[rows], self.view_sum[view_index], self.view_count[view_index]
                )
                result = result.index_add(
                    0, rows.nonzero(as_tuple=False).flatten(), evidence
                )
        return result

    def state_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size() for tensor in self.buffers()
        )


class CausalComponentReliability(nn.Module):
    """View-specific component calibration from pre-update stream losses."""

    retains_examples = False
    component_names = ("global", "expert", "prototype")

    def __init__(
        self,
        views: int = 2,
        temperature: float = 0.5,
        min_scale: float = 0.25,
        max_scale: float = 1.5,
        min_observations: int = 32,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError("reliability temperature must be positive")
        if not 0 <= min_scale <= 1 <= max_scale:
            raise ValueError("reliability scales must bracket 1")
        if min_observations < 1:
            raise ValueError("min_observations must be positive")
        self.temperature = float(temperature)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.min_observations = int(min_observations)
        self.register_buffer("loss_sum", torch.zeros(views, len(self.component_names)))
        self.register_buffer("observations", torch.zeros(views, dtype=torch.long))

    @torch.no_grad()
    def collect(
        self,
        logits: Mapping[str, torch.Tensor],
        labels: torch.Tensor,
        view: torch.Tensor,
    ) -> None:
        missing = set(self.component_names) - set(logits)
        if missing:
            raise ValueError(f"missing reliability components: {sorted(missing)}")
        labels = labels.to(dtype=next(iter(logits.values())).dtype)
        losses = torch.stack(
            [
                F.binary_cross_entropy_with_logits(
                    logits[name], labels, reduction="none"
                ).mean(dim=1)
                for name in self.component_names
            ],
            dim=1,
        )
        view = view.to(device=losses.device, dtype=torch.long)
        for view_index in range(self.loss_sum.shape[0]):
            rows = view.eq(view_index)
            if rows.any():
                self.loss_sum[view_index].add_(losses[rows].sum(dim=0))
                self.observations[view_index].add_(rows.sum())

    def scales(self, view: torch.Tensor) -> dict[str, torch.Tensor]:
        view = view.to(device=self.loss_sum.device, dtype=torch.long)
        counts = self.observations[view]
        means = self.loss_sum[view] / counts.clamp_min(1)[:, None]
        ready = counts.ge(self.min_observations)
        result = {}
        for index, name in enumerate(self.component_names[1:], start=1):
            log_scale = ((means[:, 0] - means[:, index]) / self.temperature).clamp(
                -10.0, 10.0
            )
            scale = log_scale.exp().clamp(self.min_scale, self.max_scale)
            result[name] = torch.where(ready, scale, torch.ones_like(scale))
        return result

    def state_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size() for tensor in self.buffers()
        )


class FlyGCLActionModel(ReliableActionModel):
    """Verb path with replay-free noun specialization."""

    def __init__(
        self,
        input_dim: int,
        classes: int,
        sessions: int,
        cfg: Mapping[str, object],
        seed: int,
        setting: str,
        target: str,
    ):
        if target not in {"verb", "noun"}:
            raise ValueError(f"unsupported action target: {target}")
        super().__init__(input_dim, classes, sessions, cfg, seed, setting)
        self.target = target
        if target == "noun":
            self.descriptor = NounStaticDescriptor(
                input_dim, int(cfg.get("temporal_dim", 256)), seed
            )
            self.prototypes = MultiCentroidPrototypeBank(
                classes,
                self.dimension,
                views=2,
                prototypes_per_class=int(cfg.get("noun_prototypes_per_class", 3)),
                spawn_similarity=float(cfg.get("noun_prototype_spawn_similarity", 0.8)),
            )
        self.reliability = CausalComponentReliability(
            views=2,
            temperature=float(cfg.get("reliability_temperature", 0.5)),
            min_scale=float(cfg.get("reliability_min_scale", 0.25)),
            max_scale=float(cfg.get("reliability_max_scale", 1.5)),
            min_observations=int(cfg.get("reliability_min_observations", 32)),
        )

    def _components(self, descriptor, view):
        if self.target == "verb":
            return super()._components(descriptor, view)
        raw_global = self.global_classifier(descriptor)
        raw_prototype = self.prototypes.logits(
            descriptor, view, self._view_allowed(view)
        )
        global_logits = self._standardize_logits(raw_global)
        prototype_logits = self._standardize_logits(raw_prototype)
        zeros = torch.zeros_like(global_logits)
        variants = [zeros, zeros, zeros]
        expert_logits = zeros
        decision = None
        expert_gate = descriptor.new_zeros((descriptor.shape[0], 1))
        maturity = self._auxiliary_maturity()
        if self.active_experts:
            decision = self.router.decide(descriptor, self.active_experts)
            variants = self._routed_reliable_variants(descriptor, view, decision)
            expert_logits = variants[1]
            expert_gate = maturity * (1.0 - decision.fallback[:, None])
        scales = self.reliability.scales(view)
        prior = self._prior_correction(descriptor)
        global_weight = float(self.cfg.get("global_weight", 1.0))
        expert_weight = float(self.cfg.get("expert_weight", 0.6))
        prototype_weight = float(self.cfg.get("prototype_weight", 0.2))
        fused = (
            global_weight * global_logits
            + expert_weight
            * expert_gate
            * scales["expert"][:, None]
            * expert_logits
            + maturity
            * prototype_weight
            * scales["prototype"][:, None]
            * prototype_logits
            + prior
        )
        return {
            "fused": fused,
            "global_only": global_logits + prior,
            "expert_only": expert_logits + prior,
            "global_prototype": (
                global_weight * global_logits
                + maturity
                * prototype_weight
                * scales["prototype"][:, None]
                * prototype_logits
                + prior
            ),
            "expert_online": variants[0],
            "expert_fast": variants[1],
            "expert_slow": variants[2],
        }, decision

    @torch.no_grad()
    def update_statistics(self, batch: Mapping[str, object], task: int) -> None:
        if self.target == "noun" and self.active_experts:
            descriptor = self._descriptor(batch)
            labels = batch["label"].to(dtype=descriptor.dtype)  # type: ignore[union-attr]
            view = batch["view"].to(dtype=torch.long)  # type: ignore[union-attr]
            decision = self.router.decide(descriptor, self.active_experts)
            variants = self._routed_reliable_variants(descriptor, view, decision)
            prior = self._prior_correction(descriptor)
            self.reliability.collect(
                {
                    "global": self._standardize_logits(
                        self.global_classifier(descriptor)
                    )
                    + prior,
                    "expert": variants[1] + prior,
                    "prototype": self._standardize_logits(
                        self.prototypes.logits(
                            descriptor, view, self._view_allowed(view)
                        )
                    )
                    + prior,
                },
                labels,
                view,
            )
        super().update_statistics(batch, task)

    def diagnostics(self) -> dict[str, object]:
        result = super().diagnostics()
        result["target"] = self.target
        result["reliability_observations"] = (
            self.reliability.observations.detach().cpu().tolist()
        )
        return result

    @torch.no_grad()
    def diagnostic_batch(
        self,
        batch: Mapping[str, object],
        oracle_routes: torch.Tensor | None = None,
    ) -> dict[str, object]:
        if self.target == "verb":
            return super().diagnostic_batch(batch, oracle_routes)
        descriptor = self._descriptor(batch)
        view = batch["view"].to(dtype=torch.long)  # type: ignore[union-attr]
        components, decision = self._components(descriptor, view)
        result: dict[str, object] = {"logits": components}
        if oracle_routes is None or decision is None:
            return result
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
        maturity = self._auxiliary_maturity()
        view_reliability = self._oracle_view_reliability(oracle_routes, view)
        scales = self.reliability.scales(view)
        components["oracle_route"] = (
            float(self.cfg.get("global_weight", 1.0)) * global_logits
            + maturity
            * float(self.cfg.get("expert_weight", 0.6))
            * scales["expert"][:, None]
            * view_reliability[:, None]
            * oracle_expert
            + maturity
            * float(self.cfg.get("prototype_weight", 0.2))
            * scales["prototype"][:, None]
            * prototype_logits
            + self._prior_correction(descriptor)
        )
        return result

    def state_audit(self) -> dict[str, object]:
        result = super().state_audit()
        components = result["state_bytes_by_component"]
        reliability_bytes = self.reliability.state_bytes()
        components["reliability"] = reliability_bytes
        result["state_bytes"] = int(result["state_bytes"] + reliability_bytes)
        return result

