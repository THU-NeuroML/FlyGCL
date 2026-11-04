"""Reliability-gated action anticipation model used by FlyGCL."""

from __future__ import annotations

from typing import Mapping

import torch

from .action_base import BaseActionModel, RoutingDecision


class ReliableActionModel(BaseActionModel):
    """Maturity-aware auxiliary fusion with fast and slow EMA experts."""

    def __init__(
        self,
        input_dim: int,
        classes: int,
        sessions: int,
        cfg: Mapping[str, object],
        seed: int,
        setting: str,
    ):
        super().__init__(input_dim, classes, sessions, cfg, seed, setting)
        self.maturity_start_experts = int(cfg.get("maturity_start_experts", 3))
        self.maturity_full_experts = int(cfg.get("maturity_full_experts", 6))
        if not 0 <= self.maturity_start_experts < self.maturity_full_experts:
            raise ValueError(
                "maturity thresholds must satisfy 0 <= start < full"
            )
        if self.maturity_full_experts > self.sessions:
            raise ValueError("maturity_full_experts cannot exceed sessions")
        self.untrained_view_weight = float(cfg.get("untrained_view_weight", 0.75))
        if not 0.0 <= self.untrained_view_weight <= 1.0:
            raise ValueError("untrained_view_weight must be in [0, 1]")
        if len(self.experts[0].ema) != 2:
            raise ValueError("FlyGCL requires fast and slow EMA experts")

    def _auxiliary_maturity(self) -> float:
        progress = (
            self.active_experts - self.maturity_start_experts
        ) / (self.maturity_full_experts - self.maturity_start_experts)
        return max(0.0, min(1.0, float(progress)))

    def _routed_reliable_variants(
        self,
        descriptor: torch.Tensor,
        view: torch.Tensor,
        decision: RoutingDecision,
    ) -> list[torch.Tensor]:
        variants = [
            descriptor.new_zeros((descriptor.shape[0], self.classes))
            for _ in range(1 + len(self.experts[0].ema))
        ]
        view = view.to(device=decision.weights.device, dtype=torch.long)
        for rank in range(decision.indices.shape[1]):
            routes = decision.indices[:, rank]
            for expert_index in range(self.active_experts):
                rows = routes.eq(expert_index)
                if not rows.any():
                    continue
                valid = self.experts[expert_index].view_valid.to(view.device)[
                    view[rows]
                ]
                scale = torch.where(
                    valid,
                    torch.ones_like(valid, dtype=decision.weights.dtype),
                    torch.full_like(
                        valid,
                        self.untrained_view_weight,
                        dtype=decision.weights.dtype,
                    ),
                )
                predictions = self.experts[expert_index].predictions(
                    descriptor[rows], view[rows]
                )
                contribution = decision.weights[rows, rank] * scale
                for variant, prediction in zip(variants, predictions):
                    variant[rows] = variant[rows] + contribution[:, None] * (
                        self._standardize_logits(prediction)
                    )
        return variants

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
        expert_gate = descriptor.new_zeros((descriptor.shape[0], 1))
        maturity = self._auxiliary_maturity()
        if self.active_experts:
            decision = self.router.decide(descriptor, self.active_experts)
            variants = self._routed_reliable_variants(descriptor, view, decision)
            expert_logits = variants[1]
            expert_gate = (
                maturity
                * (1.0 - decision.fallback[:, None])
            )
        prior = self._prior_correction(descriptor)
        global_weight = float(self.cfg.get("global_weight", 1.0))
        expert_weight = float(self.cfg.get("expert_weight", 0.6))
        prototype_weight = float(self.cfg.get("prototype_weight", 0.2))
        fused = (
            global_weight * global_logits
            + expert_weight * expert_gate * expert_logits
            + maturity * prototype_weight * prototype_logits
            + prior
        )
        components = {
            "fused": fused,
            "global_only": global_logits + prior,
            "expert_only": expert_logits + prior,
            "global_prototype": (
                global_weight * global_logits
                + maturity * prototype_weight * prototype_logits
                + prior
            ),
            "expert_online": variants[0],
            "expert_fast": variants[1],
            "expert_slow": variants[2],
        }
        return components, decision

    def _oracle_expert_logits(
        self,
        descriptor: torch.Tensor,
        view: torch.Tensor,
        oracle_routes: torch.Tensor,
    ) -> torch.Tensor:
        mixed = descriptor.new_zeros((descriptor.shape[0], self.classes))
        routes = oracle_routes.to(device=descriptor.device, dtype=torch.long)
        valid = routes.ge(0) & routes.lt(self.active_experts)
        for expert_index in range(self.active_experts):
            rows = valid & routes.eq(expert_index)
            if rows.any():
                mixed[rows] = self.experts[expert_index].predictions(
                    descriptor[rows], view[rows]
                )[1]
        return self._standardize_logits(mixed)

    def _oracle_view_reliability(
        self, oracle_routes: torch.Tensor, view: torch.Tensor
    ) -> torch.Tensor:
        routes = oracle_routes.to(device=view.device, dtype=torch.long)
        reliability = torch.full(
            (view.shape[0],),
            self.untrained_view_weight,
            device=view.device,
            dtype=self.class_counts.dtype,
        )
        for expert_index in range(self.active_experts):
            rows = routes.eq(expert_index)
            if rows.any():
                valid = self.experts[expert_index].view_valid.to(view.device)[
                    view[rows]
                ]
                reliability[rows] = torch.where(
                    valid,
                    torch.ones_like(valid, dtype=reliability.dtype),
                    reliability[rows],
                )
        return reliability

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
        components["oracle_route"] = (
            float(self.cfg.get("global_weight", 1.0)) * global_logits
            + maturity
            * float(self.cfg.get("expert_weight", 0.6))
            * view_reliability[:, None]
            * oracle_expert
            + maturity
            * float(self.cfg.get("prototype_weight", 0.2))
            * prototype_logits
            + self._prior_correction(descriptor)
        )
        return result
