"""Replay-free analytic components used by FlyGCL."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F


class FixedTemporalDescriptor(nn.Module):
    """Summarize a frozen feature sequence with a fixed seeded projection."""

    def __init__(self, input_dim: int, output_dim: int = 512, seed: int = 42):
        super().__init__()
        generator = torch.Generator().manual_seed(int(seed))
        projection = torch.randn(input_dim * 4, output_dim, generator=generator)
        projection = projection / float(input_dim * 4) ** 0.5
        self.register_buffer("projection", projection)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        if feature.ndim != 3:
            raise ValueError(f"expected [B,T,D], got {tuple(feature.shape)}")
        mean = feature.mean(1)
        std = feature.std(1, unbiased=False)
        if feature.shape[1] > 1:
            motion = feature.diff(dim=1).abs().mean(1)
            displacement = feature[:, -1] - feature[:, 0]
        else:
            motion = torch.zeros_like(mean)
            displacement = torch.zeros_like(mean)
        parts = [
            F.normalize(value, dim=-1)
            for value in (mean, std, motion, displacement)
        ]
        return F.normalize(torch.cat(parts, dim=-1) @ self.projection, dim=-1)

    def state_bytes(self) -> int:
        return self.projection.numel() * self.projection.element_size()


def _buffer_bytes(module: nn.Module) -> int:
    return sum(buffer.numel() * buffer.element_size() for buffer in module.buffers())


class OnlineRidgeClassifier(nn.Module):
    """Cumulative ridge classifier represented only by sufficient statistics."""

    retains_examples = False

    def __init__(
        self,
        input_dim: int,
        expansion_dim: int,
        classes: int,
        ridge: float = 1.0,
        seed: int = 42,
    ):
        super().__init__()
        generator = torch.Generator().manual_seed(int(seed))
        projection = torch.randn(input_dim, expansion_dim, generator=generator)
        self.register_buffer("projection", projection / input_dim**0.5)
        self.register_buffer("gram", torch.zeros(expansion_dim, expansion_dim))
        self.register_buffer("cross", torch.zeros(expansion_dim, classes))
        self.register_buffer("weights", torch.zeros(expansion_dim, classes))
        self.register_buffer("samples_seen", torch.zeros((), dtype=torch.long))
        self.ridge = float(ridge)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x @ self.projection)

    @torch.no_grad()
    def collect(self, x: torch.Tensor, labels: torch.Tensor) -> None:
        phi = self.features(x.detach()).to(self.gram.dtype)
        targets = labels.detach().to(device=phi.device, dtype=phi.dtype)
        self.gram.add_(phi.T @ phi)
        self.cross.add_(phi.T @ targets)
        self.samples_seen.add_(x.shape[0])

    @torch.no_grad()
    def solve(self) -> None:
        eye = torch.eye(
            self.gram.shape[0], device=self.gram.device, dtype=self.gram.dtype
        )
        self.weights.copy_(
            torch.linalg.solve(self.gram + self.ridge * eye, self.cross)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x) @ self.weights

    def state_bytes(self) -> int:
        return _buffer_bytes(self)


class ClassViewPrototypeBank(nn.Module):
    """Fixed-size class and view sufficient statistics for cosine evidence."""

    retains_examples = False

    def __init__(self, classes: int, dimension: int, views: int = 2):
        super().__init__()
        self.views = int(views)
        self.register_buffer("global_sum", torch.zeros(classes, dimension))
        self.register_buffer("global_sq_sum", torch.zeros(classes, dimension))
        self.register_buffer("global_count", torch.zeros(classes))
        self.register_buffer("view_sum", torch.zeros(views, classes, dimension))
        self.register_buffer(
            "view_sq_sum", torch.zeros(views, classes, dimension)
        )
        self.register_buffer("view_count", torch.zeros(views, classes))
        self.register_buffer("samples_seen", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def collect(
        self, x: torch.Tensor, labels: torch.Tensor, view: torch.Tensor
    ) -> None:
        labels = labels.detach().to(device=x.device, dtype=x.dtype)
        valid = labels.gt(0).any(dim=1)
        if not valid.any():
            return
        values = x.detach()[valid]
        targets = labels[valid]
        views = view.detach().to(device=x.device, dtype=torch.long)[valid]
        self.global_sum.add_(targets.T @ values)
        self.global_sq_sum.add_(targets.T @ values.square())
        self.global_count.add_(targets.sum(dim=0))
        for view_index in range(self.views):
            mask = views.eq(view_index)
            if mask.any():
                view_targets = targets[mask]
                view_values = values[mask]
                self.view_sum[view_index].add_(view_targets.T @ view_values)
                self.view_sq_sum[view_index].add_(
                    view_targets.T @ view_values.square()
                )
                self.view_count[view_index].add_(view_targets.sum(dim=0))
        self.samples_seen.add_(int(valid.sum().item()))

    def logits(
        self,
        x: torch.Tensor,
        view: torch.Tensor,
        allow_view: torch.Tensor,
    ) -> torch.Tensor:
        normalized_x = F.normalize(x, dim=-1)
        global_proto = self.global_sum / self.global_count.clamp_min(1)[:, None]
        global_logits = normalized_x @ F.normalize(global_proto, dim=-1).T
        global_logits = global_logits * self.global_count.gt(0).to(x.dtype)
        result = global_logits
        view = view.to(device=x.device, dtype=torch.long)
        allow_view = allow_view.to(device=x.device, dtype=torch.bool)
        for view_index in range(self.views):
            rows = allow_view & view.eq(view_index)
            if not rows.any():
                continue
            counts = self.view_count[view_index]
            prototype = self.view_sum[view_index] / counts.clamp_min(1)[:, None]
            evidence = normalized_x[rows] @ F.normalize(prototype, dim=-1).T
            evidence = evidence * counts.gt(0).to(x.dtype)
            result = result.index_add(0, rows.nonzero(as_tuple=False).flatten(), evidence)
        return result

    def state_bytes(self) -> int:
        return _buffer_bytes(self)
