from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn


class ACClassifier(nn.Module):
    """Small feature-level action classifier for EgoExo-Fitness AC.

    Input can be a tensor [B,T,D]/[B,D] or a dict containing ``video_feat``.
    Temporal features are mean pooled before the classification head.
    """

    def __init__(
        self,
        dim_embedding: int = 512,
        num_classes: int = 12,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.dim_embedding = int(dim_embedding)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.freeze_backbone = bool(freeze_backbone)

        self.encoder = nn.Sequential(
            nn.LayerNorm(self.dim_embedding),
            nn.Linear(self.dim_embedding, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.aux_encoder = nn.Sequential(
            nn.LayerNorm(self.dim_embedding),
            nn.Linear(self.dim_embedding, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.aux_delta = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.aux_gate = nn.Parameter(torch.tensor(0.01, dtype=torch.float32))
        self.classifier = nn.Linear(self.hidden_dim, self.num_classes)
        self.last_anchor_logits = None
        self.last_aux_mask = None

        if self.freeze_backbone:
            for p in self.encoder.parameters():
                p.requires_grad = False
            for p in self.aux_encoder.parameters():
                p.requires_grad = False

    def _extract_feat(self, x) -> torch.Tensor:
        if isinstance(x, dict):
            x = x["video_feat"]
        if x.dim() == 3:
            x = x.mean(dim=1)
        elif x.dim() != 2:
            raise ValueError(f"ACClassifier expects [B,T,D] or [B,D], got {tuple(x.shape)}")
        if int(x.shape[-1]) != self.dim_embedding:
            raise ValueError(
                f"ACClassifier input dim mismatch: expected {self.dim_embedding}, got {int(x.shape[-1])}"
            )
        return x

    def forward(self, x) -> Tuple[torch.Tensor, torch.Tensor]:
        pooled = self._extract_feat(x)
        anchor_feat = self.encoder(pooled)
        feat = anchor_feat
        self.last_anchor_logits = None
        self.last_aux_mask = None
        if isinstance(x, dict) and torch.is_tensor(x.get("aux_feat", None)):
            aux_pooled = self._extract_feat(x["aux_feat"])
            aux_feat = self.aux_encoder(aux_pooled)
            aux_mask = x.get("aux_mask", None)
            if torch.is_tensor(aux_mask):
                aux_mask = aux_mask.to(device=anchor_feat.device, dtype=anchor_feat.dtype).view(-1, 1)
            else:
                aux_mask = torch.ones((anchor_feat.size(0), 1), device=anchor_feat.device, dtype=anchor_feat.dtype)
            delta = self.aux_delta(torch.cat([anchor_feat, aux_feat], dim=-1))
            gate = self.aux_gate.to(device=anchor_feat.device, dtype=anchor_feat.dtype)
            feat = anchor_feat + aux_mask * gate * delta
            self.last_aux_mask = aux_mask.detach()
            self.last_anchor_logits = self.classifier(anchor_feat)
        logits = self.classifier(feat)
        return logits, feat


# Backward-compatible names used by copied benchmark code/tests.
ACModel = ACClassifier
GEVModel = ACClassifier
