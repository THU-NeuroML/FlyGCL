from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F


class DualPrompt(nn.Module):
    """Feature-level DualPrompt for pre-extracted video features.

    The original DualPrompt inserts G/E prompts into ViT token streams. This
    version keeps the same rehearsal-free idea, but maps prompts to residuals
    added to feature tensors shaped [B,T,D] or [B,D].
    """

    def __init__(
        self,
        *,
        num_tasks: int,
        embed_dim: int,
        num_frames: Optional[int] = None,
        g_prompt_len: int = 5,
        e_prompt_len: int = 5,
        top_k: int = 1,
        init_std: float = 0.02,
        alpha_g: float = 1.0,
        alpha_e: float = 1.0,
        use_task_id_train: bool = True,
        use_task_id_eval: bool = False,
        key_loss_weight: float = 0.0,
        learnable_alpha: bool = False,
    ) -> None:
        super().__init__()
        self.num_tasks = int(num_tasks)
        self.embed_dim = int(embed_dim)
        self.num_frames = None if num_frames is None else int(num_frames)
        self.g_prompt_len = int(g_prompt_len)
        self.e_prompt_len = int(e_prompt_len)
        self.top_k = int(top_k)
        self.use_task_id_train = bool(use_task_id_train)
        self.use_task_id_eval = bool(use_task_id_eval)
        self.key_loss_weight = float(key_loss_weight)
        self.current_task = 0
        self.last_aux_loss: Optional[torch.Tensor] = None
        self.last_selected_tasks: Optional[torch.Tensor] = None

        if self.num_tasks <= 0:
            raise ValueError(f"num_tasks must be > 0, got {self.num_tasks}")
        if self.g_prompt_len <= 0 or self.e_prompt_len <= 0:
            raise ValueError("g_prompt_len and e_prompt_len must be > 0")
        if self.top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {self.top_k}")

        self.g_prompts = nn.Parameter(torch.empty(self.g_prompt_len, self.embed_dim))
        self.e_prompts = nn.Parameter(torch.empty(self.num_tasks, self.e_prompt_len, self.embed_dim))
        self.e_keys = nn.Parameter(torch.empty(self.num_tasks, self.embed_dim))
        nn.init.trunc_normal_(self.g_prompts, std=float(init_std))
        nn.init.trunc_normal_(self.e_prompts, std=float(init_std))
        nn.init.trunc_normal_(self.e_keys, std=float(init_std))

        if learnable_alpha:
            self.alpha_g = nn.Parameter(torch.tensor(float(alpha_g), dtype=torch.float32))
            self.alpha_e = nn.Parameter(torch.tensor(float(alpha_e), dtype=torch.float32))
        else:
            self.register_buffer("alpha_g", torch.tensor(float(alpha_g), dtype=torch.float32))
            self.register_buffer("alpha_e", torch.tensor(float(alpha_e), dtype=torch.float32))

    def set_current_task(self, task_id: int) -> None:
        self.current_task = int(max(0, min(int(task_id), self.num_tasks - 1)))

    def init_new_expert(self, task_id: int) -> None:
        tid = int(task_id)
        if tid <= 0 or tid >= self.num_tasks:
            return
        with torch.no_grad():
            self.e_prompts[tid].copy_(self.e_prompts[:tid].mean(dim=0))
            self.e_keys[tid].copy_(self.e_keys[:tid].mean(dim=0))

    def _query(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            return x.mean(dim=1)
        if x.dim() == 2:
            return x
        raise ValueError(f"DualPrompt expects [B,T,D] or [B,D], got {tuple(x.shape)}")

    def _select_experts(self, q: torch.Tensor, task_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B = int(q.shape[0])
        use_task_id = (self.training and self.use_task_id_train) or ((not self.training) and self.use_task_id_eval)
        if use_task_id:
            if task_ids is None:
                idx = torch.full((B, 1), int(self.current_task), device=q.device, dtype=torch.long)
            else:
                idx = task_ids.to(device=q.device, dtype=torch.long).view(B, 1)
            idx = idx.clamp_(0, self.num_tasks - 1)
            weights = torch.ones((B, 1), device=q.device, dtype=q.dtype)
            return idx, weights

        qn = F.normalize(q, p=2, dim=-1)
        kn = F.normalize(self.e_keys, p=2, dim=-1)
        sim = qn @ kn.t()
        k = int(min(self.top_k, self.num_tasks))
        vals, idx = torch.topk(sim, k=k, dim=1, largest=True, sorted=True)
        weights = torch.softmax(vals, dim=1) if k > 1 else torch.ones_like(vals)
        return idx, weights

    def forward(self, x: torch.Tensor, *, task_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        if int(x.shape[-1]) != self.embed_dim:
            raise ValueError(f"DualPrompt embed_dim mismatch: expected {self.embed_dim}, got {int(x.shape[-1])}")
        q = self._query(x)
        idx, weights = self._select_experts(q, task_ids=task_ids)
        self.last_selected_tasks = idx.detach()

        g_res = self.g_prompts.mean(dim=0).to(dtype=x.dtype)
        e_pool = self.e_prompts.mean(dim=1).to(dtype=x.dtype)
        e_sel = e_pool[idx]  # [B,K,D]
        e_res = (e_sel * weights.to(dtype=x.dtype).unsqueeze(-1)).sum(dim=1)

        if self.key_loss_weight > 0.0:
            qn = F.normalize(q, p=2, dim=-1)
            kn = F.normalize(self.e_keys, p=2, dim=-1)
            primary = idx[:, 0]
            self.last_aux_loss = (1.0 - (qn * kn[primary]).sum(dim=-1)).mean() * float(self.key_loss_weight)
        else:
            self.last_aux_loss = torch.zeros((), device=x.device, dtype=x.dtype)

        if x.dim() == 3:
            return x + self.alpha_g.to(dtype=x.dtype) * g_res.view(1, 1, -1) + self.alpha_e.to(dtype=x.dtype) * e_res.unsqueeze(1)
        return x + self.alpha_g.to(dtype=x.dtype) * g_res.view(1, -1) + self.alpha_e.to(dtype=x.dtype) * e_res


class DualPromptWrapper(nn.Module):
    """Wrap a benchmark model and prompt only its feature input."""

    def __init__(self, base_model: nn.Module, prompt_module: DualPrompt, feature_keys: Sequence[str] = ("video_feat",)) -> None:
        super().__init__()
        self.base_model = base_model
        self.prompt_module = prompt_module
        self.feature_keys = tuple(feature_keys)

    def _prompt_dict(self, x: dict) -> dict:
        data = {k: v for k, v in x.items()}
        for key in self.feature_keys:
            feat = data.get(key, None)
            if torch.is_tensor(feat):
                data[key] = self.prompt_module(feat)
        return data

    def forward(self, x, *args, **kwargs):
        if isinstance(x, dict):
            return self.base_model(self._prompt_dict(x), *args, **kwargs)
        if torch.is_tensor(x):
            return self.base_model(self.prompt_module(x), *args, **kwargs)
        return self.base_model(x, *args, **kwargs)
