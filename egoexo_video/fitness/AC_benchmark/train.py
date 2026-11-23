from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from dataset import get_metrics


writer = None
criterion = torch.nn.CrossEntropyLoss()
models: Dict[str, torch.nn.Module] = {}
args = None

continual_algo = None
ppcl_enabled = False
ppcl_mode = "none"
ppcl_adapter_bank = None
ppcl_router = None
ppcl_topL = 2
ppcl_gamma = 15.0
ppcl_router_M = 1
ppcl_router_type = "subspace"
ppcl_adapter_optimizer = None
ppcl_router_fallback = False
ppcl_router_conf_threshold = 0.0

l2p_enabled = False
l2p_mode = "none"
l2p_pool = None
l2p_topk = 2
l2p_router_M = 1
l2p_sim_lambda = 0.5
l2p_optimizer = None
l2p_force_task_id_train = False
l2p_current_task = 0

ac_flyprompt_module = None
ac_class_to_task_id = None
ac_class_to_prompt_idx = None
ac_prototypes = None
ac_prototype_counts = None


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * int(n)
        self.count += int(n)
        self.avg = self.sum / max(self.count, 1)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _batch_to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _extract_x_y(batch: dict) -> Tuple[torch.Tensor, torch.Tensor]:
    return batch["video_feat"], batch["label"].long()


def _get_nested_attr(obj, name: str):
    cur = obj
    for _ in range(4):
        if cur is None:
            return None
        if hasattr(cur, name):
            return getattr(cur, name)
        cur = getattr(cur, "base_model", None)
    return None


def _l2p_apply(x: torch.Tensor, *, training: bool):
    global l2p_enabled, l2p_mode, l2p_pool, l2p_router_M, l2p_force_task_id_train, l2p_current_task
    if not l2p_enabled or l2p_mode == "none" or l2p_pool is None:
        return x, torch.zeros((), device=x.device, dtype=x.dtype)
    from task_router import extract_r
    from l2p import L2PSelection

    r = extract_r(x, M=int(l2p_router_M))
    match = l2p_pool.cosine_match(r)
    if training and bool(l2p_force_task_id_train):
        idx_val = int(max(0, min(int(l2p_current_task), int(l2p_pool.pool_size) - 1)))
        idx = torch.full((x.size(0), 1), idx_val, dtype=torch.long, device=x.device)
        sel = L2PSelection(indices=idx, match=match.gather(1, idx))
        if hasattr(l2p_pool, "counter"):
            l2p_pool.counter += torch.bincount(idx.reshape(-1), minlength=l2p_pool.pool_size).to(l2p_pool.counter.device)
    else:
        sel = l2p_pool.select_topk(match, training=training)
    return l2p_pool.apply_adapters(x, sel), sel.match.mean()


def _ppcl_apply_train(x: torch.Tensor) -> torch.Tensor:
    if not ppcl_enabled or ppcl_mode != "train" or ppcl_adapter_bank is None:
        return x
    return ppcl_adapter_bank.forward_train(x)


def _ppcl_apply_infer(x: torch.Tensor) -> torch.Tensor:
    global ppcl_enabled, ppcl_mode, ppcl_adapter_bank, ppcl_router, ppcl_topL, ppcl_gamma, ppcl_router_M
    global ppcl_router_fallback, ppcl_router_conf_threshold
    if not ppcl_enabled or ppcl_mode != "infer" or ppcl_adapter_bank is None or ppcl_router is None:
        return x
    if ppcl_router.num_tasks() <= 0 or ppcl_adapter_bank.num_tasks() <= 0:
        return x
    from adapters import MixtureSpec
    from task_router import extract_r

    device = x.device
    r = extract_r(x, M=int(ppcl_router_M))
    if hasattr(ppcl_router, "augmented_residual_scores"):
        e, tids = ppcl_router.augmented_residual_scores(r, device=device)
    else:
        e, tids = ppcl_router.residuals(r, device=device, normalize=True)
    p = torch.softmax(-float(ppcl_gamma) * e, dim=1)
    L = int(min(int(ppcl_topL), int(p.shape[1])))
    vals, idx = torch.topk(p, k=L, dim=1)
    tid_tensor = torch.tensor(tids, device=device, dtype=torch.long)
    task_ids = tid_tensor[idx]
    weights = vals / vals.sum(dim=1, keepdim=True).clamp(min=1e-12)
    adapted = ppcl_adapter_bank.forward_mixture(x, MixtureSpec(task_ids=task_ids, weights=weights))
    if bool(ppcl_router_fallback) and float(ppcl_router_conf_threshold) > 0.0:
        conf = vals[:, :1].clamp(min=0.0, max=1.0)
        keep_identity = (conf < float(ppcl_router_conf_threshold)).view(-1, 1, 1)
        adapted = torch.where(keep_identity, x, adapted)
    return adapted


def _task_masked_accuracy(logits: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels).astype(np.int64)
    if labels.size == 0:
        return float("nan")
    allowed = sorted({int(x) for x in labels.tolist()})
    masked = np.full_like(logits, -1.0e9, dtype=np.float32)
    masked[:, allowed] = logits[:, allowed]
    return float((masked.argmax(axis=1) == labels).mean())


def _per_class_accuracy(logits: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    pred = logits.argmax(axis=1)
    out: Dict[str, float] = {}
    for cls in sorted({int(x) for x in labels.tolist()}):
        mask = labels == cls
        out[str(cls)] = float((pred[mask] == labels[mask]).mean()) if np.any(mask) else float("nan")
    return out


def _view_accuracy(logits: np.ndarray, labels: np.ndarray, views, target_view: str) -> float:
    if views is None:
        return float("nan")
    pred = logits.argmax(axis=1)
    mask = np.asarray([str(v) == target_view for v in views], dtype=bool)
    return float((pred[mask] == labels[mask]).mean()) if np.any(mask) else float("nan")


def _mask_accuracy(logits: np.ndarray, labels: np.ndarray, mask_values: Optional[np.ndarray], positive: bool) -> float:
    if mask_values is None:
        return float("nan")
    pred = logits.argmax(axis=1)
    mask = np.asarray(mask_values > 0.5 if positive else mask_values <= 0.5, dtype=bool)
    return float((pred[mask] == labels[mask]).mean()) if np.any(mask) else float("nan")


def _flyprompt_task_probs(x: torch.Tensor) -> Optional[torch.Tensor]:
    if ac_flyprompt_module is None:
        return None
    feat = x.mean(dim=1) if x.dim() == 3 else x
    logits = ac_flyprompt_module.rp_head(feat)
    temp = max(float(getattr(ac_flyprompt_module, "router_temperature", 1.0)), 1e-6)
    return torch.softmax(logits / temp, dim=1)


def _ppcl_task_probs(x: torch.Tensor) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if ppcl_router is None or ppcl_router.num_tasks() <= 0:
        return None, None
    from task_router import extract_r

    r = extract_r(x, M=int(ppcl_router_M))
    if hasattr(ppcl_router, "augmented_residual_scores"):
        e, tids = ppcl_router.augmented_residual_scores(r, device=x.device)
    else:
        e, tids = ppcl_router.residuals(r, device=x.device, normalize=True)
    probs = torch.softmax(-float(ppcl_gamma) * e, dim=1)
    return probs, torch.tensor(tids, device=x.device, dtype=torch.long)


def _router_prior_logits(x: torch.Tensor, num_classes: int, dtype: torch.dtype) -> Optional[torch.Tensor]:
    if not bool(getattr(args, "ac_router_logit_prior", False)):
        return None
    beta = float(getattr(args, "ac_router_logit_prior_beta", 0.0))
    if beta == 0.0:
        return None
    source = str(getattr(args, "ac_router_logit_prior_source", "auto")).lower()
    eps = 1e-8
    prior = None

    if source in {"auto", "ppcl"} and ac_class_to_task_id is not None:
        probs, tids = _ppcl_task_probs(x)
        if probs is not None and tids is not None:
            prior = torch.full((x.size(0), num_classes), eps, device=x.device, dtype=dtype)
            cls_to_task = ac_class_to_task_id.to(device=x.device, dtype=torch.long)
            for col in range(int(tids.numel())):
                mask = cls_to_task == tids[col]
                if torch.any(mask):
                    prior[:, mask] = probs[:, col : col + 1].to(dtype=dtype)

    if prior is None and source in {"auto", "flyprompt"} and ac_class_to_prompt_idx is not None:
        probs = _flyprompt_task_probs(x)
        if probs is not None:
            cls_to_prompt = ac_class_to_prompt_idx.to(device=x.device, dtype=torch.long).clamp(0, probs.shape[1] - 1)
            prior = probs[:, cls_to_prompt].to(dtype=dtype)

    if prior is None:
        return None
    return beta * torch.log(prior.clamp(min=eps))


def _prototype_logits(feat: torch.Tensor, num_classes: int, dtype: torch.dtype) -> Optional[torch.Tensor]:
    if not bool(getattr(args, "ac_prototype_calibration", False)):
        return None
    lam = float(getattr(args, "ac_prototype_lambda", 0.0))
    if lam == 0.0 or ac_prototypes is None or ac_prototype_counts is None:
        return None
    protos = ac_prototypes.to(device=feat.device, dtype=feat.dtype)
    counts = ac_prototype_counts.to(device=feat.device)
    valid = counts > 0
    if not torch.any(valid):
        return None
    feat_n = F.normalize(feat, p=2, dim=-1)
    proto_n = F.normalize(protos, p=2, dim=-1)
    sim = feat_n @ proto_n.t()
    sim[:, ~valid] = -1.0e4
    temp = float(getattr(args, "ac_prototype_temperature", 10.0))
    out = lam * temp * sim.to(dtype=dtype)
    if out.shape[1] != num_classes:
        raise ValueError(f"prototype logits class mismatch: got {out.shape[1]}, expected {num_classes}")
    return out


def _apply_ac_logit_calibration(logits: torch.Tensor, feat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    out = logits
    proto = _prototype_logits(feat, int(logits.shape[1]), logits.dtype)
    if proto is not None:
        out = out + proto
    prior = _router_prior_logits(x, int(logits.shape[1]), logits.dtype)
    if prior is not None:
        out = out + prior
    return out


def train_one_epoch(train_loader, models_dict, loss_criterion, optimizer, epoch: int, max_batches: Optional[int] = None) -> None:
    global continual_algo, ppcl_adapter_optimizer, l2p_optimizer
    device = _device()
    meters = {"loss": AverageMeter(), "acc": AverageMeter(), "time": AverageMeter(), "ewc": AverageMeter(), "distill": AverageMeter()}
    for m in models_dict.values():
        m.train()
    end = time.time()

    for i, batch in enumerate(train_loader):
        if max_batches is not None and i >= int(max_batches):
            break
        if continual_algo is not None and hasattr(continual_algo, "mix_in_replay"):
            batch = continual_algo.mix_in_replay(cur_batch=batch, cur_batch_size=int(batch["video_feat"].size(0)))
        batch = _batch_to_device(batch, device)
        x, y = _extract_x_y(batch)
        x = x.float()
        x, l2p_sim_loss = _l2p_apply(x, training=True)
        x = _ppcl_apply_train(x)
        batch["video_feat"] = x

        optimizer.zero_grad(set_to_none=True)
        if ppcl_adapter_optimizer is not None:
            ppcl_adapter_optimizer.zero_grad(set_to_none=True)
        if l2p_optimizer is not None:
            l2p_optimizer.zero_grad(set_to_none=True)

        loss = torch.zeros((), device=device)
        logits_first = None
        for model in models_dict.values():
            logits, _ = model(batch)
            logits_first = logits if logits_first is None else logits_first
            loss = loss + loss_criterion(logits, y)
            anchor_logits = _get_nested_attr(model, "last_anchor_logits")
            anchor_w = float(getattr(args, "ac_aux_anchor_loss_weight", 0.0))
            if anchor_w > 0.0 and torch.is_tensor(anchor_logits):
                loss = loss + anchor_w * loss_criterion(anchor_logits, y)
        if continual_algo is not None:
            aname = str(getattr(continual_algo, "name", "")).lower()
            if aname == "ewc":
                ewc_reg = continual_algo.regularization_loss()
                loss = loss + ewc_reg
                meters["ewc"].update(float(ewc_reg.detach().item()), int(y.size(0)))
            elif aname == "lwf" and continual_algo.has_teacher():
                with torch.no_grad():
                    t_logits = None
                    for tm in continual_algo._teacher_models.values():
                        tm.to(device).eval()
                        out, _ = tm(batch)
                        t_logits = out if t_logits is None else t_logits + out
                d = min(logits_first.shape[-1], t_logits.shape[-1])
                dloss = float(continual_algo.cfg.alpha) * F.mse_loss(logits_first[..., :d], t_logits[..., :d])
                loss = loss + dloss
                meters["distill"].update(float(dloss.detach().item()), int(y.size(0)))
            elif aname == "derpp":
                dloss = continual_algo.distill_loss((logits_first, logits_first))
                loss = loss + dloss
                meters["distill"].update(float(dloss.detach().item()), int(y.size(0)))
        if l2p_enabled and l2p_mode == "train":
            loss = loss + float(l2p_sim_lambda) * l2p_sim_loss

        loss.backward()
        optimizer.step()
        if ppcl_adapter_optimizer is not None:
            ppcl_adapter_optimizer.step()
        if l2p_optimizer is not None:
            l2p_optimizer.step()

        pred = logits_first.argmax(dim=1)
        acc = (pred == y).float().mean().item()
        meters["loss"].update(loss.item(), int(y.size(0)))
        meters["acc"].update(acc, int(y.size(0)))
        meters["time"].update(time.time() - end)
        end = time.time()
        if i % int(getattr(args, "print_freq", 10)) == 0:
            extra = ""
            if meters["ewc"].count > 0:
                extra += f" EWC {meters['ewc'].avg:.6f}"
            if meters["distill"].count > 0:
                extra += f" Distill {meters['distill'].avg:.6f}"
            print(
                f"Epoch [{epoch}][{i}/{len(train_loader)}] "
                f"Loss {meters['loss'].avg:.4f} Acc {meters['acc'].avg:.4f}{extra}"
            )


def validate(val_loader, models_dict, loss_criterion, epoch: int = 0) -> Dict[str, float]:
    device = _device()
    for m in models_dict.values():
        m.eval()
    all_logits, all_labels = [], []
    all_views = []
    all_aux_masks = []
    all_aux_counts = []
    losses = AverageMeter()
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            batch = _batch_to_device(batch, device)
            x, y = _extract_x_y(batch)
            x = x.float()
            x, _ = _l2p_apply(x, training=False)
            x = _ppcl_apply_infer(x)
            batch["video_feat"] = x
            logits = None
            feat_first = None
            for model in models_dict.values():
                out, feat = model(batch)
                logits = out if logits is None else logits + out
                feat_first = feat if feat_first is None else feat_first
            logits = logits / float(max(len(models_dict), 1))
            if feat_first is not None:
                logits = _apply_ac_logit_calibration(logits, feat_first, x)
            loss = loss_criterion(logits, y)
            losses.update(loss.item(), int(y.size(0)))
            all_logits.append(logits.cpu().numpy())
            all_labels.append(y.cpu().numpy())
            if "anchor_view" in batch:
                all_views.extend([str(v) for v in batch["anchor_view"]])
            elif "view" in batch:
                all_views.extend([str(v) for v in batch["view"]])
            if torch.is_tensor(batch.get("aux_mask", None)):
                all_aux_masks.append(batch["aux_mask"].detach().cpu().float().view(-1).numpy())
            if torch.is_tensor(batch.get("aux_view_count", None)):
                all_aux_counts.append(batch["aux_view_count"].detach().cpu().float().view(-1).numpy())
    if not all_logits:
        return {"Acc": float("nan"), "Last_Acc": float("nan")}
    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    metrics = get_metrics(logits_np, labels_np)
    out = {"Acc": float(metrics["Acc"]), "Last_Acc": float(metrics["Acc"])}
    if bool(getattr(args, "eval_task_masked_diagnostics", False)):
        out["TaskMasked_Acc"] = _task_masked_accuracy(logits_np, labels_np)
        out["PerClass_Acc"] = _per_class_accuracy(logits_np, labels_np)
        views = all_views if len(all_views) == labels_np.shape[0] else None
        aux_masks = np.concatenate(all_aux_masks, axis=0) if all_aux_masks else None
        aux_counts = np.concatenate(all_aux_counts, axis=0) if all_aux_counts else None
        out["EgoAnchor_Acc"] = _view_accuracy(logits_np, labels_np, views, "ego")
        out["ExoAnchor_Acc"] = _view_accuracy(logits_np, labels_np, views, "exo")
        out["PairedOnly_Acc"] = _mask_accuracy(logits_np, labels_np, aux_masks, positive=True)
        out["AuxMissing_Acc"] = _mask_accuracy(logits_np, labels_np, aux_masks, positive=False)
        out["AuxCoverage"] = float(np.mean(aux_masks > 0.5)) if aux_masks is not None and aux_masks.size else float("nan")
        out["AuxViewCountMean"] = float(np.mean(aux_counts)) if aux_counts is not None and aux_counts.size else float("nan")
        print(
            f"Testing Results: Acc {metrics['Acc']:.4f} "
            f"TaskMasked_Acc {out['TaskMasked_Acc']:.4f} "
            f"AuxCoverage {out['AuxCoverage']:.4f} Loss {losses.avg:.4f}"
        )
    else:
        print(f"Testing Results: Acc {metrics['Acc']:.4f} Loss {losses.avg:.4f}")
    return out


def distill_target_logits(batch_in, model):
    device = next(model.parameters()).device
    batch = _batch_to_device(batch_in, device)
    logits, _ = model(batch)
    return (logits, logits)
