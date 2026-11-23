from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple, Union

import torch


Nested = Union[torch.Tensor, Dict[str, Any], List[Any], Tuple[Any, ...]]


def to_cpu_detached(x: Any) -> Any:
    """Move tensors to CPU and detach (recursively)."""
    if torch.is_tensor(x):
        return x.detach().cpu()
    if isinstance(x, dict):
        return {k: to_cpu_detached(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        out = [to_cpu_detached(v) for v in x]
        return tuple(out) if isinstance(x, tuple) else out
    return x


def to_device(x: Any, device: torch.device) -> Any:
    """Move tensors to device (recursively)."""
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        out = [to_device(v, device) for v in x]
        return tuple(out) if isinstance(x, tuple) else out
    return x


def split_batch_to_samples(batch):
    """
    将 DataLoader 吐出的 Batch (包含多个 Tensor 的 list/tuple)
    拆解为单个样本的 list。适配 CVSV 这种 6-7 个元素的复杂 Tuple。
    """
    if isinstance(batch, dict):
        batch_size = None
        for v in batch.values():
            if torch.is_tensor(v) and v.dim() > 0:
                batch_size = int(v.size(0))
                break
            if isinstance(v, (list, tuple)) and not isinstance(v, str):
                batch_size = len(v)
                break
        if batch_size is None:
            raise ValueError("split_batch_to_samples: cannot infer batch size from dict batch")

        samples = []
        for i in range(batch_size):
            sample = {}
            for k, v in batch.items():
                if torch.is_tensor(v) and v.dim() > 0 and int(v.size(0)) == batch_size:
                    sample[k] = v[i]
                elif isinstance(v, list) and len(v) == batch_size:
                    sample[k] = v[i]
                elif isinstance(v, tuple) and len(v) == batch_size:
                    sample[k] = v[i]
                else:
                    sample[k] = v
            samples.append(sample)
        return samples

    if isinstance(batch, (list, tuple)):

        batch_size = batch[0].size(0)
        samples = []
        for i in range(batch_size):
            # 对 batch 里的每一个分量 (input1, input2, target, ...) 取第 i 个样本
            sample_components = []
            for p in batch:
                if torch.is_tensor(p):
                    sample_components.append(p[i])
                else:
                    # 如果不是 Tensor (比如可能是 string 列表)，也尝试取第 i 个
                    try:
                        sample_components.append(p[i])
                    except:
                        sample_components.append(p)
            samples.append(sample_components)
        return samples
    else:
        # 如果 batch 本身就是单个 Tensor
        return [batch[i] for i in range(batch.size(0))]


def collate_samples(samples: Sequence[Any]) -> Any:
    """Collate per-sample structures into a batch (best-effort, minimal).

    - Tensor: stack on dim0
    - dict: collate each key
    - tuple/list: collate each position
    - otherwise: return list
    """
    if len(samples) == 0:
        raise ValueError("collate_samples: empty samples")

    s0 = samples[0]
    if torch.is_tensor(s0):
        return torch.stack([s for s in samples], dim=0)
    if isinstance(s0, dict):
        keys = list(s0.keys())
        return {k: collate_samples([s[k] for s in samples]) for k in keys}
    if isinstance(s0, (list, tuple)):
        m = len(s0)
        cols = []
        for j in range(m):
            cols.append(collate_samples([s[j] for s in samples]))
        return tuple(cols) if isinstance(s0, tuple) else cols
    return list(samples)


def merge_batches(cur: Any, replay: Any) -> Any:
    """Merge replay batch into current batch by concatenating on dim0 (recursively)."""
    if replay is None:
        return cur
    if torch.is_tensor(cur) and torch.is_tensor(replay):
        if cur.dim() == 0 or replay.dim() == 0:
            raise ValueError("merge_batches: cannot merge scalar tensors")
        return torch.cat([cur, replay], dim=0)
    if isinstance(cur, dict) and isinstance(replay, dict):
        out = dict(cur)
        # Only merge keys that exist in both; keep other current-only keys as-is.
        for k in cur.keys():
            if k in replay:
                out[k] = merge_batches(cur[k], replay[k])
        return out
    if isinstance(cur, list) and isinstance(replay, list):
        return list(cur) + list(replay)
    if isinstance(cur, (list, tuple)) and isinstance(replay, (list, tuple)):
        if len(cur) != len(replay):
            raise ValueError("merge_batches: length mismatch")
        merged = [merge_batches(cur[i], replay[i]) for i in range(len(cur))]
        return tuple(merged) if isinstance(cur, tuple) else merged
    # If types don't match, fall back to keeping current (strict)
    raise TypeError(f"merge_batches: unsupported types cur={type(cur)} replay={type(replay)}")


def take_batch_indices(batch: Any, indices: Sequence[int]) -> Any:
    """Select a subset of samples from a collated batch using indices along dim0.

    This is used to keep the *effective* batch size constant when mixing replay.
    Best-effort behavior:
    - Tensor with dim>0: index along dim0.
    - dict: index tensor fields with dim0==bs; index list/tuple fields with len==bs.
      Other fields are kept as-is.
    - tuple/list: treated as a structure (e.g. (x, y)), index each element recursively.
    """
    idx = list(int(i) for i in indices)
    if len(idx) == 0:
        # Represent an empty batch by taking the first element and slicing to zero.
        # This keeps shapes consistent (e.g., [0, ...]) for tensors.
        if torch.is_tensor(batch) and batch.dim() > 0:
            return batch[:0]
        if isinstance(batch, dict):
            return {k: take_batch_indices(v, idx) for k, v in batch.items() if torch.is_tensor(v) or isinstance(v, (dict, list, tuple))}
        if isinstance(batch, (list, tuple)):
            out = [take_batch_indices(v, idx) for v in batch]
            return tuple(out) if isinstance(batch, tuple) else out
        return batch

    if torch.is_tensor(batch):
        if batch.dim() == 0:
            return batch
        t_idx = torch.as_tensor(idx, device=batch.device, dtype=torch.long)
        return batch.index_select(0, t_idx)

    if isinstance(batch, dict):
        # Infer batch size from tensor fields (dim0), if any.
        bs = None
        for v in batch.values():
            if torch.is_tensor(v) and v.dim() > 0:
                bs = int(v.shape[0]) if bs is None else max(bs, int(v.shape[0]))
        out: Dict[str, Any] = {}
        for k, v in batch.items():
            if torch.is_tensor(v) and v.dim() > 0 and (bs is None or int(v.shape[0]) == bs):
                out[k] = take_batch_indices(v, idx)
            elif isinstance(v, list) and bs is not None and len(v) == bs:
                out[k] = [v[i] for i in idx]
            elif isinstance(v, tuple) and bs is not None and len(v) == bs:
                out[k] = tuple(v[i] for i in idx)
            elif isinstance(v, (dict, list, tuple)) or torch.is_tensor(v):
                out[k] = take_batch_indices(v, idx)
            else:
                out[k] = v
        return out

    if isinstance(batch, (list, tuple)):
        out = [take_batch_indices(v, idx) for v in batch]
        return tuple(out) if isinstance(batch, tuple) else out

    return batch
