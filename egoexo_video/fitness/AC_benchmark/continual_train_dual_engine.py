from __future__ import annotations

import argparse
import json
import os
import sys
import types
from typing import Dict, List

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from clego_cl.fitness_sampler import OnlineBatchSampler
from clego_cl.config_utils import apply_config_as_defaults, load_yaml_config, split_argv_config
from clego_cl.continual_algorithms import build_continual_algorithm
from clego_cl.continual_recorder import ContinualRecorder
from clego_cl.task_order import make_task_order, save_task_order
from clego_cl.task_stats import save_task_stats

import clego_cl.continual_algorithms.utils as cl_utils
import clego_cl.continual_algorithms.er as er_mod

try:
    import clego_cl.continual_algorithms.derpp as derpp_mod
except ImportError:
    derpp_mod = None

from dataset import ACDataSet
from models.model import ACClassifier
from opts import parser as base_parser, update_paths_from_args
import train as base


def _extract_router_features(batch) -> torch.Tensor:
    x = batch["video_feat"] if isinstance(batch, dict) else batch[0]
    x = x.float()
    return x.mean(dim=1) if x.dim() > 2 else x


@torch.no_grad()
def _flyprompt_router_accuracy(flyprompt_module, loader, expected_task_index: int, device: torch.device) -> float:
    if flyprompt_module is None:
        return float("nan")
    total = 0
    correct = 0
    flyprompt_module.eval()
    for batch in loader:
        feat = _extract_router_features(batch).to(device)
        logits = flyprompt_module.rp_head(feat)
        temp = max(float(getattr(flyprompt_module, "router_temperature", 1.0)), 1e-6)
        pred = (logits / temp).argmax(dim=1)
        target = torch.full_like(pred, int(expected_task_index))
        correct += int((pred == target).sum().item())
        total += int(pred.numel())
    return float(correct / total) if total else float("nan")


@torch.no_grad()
def _ppcl_router_accuracy(router, loader, expected_task_id: int, device: torch.device, router_M: int = 1) -> float:
    if router is None or router.num_tasks() <= 0:
        return float("nan")
    from task_router import extract_r

    total = 0
    correct = 0
    for batch in loader:
        x = batch["video_feat"].to(device).float()
        r = extract_r(x, M=int(router_M))
        if hasattr(router, "augmented_residual_scores"):
            e, tids = router.augmented_residual_scores(r, device=device)
        else:
            e, tids = router.residuals(r, device=device, normalize=True)
        tid_tensor = torch.tensor(tids, device=device, dtype=torch.long)
        pred = tid_tensor[e.argmin(dim=1)]
        target = torch.full_like(pred, int(expected_task_id))
        correct += int((pred == target).sum().item())
        total += int(pred.numel())
    return float(correct / total) if total else float("nan")


def _module_scalar(module, name: str) -> float:
    if module is None or not hasattr(module, name):
        return float("nan")
    value = getattr(module, name)
    if torch.is_tensor(value):
        return float(value.detach().cpu().item())
    return float(value)


def _clear_model_runtime_caches(module) -> None:
    if module is None:
        return
    for attr in ("last_anchor_logits", "last_aux_mask"):
        if hasattr(module, attr):
            setattr(module, attr, None)
    child = getattr(module, "base_model", None)
    if child is not None and child is not module:
        _clear_model_runtime_caches(child)


@torch.no_grad()
def _update_class_prototypes(loader, models_dict, num_classes: int, device: torch.device):
    sums = None
    counts = torch.zeros(int(num_classes), dtype=torch.float32)
    for model in models_dict.values():
        model.eval()
    for batch in loader:
        batch = base._batch_to_device(batch, device)
        x = batch["video_feat"].float()
        x, _ = base._l2p_apply(x, training=False)
        x = base._ppcl_apply_infer(x)
        batch["video_feat"] = x
        labels = batch["label"].long()
        feat = None
        for model in models_dict.values():
            _, f = model(batch)
            feat = f if feat is None else feat + f
        feat = feat / float(max(len(models_dict), 1))
        if sums is None:
            sums = torch.zeros((int(num_classes), int(feat.shape[-1])), dtype=torch.float32)
        for cls in torch.unique(labels).tolist():
            cls_int = int(cls)
            mask = labels == cls_int
            sums[cls_int] += feat[mask].detach().cpu().float().sum(dim=0)
            counts[cls_int] += float(mask.sum().item())
    if sums is None:
        return None, counts
    return sums, counts


def _merge_prototypes(old_proto, old_counts, new_sums, new_counts):
    if new_sums is None:
        return old_proto, old_counts
    if old_proto is None or old_counts is None:
        proto = torch.zeros_like(new_sums)
        counts = torch.zeros_like(new_counts)
    else:
        proto = old_proto.detach().cpu().float().clone()
        counts = old_counts.detach().cpu().float().clone()
        if proto.shape != new_sums.shape:
            raise ValueError(f"prototype shape changed from {tuple(proto.shape)} to {tuple(new_sums.shape)}")
    total_sums = proto * counts.view(-1, 1)
    total_sums += new_sums
    counts += new_counts
    valid = counts > 0
    proto[valid] = total_sums[valid] / counts[valid].view(-1, 1)
    return proto, counts


def _patch_dict_replay() -> None:
    old_split = cl_utils.split_batch_to_samples
    old_collate = cl_utils.collate_samples
    old_merge = cl_utils.merge_batches

    def split_batch(batch):
        if isinstance(batch, dict):
            bs = next(v.size(0) for v in batch.values() if torch.is_tensor(v))
            out = []
            for i in range(bs):
                item = {}
                for k, v in batch.items():
                    if torch.is_tensor(v) and v.size(0) == bs:
                        item[k] = v[i].detach().cpu()
                    elif isinstance(v, (list, tuple)) and len(v) == bs:
                        item[k] = v[i]
                    else:
                        item[k] = v
                out.append(item)
            return out
        return old_split(batch)

    def collate(samples):
        if samples and isinstance(samples[0], dict):
            from torch.utils.data.dataloader import default_collate

            return default_collate(samples)
        return old_collate(samples)

    def merge(cur, replay):
        if replay is None:
            return cur
        if torch.is_tensor(cur) and torch.is_tensor(replay):
            if cur.dim() == 0 or replay.dim() == 0:
                return cur
            return torch.cat([cur, replay.to(cur.device)], dim=0)
        if isinstance(cur, dict) and isinstance(replay, dict):
            out = dict(cur)
            for k in cur.keys():
                if k in replay:
                    out[k] = merge(cur[k], replay[k])
            return out
        if isinstance(cur, list) and isinstance(replay, list):
            return list(cur) + list(replay)
        if isinstance(cur, tuple) and isinstance(replay, tuple):
            return tuple(list(cur) + list(replay))
        try:
            return old_merge(cur, replay)
        except Exception:
            return cur

    cl_utils.split_batch_to_samples = split_batch
    cl_utils.collate_samples = collate
    cl_utils.merge_batches = merge
    er_mod.split_batch_to_samples = split_batch
    er_mod.merge_batches = merge
    if derpp_mod is not None:
        derpp_mod.split_batch_to_samples = split_batch
        derpp_mod.merge_batches = merge


def build_dataset(args, list_file, split: str, action_select: str = "all") -> ACDataSet:
    ann = getattr(args, "annotation_file", None)
    if ann is None and getattr(args, "annotation_root", None):
        candidates = [
            os.path.join(args.annotation_root, "substep_level_annotations.json"),
            os.path.join(args.annotation_root, "interpretable_action_judgement.json"),
        ]
        ann = next((p for p in candidates if os.path.exists(p)), None)
    return ACDataSet(
        root_path=args.root_path,
        list_file=list_file,
        annotation_file=ann,
        split=split,
        action_select=action_select,
        num_clip=args.num_samples,
        input_size=args.input_size,
        use_exo=args.use_exo,
        exo_root_path=args.exo_root_path,
        allow_multi_label_first=args.allow_multi_label_first,
        ac_multiview_mode=getattr(args, "ac_multiview_mode", "single"),
        paired_same_subset_only=getattr(args, "paired_same_subset_only", True),
    )


def main() -> None:
    _patch_dict_replay()
    cfg_path, remaining = split_argv_config(sys.argv[1:])
    parser = argparse.ArgumentParser(parents=[base_parser], add_help=True, conflict_handler="resolve")
    parser.add_argument("--config", type=str, default=None)
    if cfg_path is not None:
        cfg = load_yaml_config(cfg_path)
        apply_config_as_defaults(parser, cfg)
    args = parser.parse_args(remaining)
    if getattr(args, "no_randomize_order", False):
        args.randomize_order = False
    if getattr(args, "dualprompt_no_task_id_train", False):
        args.dualprompt_use_task_id_train = False
    if getattr(args, "l2p_no_force_task_id_train", False):
        args.l2p_force_task_id_train = False
    update_paths_from_args(args)

    if args.root_path is None:
        raise ValueError("[AC] root_path/feat_root must be set in config or CLI.")
    args.output_root = os.path.join(args.output_root, f"seed_{args.seed}")
    os.makedirs(args.output_root, exist_ok=True)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full_train_ds = build_dataset(args, args.train_list, split="train", action_select="all")
    inferred_classes = len(full_train_ds.classes)
    if args.num_classes is None:
        args.num_classes = inferred_classes
    elif int(args.num_classes) != int(inferred_classes):
        raise ValueError(
            f"[AC] num_classes={args.num_classes} but dataset exposes {inferred_classes}. "
            "Update config after checking the annotation label list."
        )

    sampler = OnlineBatchSampler(
        full_train_ds,
        num_tasks=int(args.num_tasks),
        m=int(args.m),
        n=int(args.n),
        rnd_seed=int(args.seed),
        batchsize=int(args.batch_size),
        online_iter=1,
    )
    task_to_actions: Dict[int, str] = {}
    task_to_actions_full: Dict[int, str] = {}
    task_split_stats: Dict[str, object] = {
        "n_requested": int(args.n),
        "m_requested": int(args.m),
        "num_classes": int(len(full_train_ds.classes)),
        "disjoint_num_actual": int(sampler.disjoint_num),
        "blurry_num_actual": int(sampler.blurry_num),
        "tasks": {},
    }
    class_to_task_id = [-1 for _ in range(int(len(full_train_ds.classes)))]
    class_to_prompt_idx = [-1 for _ in range(int(len(full_train_ds.classes)))]
    for i in range(int(args.num_tasks)):
        disjoint_action_names = [sampler.classes[c] for c in sampler.disjoint_classes[i]]
        blurry_action_names = [sampler.classes[c] for c in getattr(sampler, "blurry_classes", [[] for _ in range(int(args.num_tasks))])[i]]
        action_names = list(disjoint_action_names)
        if len(action_names) == 0:
            ids = sorted({full_train_ds.targets[idx] for idx in sampler.indices[i]})
            action_names = [full_train_ds.classes[j] for j in ids]
        task_to_actions[i + 1] = ",".join(action_names)
        full_names = list(dict.fromkeys(disjoint_action_names + blurry_action_names))
        task_to_actions_full[i + 1] = ",".join(full_names if full_names else action_names)
        for c in sampler.disjoint_classes[i]:
            class_to_task_id[int(c)] = int(i + 1)
            class_to_prompt_idx[int(c)] = int(i)
        for c in getattr(sampler, "blurry_classes", [[] for _ in range(int(args.num_tasks))])[i]:
            class_to_task_id[int(c)] = int(i + 1)
            class_to_prompt_idx[int(c)] = int(i)
        class_counts = {}
        for idx in sampler.indices[i]:
            cls = int(full_train_ds.targets[idx])
            class_counts[full_train_ds.classes[cls]] = int(class_counts.get(full_train_ds.classes[cls], 0) + 1)
        task_split_stats["tasks"][str(i + 1)] = {
            "disjoint_classes": disjoint_action_names,
            "blurry_classes": blurry_action_names,
            "train_samples": int(len(sampler.indices[i])),
            "train_class_counts": class_counts,
        }
    if any(x < 0 for x in class_to_task_id):
        missing = [full_train_ds.classes[i] for i, x in enumerate(class_to_task_id) if x < 0]
        print(f"[AC split warning] classes without task assignment: {missing}")
    base.ac_class_to_task_id = torch.tensor(class_to_task_id, dtype=torch.long)
    base.ac_class_to_prompt_idx = torch.tensor(class_to_prompt_idx, dtype=torch.long)

    all_task_ids = list(range(1, int(args.num_tasks) + 1))
    task_order: List[int] = make_task_order(
        all_task_ids=all_task_ids,
        num_tasks=args.num_tasks,
        randomize=bool(getattr(args, "randomize_order", False)),
        seed=int(args.seed),
    )
    save_task_order(os.path.join(args.output_root, "task_order.json"), task_order)

    base.args = args
    base.criterion = torch.nn.CrossEntropyLoss()
    base.ac_flyprompt_module = None
    base.ac_prototypes = None
    base.ac_prototype_counts = None
    base.models = {
        "att": ACClassifier(
            dim_embedding=args.input_size,
            num_classes=args.num_classes,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
        ).to(device)
    }

    flyprompt_module = None
    if getattr(args, "flyprompt_enabled", False):
        from flyprompt_egoexo import VideoFlyPrompt, FlyPromptWrapper

        flyprompt_module = VideoFlyPrompt(
            num_tasks=int(args.num_tasks),
            embed_dim=args.input_size,
            num_frames=args.num_samples,
            M=5000,
            init_std=float(args.flyprompt_init_std),
            gate_init=float(args.flyprompt_gate_init),
            router_temperature=float(args.flyprompt_router_temperature),
        ).to(device)
        for k in list(base.models.keys()):
            base.models[k] = FlyPromptWrapper(base.models[k], flyprompt_module).to(device)
        base.ac_flyprompt_module = flyprompt_module
        print(
            f"[AC FlyPrompt] enabled init_std={float(args.flyprompt_init_std):.4g} "
            f"gate_init={float(args.flyprompt_gate_init):.4g} "
            f"router_temperature={float(args.flyprompt_router_temperature):.4g}"
        )

    dualprompt_module = None
    if getattr(args, "dualprompt_enabled", False):
        from clego_cl.dualprompt import DualPrompt, DualPromptWrapper

        dualprompt_module = DualPrompt(
            num_tasks=int(args.num_tasks),
            embed_dim=args.input_size,
            num_frames=args.num_samples,
            g_prompt_len=args.dualprompt_g_prompt_len,
            e_prompt_len=args.dualprompt_e_prompt_len,
            top_k=args.dualprompt_top_k,
            init_std=args.dualprompt_init_std,
            alpha_g=args.dualprompt_alpha_g,
            alpha_e=args.dualprompt_alpha_e,
            use_task_id_train=bool(args.dualprompt_use_task_id_train),
            use_task_id_eval=bool(args.dualprompt_use_task_id_eval),
            key_loss_weight=float(args.dualprompt_key_loss_weight),
            learnable_alpha=bool(args.dualprompt_learnable_alpha),
        ).to(device)
        for k in list(base.models.keys()):
            base.models[k] = DualPromptWrapper(base.models[k], dualprompt_module, feature_keys=("video_feat",)).to(device)

    def build_param_groups():
        model_params, head_params, prompt_params = [], [], []
        seen_params = set()
        for m in base.models.values():
            for name, p in m.named_parameters():
                if not p.requires_grad or id(p) in seen_params:
                    continue
                seen_params.add(id(p))
                low = name.lower()
                if "prompt" in low or "adapter" in low or "expert" in low:
                    prompt_params.append(p)
                elif "classifier" in low or "head" in low or "fc" in low:
                    head_params.append(p)
                else:
                    model_params.append(p)
        groups = []
        if model_params:
            groups.append({"params": model_params, "lr": float(args.lr), "weight_decay": 5e-4})
        if head_params:
            groups.append({"params": head_params, "lr": float(args.lr) * float(args.head_lr_multiplier), "weight_decay": 0.0})
        if prompt_params:
            groups.append({"params": prompt_params, "lr": float(args.lr) * float(args.prompt_lr_multiplier), "weight_decay": 0.0})
        if not groups:
            raise RuntimeError("[AC] no trainable parameters found.")
        print(
            f"[AC optimizer] groups: base={len(model_params)} head={len(head_params)} "
            f"prompt={len(prompt_params)} lr={args.lr} "
            f"head_x={args.head_lr_multiplier} prompt_x={args.prompt_lr_multiplier}"
        )
        return groups

    optimizer = torch.optim.AdamW(build_param_groups())

    if getattr(args, "l2p_enabled", False):
        from l2p import L2PPool

        base.l2p_enabled = True
        base.l2p_mode = "train"
        base.l2p_router_M = int(args.ppcl_router_M)
        base.l2p_topk = int(args.l2p_topk)
        base.l2p_sim_lambda = float(args.l2p_sim_lambda)
        base.l2p_force_task_id_train = bool(args.l2p_force_task_id_train)
        base.l2p_pool = L2PPool(
            pool_size=int(args.l2p_pool_size),
            topk=int(args.l2p_topk),
            adapter_dim=int(args.input_size),
            key_dim=int(args.input_size) * int(args.ppcl_router_M),
            adapter_bottleneck=int(args.l2p_adapter_bottleneck),
            adapter_gate_init=float(args.l2p_adapter_gate_init),
            diversed_selection=bool(args.l2p_diversed_selection),
            batchwise_selection=bool(args.l2p_batchwise_selection),
        ).to(device)
        base.l2p_optimizer = torch.optim.AdamW(
            base.l2p_pool.parameters(),
            lr=float(args.lr) * float(args.prompt_lr_multiplier),
            weight_decay=0.0,
        )
        print(
            f"[AC L2P/S-Prompt] enabled pool={args.l2p_pool_size} topk={args.l2p_topk} "
            f"force_task_train={base.l2p_force_task_id_train} "
            f"gate_init={float(args.l2p_adapter_gate_init):.4g} "
            f"lr={float(args.lr) * float(args.prompt_lr_multiplier):.6g}"
        )

    if getattr(args, "ppcl_enabled", False):
        from adapters import AdapterBank
        from task_router import TaskMeanCosineRouter, TaskSubspaceRouter, TaskWhitenedSubspaceRouter

        base.ppcl_enabled = True
        base.ppcl_mode = "train"
        base.ppcl_topL = int(args.ppcl_topL)
        base.ppcl_gamma = float(args.ppcl_gamma)
        base.ppcl_router_M = int(args.ppcl_router_M)
        base.ppcl_router_type = str(args.ppcl_router_type)
        base.ppcl_router_fallback = bool(args.ppcl_router_fallback)
        base.ppcl_router_conf_threshold = float(args.ppcl_router_conf_threshold)
        base.ppcl_adapter_bank = AdapterBank(
            input_dim=int(args.input_size),
            bottleneck=int(args.ppcl_adapter_bottleneck),
            use_layernorm=True,
            gate_init=float(args.ppcl_adapter_gate_init),
            identity_ablation=bool(args.ppcl_identity_ablation),
        ).to(device)
        if args.ppcl_router_type == "whitened_subspace":
            base.ppcl_router = TaskWhitenedSubspaceRouter(M=args.ppcl_router_M, k=args.ppcl_subspace_k, eps=args.ppcl_eps)
        elif args.ppcl_router_type == "mean_cosine":
            base.ppcl_router = TaskMeanCosineRouter(M=args.ppcl_router_M, eps=args.ppcl_eps, normalize=True)
        else:
            base.ppcl_router = TaskSubspaceRouter(M=args.ppcl_router_M, k=args.ppcl_subspace_k, eps=args.ppcl_eps)
        print(
            f"[AC VISTA/PPCL] enabled router={args.ppcl_router_type} topL={args.ppcl_topL} "
            f"gamma={args.ppcl_gamma} gate_init={float(args.ppcl_adapter_gate_init):.4g} "
            f"identity_ablation={bool(args.ppcl_identity_ablation)} "
            f"fallback={bool(args.ppcl_router_fallback)}"
        )

    algo = build_continual_algorithm(
        algo_name=args.continual_algorithm,
        buffer_ratio=args.continual_algorithm_buffer_ratio,
        replay_batch_ratio=args.continual_algorithm_replay_batch_ratio,
        distill_alpha=args.continual_algorithm_distill_alpha,
        ewc_lambda=args.ewc_lambda,
        ewc_gamma=args.ewc_gamma,
        ewc_fisher_batches=args.ewc_fisher_batches,
        lwf_alpha=args.lwf_alpha,
        seed=int(args.seed),
    )
    if algo is not None:
        total_train = sum(
            len(build_dataset(args, args.train_list, split="train", action_select=task_to_actions[int(tid)]))
            for tid in task_order
        )
        if hasattr(algo, "configure_total_capacity"):
            algo.configure_total_capacity(total_train_samples=int(total_train))
        if hasattr(algo, "bind_models"):
            algo.bind_models(models=base.models, model_uniform=None)
        base.continual_algo = algo

    def build_loader(list_path: str, split: str, action_select: str, shuffle: bool):
        ds = build_dataset(args, list_path, split=split, action_select=action_select)
        return torch.utils.data.DataLoader(
            ds,
            batch_size=int(args.batch_size),
            shuffle=shuffle,
            num_workers=int(args.workers),
            pin_memory=torch.cuda.is_available(),
        )

    class RouterLoader:
        def __init__(self, loader):
            self.loader = loader

        def __iter__(self):
            for batch in self.loader:
                x = batch["video_feat"]
                yield (x, x, batch["label"])

        def __len__(self):
            return len(self.loader)

    rec = ContinualRecorder(task_order=task_order)
    stats = {
        "benchmark": "AC_benchmark",
        "source": "GEV_benchmark skeleton adapted to single-video action classification",
        "task_order": task_order,
        "task_to_actions": {str(k): v for k, v in task_to_actions.items()},
        "task_to_actions_full": {str(k): v for k, v in task_to_actions_full.items()},
        "task_split": task_split_stats,
        "pairing": getattr(full_train_ds, "pairing_stats", {}),
        "official_notes": {
            "public_repo_has_ac_code": False,
            "annotation_assumption": "list_file preferred; ActivityNet/interpretable JSON parsers are schema-checked",
            "paired_official_mixed": "pair_group_id + annotation index + label + segment_time; no cross-subset aux.",
            "ego_anchor_exo_aux": "ego anchors only; paired exo auxiliary by official synchronized group and annotation index; no cross-subset aux.",
        },
    }
    print(
        f"[AC split] requested n={args.n} m={args.m}; actual disjoint={sampler.disjoint_num}/"
        f"{len(full_train_ds.classes)} blurry={sampler.blurry_num}/{len(full_train_ds.classes)}"
    )
    print(f"[AC task_order] {task_order}")

    for t_idx, tid in enumerate(task_order, start=1):
        act_sel = task_to_actions[int(tid)]
        act_sel_full = task_to_actions_full[int(tid)]
        task_dir = os.path.join(args.output_root, f"task_{t_idx:02d}")
        os.makedirs(task_dir, exist_ok=True)
        prompt_task_idx = int(tid) - 1

        if flyprompt_module is not None:
            flyprompt_module.init_new_expert(prompt_task_idx)
            flyprompt_module.current_task = prompt_task_idx
        if dualprompt_module is not None:
            dualprompt_module.init_new_expert(prompt_task_idx)
            dualprompt_module.set_current_task(prompt_task_idx)
        if base.ppcl_adapter_bank is not None:
            base.ppcl_adapter_bank.add_task(int(tid), init_from_task=int(task_order[t_idx - 2]) if t_idx >= 2 else None)
            base.ppcl_adapter_bank.set_current_task(int(tid))
            base.ppcl_adapter_bank.freeze_all_except(int(tid))
            base.ppcl_adapter_optimizer = torch.optim.AdamW(
                [p for p in base.ppcl_adapter_bank.get(int(tid)).parameters() if p.requires_grad],
                lr=float(args.lr) * float(args.adapter_lr_multiplier),
                weight_decay=1e-4,
            )
            base.ppcl_mode = "train"
            print(
                f"[AC VISTA/PPCL] task={tid} adapter_lr="
                f"{float(args.lr) * float(args.adapter_lr_multiplier):.6g} mode=train"
            )

        if base.l2p_pool is not None:
            base.l2p_mode = "train"
            base.l2p_current_task = prompt_task_idx
            base.l2p_pool.train()
            print(f"[AC L2P/S-Prompt] task={t_idx} mode=train current_prompt={base.l2p_current_task}")

        sampler.set_task(int(tid) - 1)
        train_loader = torch.utils.data.DataLoader(
            full_train_ds,
            batch_size=int(args.batch_size),
            sampler=sampler,
            num_workers=int(args.workers),
            pin_memory=torch.cuda.is_available(),
        )
        for ep in range(int(args.epochs_per_task)):
            base.train_one_epoch(
                train_loader,
                base.models,
                base.criterion,
                optimizer,
                epoch=(t_idx - 1) * int(args.epochs_per_task) + ep,
                max_batches=args.dry_run_max_batches if args.dry_run else None,
            )

        task_train_loader = build_loader(args.train_list, "train", act_sel, shuffle=False)
        task_train_loader_full = build_loader(args.train_list, "train", act_sel_full, shuffle=False)
        if base.ppcl_router is not None:
            base.ppcl_router.fit_from_loader(task_id=int(tid), loader=RouterLoader(task_train_loader_full), device="cpu", verbose=False)
            base.ppcl_mode = "infer"
            print(f"[AC VISTA/PPCL] fitted router for task={tid}; mode=infer")
        if flyprompt_module is not None:
            flyprompt_module.eval()
            flyprompt_module.collect_features(task_train_loader_full, prompt_task_idx, device)
            print(f"[AC FlyPrompt] collected router features for task_index={prompt_task_idx}")
        if base.l2p_pool is not None:
            base.l2p_pool.update_frequency()
            base.l2p_mode = "infer"
            base.l2p_pool.eval()
            print("[AC L2P/S-Prompt] mode=infer after task-end frequency update")
        if bool(getattr(args, "ac_prototype_calibration", False)):
            new_sums, new_counts = _update_class_prototypes(task_train_loader_full, base.models, int(args.num_classes), device)
            base.ac_prototypes, base.ac_prototype_counts = _merge_prototypes(
                base.ac_prototypes,
                base.ac_prototype_counts,
                new_sums,
                new_counts,
            )
            covered = int((base.ac_prototype_counts > 0).sum().item()) if base.ac_prototype_counts is not None else 0
            print(f"[AC prototype] updated coverage={covered}/{int(args.num_classes)}")

        if algo is not None:
            aname = str(getattr(algo, "name", "")).lower()
            if aname == "ewc":
                def ewc_loss_fn(batch):
                    batch = base._batch_to_device(batch, device)
                    logits, _ = list(base.models.values())[0](batch)
                    return torch.nn.functional.cross_entropy(logits, batch["label"].long())

                algo.update_fisher_from_loader(loader=task_train_loader, loss_fn=ewc_loss_fn, max_batches=args.ewc_fisher_batches)
                n_fisher = len(getattr(algo, "_fisher_diag", {}))
                mean_fisher = 0.0
                if n_fisher > 0:
                    vals = [float(v.abs().mean().item()) for v in algo._fisher_diag.values()]
                    mean_fisher = float(np.mean(vals))
                print(
                    f"[AC EWC] updated fisher task={tid} tensors={n_fisher} "
                    f"mean_abs_fisher={mean_fisher:.8g} lambda={getattr(algo.cfg, 'lambda_', None)}"
                )
            elif aname == "derpp":
                algo.update_memory_from_loader(
                    task_id=int(tid),
                    loader=task_train_loader,
                    model=list(base.models.values())[0],
                    distill_target_fn=base.distill_target_logits,
                )
            elif hasattr(algo, "update_memory_from_loader"):
                algo.update_memory_from_loader(task_id=int(tid), loader=task_train_loader)
            if aname == "lwf" and hasattr(algo, "update_teacher_from_models"):
                for _m in base.models.values():
                    _clear_model_runtime_caches(_m)
                algo.update_teacher_from_models(models=base.models, model_uniform=None)

        seen = task_order[:t_idx]
        per_task_acc: Dict[int, float] = {}
        weights: Dict[int, float] = {}
        diagnostics: Dict[str, object] = {
            "task_index": int(t_idx),
            "task_id": int(tid),
            "seen_task_ids": [int(x) for x in seen],
            "gates": {
                "flyprompt_alpha": _module_scalar(flyprompt_module, "prompt_alpha"),
            },
            "eval": {},
            "calibration": {
                "router_logit_prior": bool(getattr(args, "ac_router_logit_prior", False)),
                "router_logit_prior_beta": float(getattr(args, "ac_router_logit_prior_beta", 0.0)),
                "prototype_calibration": bool(getattr(args, "ac_prototype_calibration", False)),
                "prototype_lambda": float(getattr(args, "ac_prototype_lambda", 0.0)),
                "prototype_coverage": int((base.ac_prototype_counts > 0).sum().item()) if base.ac_prototype_counts is not None else 0,
            },
        }
        if base.ppcl_adapter_bank is not None:
            adapter_gates = {}
            for ad_tid in base.ppcl_adapter_bank.task_ids():
                adapter_gates[str(ad_tid)] = _module_scalar(base.ppcl_adapter_bank.get(ad_tid), "alpha")
            diagnostics["gates"]["ppcl_adapter_alpha"] = adapter_gates
        if base.l2p_pool is not None:
            diagnostics["gates"]["l2p_adapter_alpha"] = {
                str(i): _module_scalar(ad, "alpha") for i, ad in enumerate(base.l2p_pool.adapters)
            }
        for j_tid in seen:
            if dualprompt_module is not None and bool(args.dualprompt_use_task_id_eval):
                dualprompt_module.set_current_task(int(j_tid) - 1)
            j_loader = build_loader(args.val_list, "val", task_to_actions[int(j_tid)], shuffle=False)
            weights[int(j_tid)] = float(len(j_loader.dataset))
            res = base.validate(j_loader, base.models, base.criterion, epoch=0)
            per_task_acc[int(j_tid)] = float(res["Acc"])
            if bool(getattr(args, "save_diagnostics", False)):
                j_diag = {
                    "num_samples": int(len(j_loader.dataset)),
                    "Acc": float(res["Acc"]),
                }
                if "TaskMasked_Acc" in res:
                    j_diag["TaskMasked_Acc"] = float(res["TaskMasked_Acc"])
                if "PerClass_Acc" in res:
                    j_diag["PerClass_Acc"] = res["PerClass_Acc"]
                for key in [
                    "EgoAnchor_Acc",
                    "ExoAnchor_Acc",
                    "PairedOnly_Acc",
                    "AuxMissing_Acc",
                    "AuxCoverage",
                    "AuxViewCountMean",
                ]:
                    if key in res:
                        j_diag[key] = float(res[key])
                if hasattr(j_loader.dataset, "pairing_stats"):
                    j_diag["pairing_stats"] = j_loader.dataset.pairing_stats
                if flyprompt_module is not None:
                    j_diag["flyprompt_router_acc"] = _flyprompt_router_accuracy(
                        flyprompt_module, j_loader, int(j_tid) - 1, device
                    )
                if base.ppcl_router is not None:
                    j_diag["ppcl_router_acc"] = _ppcl_router_accuracy(
                        base.ppcl_router, j_loader, int(j_tid), device, router_M=int(args.ppcl_router_M)
                    )
                if bool(getattr(args, "eval_disjoint_blurry_diagnostics", False)):
                    full_loader = build_loader(args.val_list, "val", task_to_actions_full[int(j_tid)], shuffle=False)
                    full_res = base.validate(full_loader, base.models, base.criterion, epoch=0)
                    j_diag["DisjointBlurry_Acc"] = float(full_res["Acc"])
                    if "TaskMasked_Acc" in full_res:
                        j_diag["DisjointBlurry_TaskMasked_Acc"] = float(full_res["TaskMasked_Acc"])
                    j_diag["disjoint_blurry_num_samples"] = int(len(full_loader.dataset))
                diagnostics["eval"][str(j_tid)] = j_diag

        with open(os.path.join(task_dir, "metrics_task_end.json"), "w", encoding="utf-8") as f:
            json.dump({"metrics": {"Acc": {str(k): float(v) for k, v in per_task_acc.items()}}}, f, indent=2)
        if bool(getattr(args, "save_diagnostics", False)):
            with open(os.path.join(task_dir, "diagnostics_task_end.json"), "w", encoding="utf-8") as f:
                json.dump(diagnostics, f, indent=2)
        rec.update_after_task(t_idx=t_idx, metrics={"Acc": per_task_acc}, weights=weights)
        rec.save(args.output_root)
        save_task_stats(args.output_root, stats)

        if args.dry_run and t_idx >= int(getattr(args, "dry_run_num_tasks", 1)):
            print(f"[AC dry-run] stopped after {t_idx} task(s) by request.")
            break


if __name__ == "__main__":
    main()
