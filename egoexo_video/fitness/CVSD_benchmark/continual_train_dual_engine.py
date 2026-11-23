import argparse
import os
import sys
import time
from typing import Dict, List
import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from clego_cl.fitness_sampler import OnlineBatchSampler
from clego_cl.continual_recorder import ContinualRecorder
from clego_cl.task_stats import UnknownTracker, save_task_stats, save_unknown_ids
from clego_cl.task_order import save_task_order
from clego_cl.continual_algorithms import build_continual_algorithm
from dataset import SkillDataSet
from model import RAAN
from opts import parser as base_parser, update_paths_from_args
import train as base
from clego_cl.config_utils import load_yaml_config, split_argv_config, apply_config_as_defaults
from CVSD_benchmark.adapters import AdapterBank
from CVSD_benchmark.task_router import (
    TaskKMeansRouter, TaskOracleRouter, TaskRandomRouter,
    TaskSubspaceRouter, TaskWhitenedSubspaceRouter, extract_r
)


import clego_cl.ppcl as original_ppcl
import CVSD_benchmark.task_router as original_router
old_extract_r = original_ppcl.extract_r
def enhanced_extract_r(*args, **kwargs):
    return torch.nn.functional.normalize(old_extract_r(*args, **kwargs), p=2, dim=-1)
original_ppcl.extract_r = enhanced_extract_r
original_router.extract_r = enhanced_extract_r


def main() -> None:
    cfg_path, remaining = split_argv_config(sys.argv[1:])
    parser = argparse.ArgumentParser(parents=[base_parser], add_help=False)
    parser.add_argument("--config", type=str, default=None)
    p = parser
    p.add_argument("--output_root", type=str, default=None)
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--epochs_per_task", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_tasks", type=int, default=None)
    p.add_argument("--randomize_order", action="store_true", default=True)
    p.add_argument("--no_randomize_order", action="store_true")
    p.add_argument("--continual_algorithm", type=str, default="none")

    # 双引擎开关
    p.add_argument("--flyprompt_enabled", action="store_true", default=False)
    p.add_argument("--ppcl_enabled", action="store_true", default=False)
    p.add_argument("--ppcl_router_type", type=str, default="whitened_subspace")
    p.add_argument("--ppcl_router_M", type=int, default=1)
    p.add_argument("--ppcl_subspace_k", type=int, default=32)
    p.add_argument("--ppcl_topL", type=int, default=2)
    p.add_argument("--ppcl_gamma", type=float, default=15.0)
    p.add_argument("--ppcl_eps", type=float, default=1e-6)
    p.add_argument("--ppcl_adapter_bottleneck", type=int, default=128)
    p.add_argument("--dualprompt_enabled", action="store_true", default=False)
    p.add_argument("--dualprompt_g_prompt_len", type=int, default=5)
    p.add_argument("--dualprompt_e_prompt_len", type=int, default=5)
    p.add_argument("--dualprompt_top_k", type=int, default=1)
    p.add_argument("--dualprompt_init_std", type=float, default=0.02)
    p.add_argument("--dualprompt_alpha_g", type=float, default=1.0)
    p.add_argument("--dualprompt_alpha_e", type=float, default=1.0)
    p.add_argument("--dualprompt_use_task_id_train", action="store_true", default=True)
    p.add_argument("--dualprompt_no_task_id_train", action="store_true")
    p.add_argument("--dualprompt_use_task_id_eval", action="store_true", default=False)
    p.add_argument("--dualprompt_key_loss_weight", type=float, default=0.0)
    p.add_argument("--dualprompt_learnable_alpha", action="store_true", default=False)

    if cfg_path is not None:
        cfg = load_yaml_config(cfg_path)
        apply_config_as_defaults(parser, cfg)
    args = p.parse_args(remaining)
    if getattr(args, "no_randomize_order", False):
        args.randomize_order = False
    if getattr(args, "dualprompt_no_task_id_train", False):
        args.dualprompt_use_task_id_train = False

    base.args = args
    base.writer = None

    # 自动按 Seed 分文件夹
    args.output_root = os.path.join(args.output_root, f"seed_{args.seed}")
    os.makedirs(args.output_root, exist_ok=True)
    update_paths_from_args(args)

    full_train_ds = SkillDataSet(
        args.root_path, args.train_list, ftr_tmpl="{}_{}.npz",
        action_select="all", use_exo=args.use_exo, exo_root_path=getattr(args, "exo_root_path", None)
    )
    blur_n, blur_m = args.n, args.m
    num_tasks_cfg = int(getattr(args, "num_tasks", 4)) if getattr(args, "num_tasks", None) is not None else 4
    blurry_sampler = OnlineBatchSampler(
        full_train_ds, num_tasks=num_tasks_cfg, m=blur_m, n=blur_n,
        rnd_seed=args.seed, batchsize=args.batch_size, online_iter=1
    )

    all_task_ids = list(range(1, num_tasks_cfg + 1))
    task_to_actions = {}
    for i in range(num_tasks_cfg):
        action_names = [blurry_sampler.classes[c] for c in blurry_sampler.disjoint_classes[i]]
        if len(action_names) == 0:
            action_names = [blurry_sampler.classes[c] for c in sorted({full_train_ds.targets[index] for index in blurry_sampler.indices[i]})]
        task_to_actions[i + 1] = ",".join(action_names)

    from clego_cl.task_order import make_task_order
    task_order: List[int] = make_task_order(
        all_task_ids=all_task_ids, num_tasks=args.num_tasks,
        randomize=bool(getattr(args, "randomize_order", False)), seed=int(args.seed),
    )

    save_task_order(os.path.join(args.output_root, "task_order.json"), task_order)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if args.rank_aware_loss:
        models = {"pos": None, "neg": None}
    else:
        models = {"att": None}
    for k in models.keys():
        models[k] = RAAN(args.num_samples, args.attention, args.num_filters, args.input_size).cuda()
    model_uniform = None
    if args.disparity_loss or args.rank_aware_loss:
        model_uniform = RAAN(args.num_samples, attention=False, num_filters=1, input_size=args.input_size).cuda()



    flyprompt_module = None
    if getattr(args, "flyprompt_enabled", False):
        from flyprompt_egoexo import VideoFlyPrompt, FlyPromptWrapper
        flyprompt_module = VideoFlyPrompt(
            num_tasks=num_tasks_cfg, embed_dim=args.input_size, num_frames=args.num_samples, M=5000
        ).cuda()
        for k in models.keys():
            models[k] = FlyPromptWrapper(models[k], flyprompt_module)
        if model_uniform is not None:
            model_uniform = FlyPromptWrapper(model_uniform, flyprompt_module)

    dualprompt_module = None
    if getattr(args, "dualprompt_enabled", False):
        from clego_cl.dualprompt import DualPrompt, DualPromptWrapper
        dualprompt_module = DualPrompt(
            num_tasks=num_tasks_cfg,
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
        ).cuda()
        for k in models.keys():
            models[k] = DualPromptWrapper(models[k], dualprompt_module)
        if model_uniform is not None:
            model_uniform = DualPromptWrapper(model_uniform, dualprompt_module)


    ppcl_adapter_bank = None
    ppcl_router = None
    if getattr(args, "ppcl_enabled", False):
        ppcl_adapter_bank = AdapterBank(input_dim=args.input_size, bottleneck=args.ppcl_adapter_bottleneck, use_layernorm=True).cuda()
        if args.ppcl_router_type == "whitened_subspace":
            ppcl_router = TaskWhitenedSubspaceRouter(M=args.ppcl_router_M, k=args.ppcl_subspace_k, eps=args.ppcl_eps)
        else:
            ppcl_router = TaskSubspaceRouter(M=args.ppcl_router_M, k=args.ppcl_subspace_k, eps=args.ppcl_eps)

        base.ppcl_enabled = True
        base.ppcl_adapter_bank = ppcl_adapter_bank
        base.ppcl_router = ppcl_router
        base.ppcl_topL = args.ppcl_topL
        base.ppcl_gamma = args.ppcl_gamma
        base.ppcl_router_M = args.ppcl_router_M
        base.ppcl_router_type = args.ppcl_router_type

    criterion = torch.nn.MarginRankingLoss(margin=args.m1).cuda()

    # 搜集参数
    attention_params, model_params, prompt_params, seen_params = [], [], [], set()
    def add_params(module):
        for name, param in module.named_parameters():
            if not param.requires_grad or param in seen_params: continue
            seen_params.add(param)
            if "prompt" in name.lower() or "expert" in name.lower():
                prompt_params.append(param)
            elif "att" in name:
                attention_params.append(param)
            else:
                model_params.append(param)

    for m in models.values(): add_params(m)
    if model_uniform is not None: add_params(model_uniform)


    param_groups = [{'params': model_params, 'lr': args.lr, 'weight_decay': 1e-4}]
    if len(prompt_params) > 0:
        param_groups.append({'params': prompt_params, 'lr': args.lr * 100.0, 'weight_decay': 0.0})
        for p in prompt_params:
            if p.requires_grad:
                p.register_hook(lambda grad: torch.clamp(grad, -0.5, 0.5))

    optimizer = torch.optim.AdamW(param_groups)
    if attention_params:
        optimizer_attention = torch.optim.AdamW(attention_params, args.lr * 0.1, weight_decay=1e-4)
    else:
        optimizer_attention = None

    stats = {"benchmark": "CVSD_benchmark", "task_order": task_order, "task_to_actions": {str(k): v for k, v in task_to_actions.items()}, "splits": {"train": {}, "val": {}}}
    rec = ContinualRecorder(task_order=task_order)

    base.l2p_enabled = False

    def build_loader(list_path: str, action_select: str, shuffle: bool) -> torch.utils.data.DataLoader:
        ds = SkillDataSet(args.root_path, list_path, ftr_tmpl="{}_{}.npz", action_select=action_select, use_exo=args.use_exo, exo_root_path=getattr(args, "exo_root_path", None))
        return torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers, pin_memory=True)

    phase = 0
    for t_idx, tid in enumerate(task_order, start=1):
        act_sel = task_to_actions[tid]
        task_dir = os.path.join(args.output_root, f"task_{t_idx:02d}")
        os.makedirs(os.path.join(task_dir, "checkpoints"), exist_ok=True)

        if flyprompt_module is not None:
            flyprompt_module.init_new_expert(t_idx - 1)
            flyprompt_module.current_task = t_idx - 1
        if dualprompt_module is not None:
            dualprompt_module.init_new_expert(t_idx - 1)
            dualprompt_module.set_current_task(t_idx - 1)


        if t_idx > 1:
            print(f"[task {t_idx}] Training prompt and adapter parameters with frozen backbone")
            for m in models.values():
                for name, p in m.named_parameters():
                    if "prompt" not in name.lower() and "expert" not in name.lower():
                        p.requires_grad = False
            if model_uniform is not None:
                for name, p in model_uniform.named_parameters():
                    if "prompt" not in name.lower() and "expert" not in name.lower():
                        p.requires_grad = False
            optimizer.param_groups[0]['lr'] = 0.0
            if optimizer_attention is not None:
                optimizer_attention.param_groups[0]['lr'] = 0.0


        if ppcl_adapter_bank is not None:
            ppcl_adapter_bank.add_task(int(tid), init_from_task=int(task_order[t_idx - 2]) if t_idx >= 2 else None)
            ppcl_adapter_bank.set_current_task(int(tid))
            ppcl_adapter_bank.freeze_all_except(int(tid))
            base.ppcl_adapter_optimizer = torch.optim.AdamW(
                [p for p in ppcl_adapter_bank.get(int(tid)).parameters() if p.requires_grad],
                lr=args.lr * 10.0, weight_decay=1e-4
            )
            base.ppcl_mode = "train"

        blurry_sampler.set_task(t_idx - 1)
        train_loader = torch.utils.data.DataLoader(full_train_ds, batch_size=args.batch_size, sampler=blurry_sampler, num_workers=args.workers, pin_memory=True)
        val_loader = build_loader(args.val_list, act_sel, shuffle=False)

        # 训练循环
        for ep in range(int(args.epochs_per_task)):
            phase = base.train_with_uniform(
                train_loader, models, model_uniform, criterion, optimizer, optimizer_attention,
                epoch=(t_idx - 1) * int(args.epochs_per_task) + ep, phase=phase,
                use_exo=args.use_exo, use_triplet_loss=args.triplet_loss, use_RN=args.relation_network,
            )

        # 训练结束：分别更新双重路由器
        if flyprompt_module is not None:
            print(f"Updating the FlyPrompt router")
            flyprompt_module.eval()
            flyprompt_module.collect_features(build_loader(args.train_list, act_sel, shuffle=False), t_idx - 1, torch.device('cuda'))

        if ppcl_router is not None:
            print(f"Updating the adapter router")
            torch.set_grad_enabled(False)
            ppcl_router.fit_from_loader(task_id=int(tid), loader=build_loader(args.train_list, act_sel, shuffle=False), device="cpu", verbose=False)
            torch.set_grad_enabled(True)

        # 推理阶段
        if base.ppcl_enabled: base.ppcl_mode = "infer"

        seen = task_order[:t_idx]
        per_task_values, weights = {}, {}
        for j_tid in seen:
            if flyprompt_module is not None:
                flyprompt_module.current_task = int(j_tid) - 1
                flyprompt_module.oracle_mode = False
            if dualprompt_module is not None and bool(getattr(args, "dualprompt_use_task_id_eval", False)):
                dualprompt_module.set_current_task(int(j_tid) - 1)

            j_loader = build_loader(args.val_list, task_to_actions[j_tid], shuffle=False)
            weights[j_tid] = float(len(j_loader.dataset))
            per_task_values[j_tid] = float("nan") if len(j_loader.dataset) == 0 else float(base.validate(j_loader, models, criterion, epoch=0, use_exo=args.use_exo, use_RN=args.relation_network))

        import json
        with open(os.path.join(task_dir, "metrics_task_end.json"), "w", encoding="utf-8") as f:
            json.dump({"metrics": {"ranking_acc": {str(k): float(v) for k, v in per_task_values.items()}}}, f, indent=2)

        rec.update_after_task(t_idx=t_idx, metrics={"ranking_acc": per_task_values}, weights=weights)
        rec.save(args.output_root)
        save_task_stats(args.output_root, stats)

if __name__ == "__main__":
    main()
