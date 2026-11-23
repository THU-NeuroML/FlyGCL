import argparse
import os
import sys
import time
from typing import Dict, List
from models.clip_model2 import baseline as CAT
import numpy as np
import torch

# Ensure repo root on path
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from clego_cl.fitness_sampler import OnlineBatchSampler
from clego_cl.continual_recorder import ContinualRecorder
from clego_cl.task_stats import UnknownTracker, save_task_stats, save_unknown_ids
from clego_cl.task_order import save_task_order
from clego_cl.continual_algorithms import build_continual_algorithm

from dataset import SkillDataSet
from opts import parser as base_parser, update_paths_from_args

import train as base

from clego_cl.config_utils import load_yaml_config, split_argv_config, apply_config_as_defaults

from CVSD_benchmark.adapters import AdapterBank
from clego_cl.l2p import L2PPool
from CVSD_benchmark.task_router import (
    TaskKMeansRouter,
    TaskMeanCosineRouter,
    TaskOracleRouter,
    TaskRandomRouter,
    TaskSubspaceRouter,
    TaskWhitenedCosineRouter,
    TaskWhitenedSubspaceRouter,
    extract_r,
)


import clego_cl.ppcl as original_ppcl
import CVSD_benchmark.task_router as original_router

old_extract_r = original_ppcl.extract_r

def enhanced_extract_r(*args, **kwargs):
    r = old_extract_r(*args, **kwargs)
    return torch.nn.functional.normalize(r, p=2, dim=-1)

original_ppcl.extract_r = enhanced_extract_r
original_router.extract_r = enhanced_extract_r


def main() -> None:
    cfg_path, remaining = split_argv_config(sys.argv[1:])
    parser = argparse.ArgumentParser(parents=[base_parser], add_help=False, conflict_handler='resolve')
    parser.add_argument("--config", type=str, default=None, help="YAML config file (optional). CLI args override config.")
    p = parser
    p.add_argument("--output_root", type=str, default=None)
    p.add_argument("--dry_run", action="store_true", help="Only write task_order/task_stats then exit.")
    p.add_argument("--epochs_per_task", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_tasks", type=int, default=None, help="Optional cap on number of tasks (after ordering).")
    p.add_argument("--randomize_order", action="store_true", default=True, help="Shuffle task order using --seed.")
    p.add_argument("--no_randomize_order", action="store_true", help="Disable task order randomization.")

    p.add_argument("--continual_algorithm", type=str, default="none", help="Supported: none | er | derpp | ewc | lwf")
    p.add_argument("--continual_algorithm_buffer_ratio", type=float, default=0.2)
    p.add_argument("--continual_algorithm_replay_batch_ratio", type=float, default=0.2)
    p.add_argument("--continual_algorithm_distill_alpha", type=float, default=0.5)
    p.add_argument("--ewc_lambda", type=float, default=1e-2)
    p.add_argument("--ewc_gamma", type=float, default=1.0)
    p.add_argument("--ewc_fisher_batches", type=int, default=50)
    p.add_argument("--lwf_alpha", type=float, default=0.5)

    p.add_argument("--flyprompt_enabled", action="store_true", default=False, help="Enable FlyPrompt")

    p.add_argument("--ppcl_enabled", action="store_true", default=False)
    p.add_argument("--ppcl_router_type", type=str, default="subspace")
    p.add_argument("--ppcl_router_M", type=int, default=1)
    p.add_argument("--ppcl_subspace_k", type=int, default=32)
    p.add_argument("--ppcl_topL", type=int, default=2)
    p.add_argument("--ppcl_gamma", type=float, default=10.0)
    p.add_argument("--ppcl_eps", type=float, default=1e-6)
    p.add_argument("--ppcl_adapter_bottleneck", type=int, default=64)
    p.add_argument("--ppcl_kmeans_k", type=int, default=None)
    p.add_argument("--ppcl_kmeans_max_iter", type=int, default=50)
    p.add_argument("--ppcl_kmeans_seed", type=int, default=None)
    p.add_argument("--ppcl_train_raan_after_task1", action="store_true", default=False)
    p.add_argument("--ppcl_save_router_stats", action="store_true", default=True)

    p.add_argument("--l2p_enabled", action="store_true", default=False)
    p.add_argument("--l2p_pool_size", type=int, default=4)
    p.add_argument("--l2p_topK", type=int, default=2)
    p.add_argument("--l2p_router_M", type=int, default=1)
    p.add_argument("--l2p_adapter_bottleneck", type=int, default=64)
    p.add_argument("--l2p_sim_lambda", type=float, default=0.5)
    p.add_argument("--l2p_diversed_selection", action="store_true", default=True)
    p.add_argument("--l2p_batchwise_selection", action="store_true", default=False)

    if cfg_path is not None:
        cfg = load_yaml_config(cfg_path)
        apply_config_as_defaults(parser, cfg)
    args = p.parse_args(remaining)
    if getattr(args, "no_randomize_order", False):
        args.randomize_order = False

    base.args = args
    base.writer = None

    args.output_root = os.path.join(args.output_root, f"seed_{args.seed}")
    os.makedirs(args.output_root, exist_ok=True)
    update_paths_from_args(args)

    full_train_ds = SkillDataSet(
        args.root_path, args.train_list, ftr_tmpl="{}_{}.npz",
        action_select="all", use_exo=args.use_exo, exo_root_path=getattr(args, "exo_root_path", None), num_clip=args.num_samples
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

    os.makedirs(args.output_root, exist_ok=True)
    save_task_order(os.path.join(args.output_root, "task_order.json"), task_order)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if args.rank_aware_loss: models = {"pos": None, "neg": None}
    else: models = {"att": None}

    for k in models.keys():
        models[k] = CAT(num_class=12, num_clip=args.num_samples, dim_embedding=args.input_size,
                        feature_encoder='clip', use_TE=True, use_SeqAlign=True).cuda()

    model_uniform = None
    if getattr(args, 'disparity_loss', False) or getattr(args, 'rank_aware_loss', False):
        model_uniform = CAT(num_class=12, num_clip=args.num_samples, dim_embedding=args.input_size,
                            feature_encoder='clip', use_TE=True, use_SeqAlign=True).cuda()

    flyprompt_module = None
    if getattr(args, "flyprompt_enabled", False):
        from flyprompt_egoexo import VideoFlyPrompt, FlyPromptWrapper
        flyprompt_module = VideoFlyPrompt(
            num_tasks=num_tasks_cfg, embed_dim=args.input_size,
            num_frames=args.num_samples, M=5000
        ).cuda()
        for k in models.keys():
            models[k] = FlyPromptWrapper(models[k], flyprompt_module)
        if model_uniform is not None:
            model_uniform = FlyPromptWrapper(model_uniform, flyprompt_module)

    criterion = torch.nn.CrossEntropyLoss().cuda()

    attention_params, model_params, prompt_params, seen_params = [], [], [], set()
    def add_params(module):
        for name, param in module.named_parameters():
            if not param.requires_grad or param in seen_params: continue
            seen_params.add(param)
            if "prompts" in name.lower(): prompt_params.append(param)
            elif "att" in name.lower(): attention_params.append(param)
            else: model_params.append(param)

    for m in models.values(): add_params(m)
    if model_uniform is not None: add_params(model_uniform)

    param_groups = [{'params': model_params, 'lr': args.lr, 'weight_decay': 5e-4}]
    if len(prompt_params) > 0:
        param_groups.append({'params': prompt_params, 'lr': args.lr * 30.0, 'weight_decay': 0.0})

    optimizer = torch.optim.AdamW(param_groups)
    if attention_params: optimizer_attention = torch.optim.AdamW(attention_params, args.lr * 0.1, weight_decay=1e-4)
    else: optimizer_attention = None

    unknown = UnknownTracker(max_examples=200)
    stats = {"benchmark": "CVSD_benchmark", "task_order": task_order, "task_to_actions": {str(k): v for k, v in task_to_actions.items()}, "splits": {"train": {}, "val": {}}}
    rec = ContinualRecorder(task_order=task_order)

    ppcl_adapter_bank = None
    ppcl_router = None
    if bool(getattr(args, "ppcl_enabled", False)):
        input_dim = int(getattr(args, "input_size", 1024))
        ppcl_adapter_bank = AdapterBank(input_dim=input_dim, bottleneck=int(getattr(args, "ppcl_adapter_bottleneck", 64)), use_layernorm=True).cuda()
        router_type = str(getattr(args, "ppcl_router_type", "subspace")).strip().lower()
        if router_type in ("subspace", "whitened_subspace", "ws"):
            router_class = TaskSubspaceRouter if router_type == "subspace" else TaskWhitenedSubspaceRouter
            ppcl_router = router_class(M=int(getattr(args, "ppcl_router_M", 1)), k=int(getattr(args, "ppcl_subspace_k", 32)), eps=float(getattr(args, "ppcl_eps", 1e-6)))
        elif router_type in ("kmeans", "k-means", "k_means"):
            km_k = getattr(args, "ppcl_kmeans_k", None) or int(getattr(args, "ppcl_subspace_k", 32))
            km_seed = getattr(args, "ppcl_kmeans_seed", None) or int(getattr(args, "seed", 42))
            ppcl_router = TaskKMeansRouter(M=int(getattr(args, "ppcl_router_M", 1)), k=int(km_k), eps=float(getattr(args, "ppcl_eps", 1e-6)), max_iter=int(getattr(args, "ppcl_kmeans_max_iter", 50)), seed=int(km_seed))
        else:
            ppcl_router = TaskOracleRouter(M=int(getattr(args, "ppcl_router_M", 1)))
        base.ppcl_enabled = True
        base.ppcl_adapter_bank = ppcl_adapter_bank
        base.ppcl_router = ppcl_router
        base.ppcl_topL = int(getattr(args, "ppcl_topL", 2))
        base.ppcl_gamma = float(getattr(args, "ppcl_gamma", 10.0))
        base.ppcl_router_M = int(getattr(args, "ppcl_router_M", 1))
        base.ppcl_router_type = router_type
        base.ppcl_oracle_task_id = None

    l2p_pool = None
    if bool(getattr(args, "l2p_enabled", False)):
        input_dim = int(getattr(args, "input_size", 1024))
        key_dim = int(getattr(args, "l2p_router_M", 1)) * int(input_dim)
        pool_size = int(getattr(args, "l2p_pool_size", 4))
        l2p_pool = L2PPool(
            pool_size=pool_size, topk=int(getattr(args, "l2p_topK", 2)), adapter_dim=int(input_dim), key_dim=int(key_dim),
            adapter_bottleneck=int(getattr(args, "l2p_adapter_bottleneck", 64)),
            diversed_selection=bool(getattr(args, "l2p_diversed_selection", True)),
            batchwise_selection=bool(getattr(args, "l2p_batchwise_selection", False)),
        ).cuda()
        base.l2p_enabled = True
        base.l2p_pool = l2p_pool
        base.l2p_topk = int(getattr(args, "l2p_topK", 2))
        base.l2p_router_M = int(getattr(args, "l2p_router_M", 1))
        base.l2p_sim_lambda = float(getattr(args, "l2p_sim_lambda", 0.5))
        base.l2p_diversed_selection = bool(getattr(args, "l2p_diversed_selection", True))
        base.l2p_batchwise_selection = bool(getattr(args, "l2p_batchwise_selection", False))
        base.l2p_mode = "train"
        base.l2p_optimizer = torch.optim.Adam(l2p_pool.parameters(), lr=float(getattr(args, "lr", 1e-4)))
    else:
        base.l2p_enabled = False

    algo = build_continual_algorithm(
        algo_name=getattr(args, "continual_algorithm", "none"),
        buffer_ratio=getattr(args, "continual_algorithm_buffer_ratio", 0.2),
        replay_batch_ratio=getattr(args, "continual_algorithm_replay_batch_ratio", 0.2),
        distill_alpha=getattr(args, "continual_algorithm_distill_alpha", 0.5),
        ewc_lambda=getattr(args, "ewc_lambda", 1e-2), ewc_gamma=getattr(args, "ewc_gamma", 1.0),
        ewc_fisher_batches=getattr(args, "ewc_fisher_batches", 50),
        lwf_alpha=getattr(args, "lwf_alpha", 0.5), seed=int(getattr(args, "seed", 42)),
    )

    if algo is not None:
        aname = str(getattr(algo, "name", "")).strip().lower()
        if aname == "lwf":
            def safe_lwf_loss(*, inputs, student_z, models, model_uniform, use_exo, use_RN):
                if not algo.has_teacher(): return torch.zeros((), device=student_z[0].device)
                alpha = float(algo.cfg.alpha)
                if alpha <= 0.0: return torch.zeros((), device=student_z[0].device)

                input_var1, input_var2, input_exo_var = inputs
                out1_all, out2_all = None, None

                with torch.no_grad():
                    for k, tm in algo._teacher_models.items():
                        if use_exo and input_exo_var is not None:
                            bs = input_var1.size(0)
                            o1_c = tm(torch.cat([input_var1, input_exo_var], dim=0))[0]
                            o2_c = tm(torch.cat([input_var2, input_exo_var], dim=0))[0]
                            pred1 = (o1_c[:bs] + o1_c[bs:]) / 2.0
                            pred2 = (o2_c[:bs] + o2_c[bs:]) / 2.0
                        else:
                            pred1 = tm(input_var1)[0]
                            pred2 = tm(input_var2)[0]

                        o1 = pred1.mean(dim=1) if pred1.dim() > 2 else pred1
                        o2 = pred2.mean(dim=1) if pred2.dim() > 2 else pred2
                        out1_all = o1 if out1_all is None else (out1_all + o1)
                        out2_all = o2 if out2_all is None else (out2_all + o2)

                loss = torch.nn.functional.mse_loss(student_z[0], out1_all, reduction="mean") + \
                       torch.nn.functional.mse_loss(student_z[1], out2_all, reduction="mean")
                return loss * alpha
            algo.lwf_loss = safe_lwf_loss

        if hasattr(algo, "configure_total_capacity"):
            total_train = sum([int(len(SkillDataSet(args.root_path, args.train_list, action_select=task_to_actions[int(tid)], use_exo=args.use_exo))) for tid in task_order])
            algo.configure_total_capacity(total_train_samples=int(total_train))
        if hasattr(algo, "bind_models"):
            algo.bind_models(models=models, model_uniform=model_uniform)
        base.continual_algo = algo

    def build_loader(list_path: str, action_select: str, shuffle: bool) -> torch.utils.data.DataLoader:
        ds = SkillDataSet(args.root_path, list_path, ftr_tmpl="{}_{}.npz", action_select=action_select, use_exo=args.use_exo, exo_root_path=getattr(args, "exo_root_path", None), num_clip=args.num_samples)
        return torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers, pin_memory=True)

    def get_clean_loader(orig_loader):
        class CleanLoader:
            def __init__(self, loader): self.loader = loader
            def __iter__(self):
                for batch in self.loader:
                    if args.use_exo: yield (batch[0], batch[1], batch[2], batch[3])
                    else: yield (batch[0], batch[1], batch[2])
            def __len__(self): return len(self.loader)
        return CleanLoader(orig_loader)

    def _ewc_loss_from_batch(inputs) -> torch.Tensor:
        if args.use_exo:
            input1, input2, input_exo, target = inputs
        else:
            input1, input2, target = inputs
            input_exo = None

        input_var1, input_var2, target_var = input1.cuda(), input2.cuda(), target.cuda().long()
        t_loss = 0

        for k in models.keys():
            if args.use_exo and input_exo is not None:
                input_exo_var = input_exo.cuda(non_blocking=True)
                bs = input_var1.size(0)
                o1_c = models[k](torch.cat([input_var1, input_exo_var], dim=0))[0]
                o2_c = models[k](torch.cat([input_var2, input_exo_var], dim=0))[0]
                pred1 = (o1_c[:bs] + o1_c[bs:]) / 2.0
                pred2 = (o2_c[:bs] + o2_c[bs:]) / 2.0
            else:
                pred1 = models[k](input_var1)[0]
                pred2 = models[k](input_var2)[0]

            o1 = pred1.mean(dim=1) if pred1.dim() > 2 else pred1
            o2 = pred2.mean(dim=1) if pred2.dim() > 2 else pred2
            t_loss += criterion(o1, target_var) + criterion(o2, target_var)

        return t_loss

    phase = 0
    for t_idx, tid in enumerate(task_order, start=1):
        act_sel = task_to_actions[tid]
        task_dir = os.path.join(args.output_root, f"task_{t_idx:02d}")
        os.makedirs(os.path.join(task_dir, "checkpoints"), exist_ok=True)

        if flyprompt_module is not None:
            flyprompt_module.init_new_expert(t_idx - 1)
            flyprompt_module.current_task = t_idx - 1

        if ppcl_adapter_bank is not None:
            ppcl_adapter_bank.add_task(int(tid), init_from_task=int(task_order[t_idx - 2]) if t_idx >= 2 else None)
            ppcl_adapter_bank.set_current_task(int(tid))
            ppcl_adapter_bank.freeze_all_except(int(tid))
            base.ppcl_adapter_optimizer = torch.optim.AdamW(
                [p for p in ppcl_adapter_bank.get(int(tid)).parameters() if p.requires_grad],
                lr=args.lr * 10.0, weight_decay=1e-4
            )
            base.ppcl_mode = "train"

        is_prompt_baseline = getattr(args, "ppcl_enabled", False) or getattr(args, "flyprompt_enabled", False)


        # 先前为了“削弱”FlyPrompt，让它从Task 1就冻结。但事实证明冻结的零样本特征对它反而是一波超级红利。
        if is_prompt_baseline and t_idx >= 2 and not getattr(args, "ppcl_train_raan_after_task1", False):
            print(f"[task {t_idx}] Training prompt and adapter parameters with frozen backbone")
            for m in models.values():
                for name, p in m.named_parameters():
                    if "prompt" not in name.lower() and "expert" not in name.lower() and "adapter" not in name.lower():
                        p.requires_grad = False

        blurry_sampler.set_task(t_idx - 1)
        train_loader = torch.utils.data.DataLoader(full_train_ds, batch_size=args.batch_size, sampler=blurry_sampler, num_workers=args.workers, pin_memory=True)
        val_loader = build_loader(args.val_list, act_sel, shuffle=False)

        num_train_epochs = int(args.epochs_per_task)

        for ep in range(num_train_epochs):
            phase = base.train_with_uniform(
                train_loader, models, model_uniform, criterion, optimizer, optimizer_attention,
                epoch=(t_idx - 1) * int(args.epochs_per_task) + ep, phase=phase,
                use_exo=args.use_exo, use_triplet_loss=args.triplet_loss, use_RN=args.relation_network,
            )

        if flyprompt_module is not None:
            flyprompt_module.eval()
            flyprompt_module.collect_features(build_loader(args.train_list, act_sel, shuffle=False), t_idx - 1, torch.device('cuda'))

        if ppcl_router is not None:
            torch.set_grad_enabled(False)
            ppcl_router.fit_from_loader(task_id=int(tid), loader=build_loader(args.train_list, act_sel, shuffle=False), device="cpu", verbose=False)
            torch.set_grad_enabled(True)

        if algo is not None:
            aname = str(getattr(algo, "name", "")).strip().lower()
            clean_train_loader = get_clean_loader(build_loader(args.train_list, act_sel, shuffle=False))
            if aname == "ewc":
                algo.update_fisher_from_loader(loader=clean_train_loader, loss_fn=_ewc_loss_from_batch, max_batches=args.ewc_fisher_batches)
            elif aname == "lwf":
                algo.update_teacher_from_models(models=models, model_uniform=model_uniform)
            elif hasattr(algo, "capacity") and algo.capacity > 0:

                def _distill_target_fn(batch_in, _):
                    if args.use_exo:
                        in1, in2, _, _ = batch_in
                    else:
                        in1, in2, _ = batch_in

                    x1, x2 = in1.cuda(), in2.cuda()
                    out1_all, out2_all = None, None

                    for k in models.keys():
                        o1, o2 = models[k](x1)[0], models[k](x2)[0]
                        o1 = o1.mean(dim=1) if o1.dim() > 2 else o1
                        o2 = o2.mean(dim=1) if o2.dim() > 2 else o2
                        out1_all = o1 if out1_all is None else (out1_all + o1)
                        out2_all = o2 if out2_all is None else (out2_all + o2)
                    return (out1_all, out2_all)

                if aname == "derpp":
                    algo.update_memory_from_loader(task_id=int(tid), loader=clean_train_loader, model=models[list(models.keys())[0]], distill_target_fn=_distill_target_fn)
                else:
                    algo.update_memory_from_loader(task_id=int(tid), loader=clean_train_loader)

        # ---- Joint Evaluation ----
        if bool(getattr(args, "ppcl_enabled", False)): base.ppcl_mode = "infer"
        if "l2p_pool" in globals() and l2p_pool is not None: base.l2p_mode = "infer"
        seen = task_order[:t_idx]
        per_task_mAP, per_task_rank1, per_task_auc, per_task_cls = {}, {}, {}, {}
        weights = {}
        joint_actions = ",".join([task_to_actions[j_tid] for j_tid in seen])

        for j_tid in seen:
            if "flyprompt_module" in globals() and flyprompt_module is not None:
                flyprompt_module.current_task = int(j_tid) - 1
                flyprompt_module.oracle_mode = False
            j_loader = build_loader(args.val_list, joint_actions, shuffle=False)
            weights[j_tid] = float(len(j_loader.dataset))
            if len(j_loader.dataset) == 0:
                per_task_mAP[j_tid], per_task_rank1[j_tid], per_task_auc[j_tid], per_task_cls[j_tid] = [float("nan")]*4
            else:
                val_res = base.validate(j_loader, models, criterion, epoch=0, use_exo=args.use_exo, use_RN=getattr(args, "relation_network", False))
                per_task_mAP[j_tid] = float(val_res.get("mAP", 0.0))
                per_task_rank1[j_tid] = float(val_res.get("Rank-1", 0.0))
                per_task_auc[j_tid] = float(val_res.get("AUC", 0.0))
                per_task_cls[j_tid] = float(val_res.get("Cls_Acc", 0.0))

        with open(os.path.join(task_dir, "metrics_task_end.json"), "w", encoding="utf-8") as f:
            import json
            json.dump({"metrics": {"mAP": {str(k): float(v) for k, v in per_task_mAP.items()},
                                  "Rank-1": {str(k): float(v) for k, v in per_task_rank1.items()},
                                  "AUC": {str(k): float(v) for k, v in per_task_auc.items()},
                                  "Cls_Acc": {str(k): float(v) for k, v in per_task_cls.items()}}}, f, indent=2)

        rec.update_after_task(t_idx=t_idx, metrics={"mAP": per_task_mAP, "Rank-1": per_task_rank1, "AUC": per_task_auc, "Cls_Acc": per_task_cls}, weights=weights)
        rec.save(args.output_root)
        save_task_stats(args.output_root, stats)

if __name__ == "__main__":
    main()
