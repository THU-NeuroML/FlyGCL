import argparse
import os
import sys
import time
from typing import Dict, List
from models.clip_model2 import baseline as CAT
import numpy as np
import torch
import torch.nn.functional as F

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
from CVSD_benchmark.task_router import (
    TaskKMeansRouter, TaskOracleRouter, TaskRandomRouter,
    TaskSubspaceRouter, TaskWhitenedSubspaceRouter, TaskMeanCosineRouter, extract_r
)


import clego_cl.ppcl as original_ppcl
import CVSD_benchmark.task_router as original_router

old_extract_r = original_ppcl.extract_r

def enhanced_extract_r(*args, **kwargs):
    r = old_extract_r(*args, **kwargs)
    return F.normalize(r, p=2, dim=-1)

original_ppcl.extract_r = enhanced_extract_r
original_router.extract_r = enhanced_extract_r


def main() -> None:
    cfg_path, remaining = split_argv_config(sys.argv[1:])
    parser = argparse.ArgumentParser(parents=[base_parser], add_help=False, conflict_handler='resolve')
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
    p.add_argument("--continual_algorithm_buffer_ratio", type=float, default=0.2)
    p.add_argument("--continual_algorithm_replay_batch_ratio", type=float, default=0.2)
    p.add_argument("--continual_algorithm_distill_alpha", type=float, default=0.5)
    p.add_argument("--ewc_lambda", type=float, default=1e-2)
    p.add_argument("--ewc_gamma", type=float, default=1.0)
    p.add_argument("--ewc_fisher_batches", type=int, default=50)
    p.add_argument("--lwf_alpha", type=float, default=0.5)

    p.add_argument("--flyprompt_enabled", action="store_true", default=False)
    p.add_argument("--ppcl_enabled", action="store_true", default=False)
    p.add_argument("--ppcl_router_type", type=str, default="subspace")
    p.add_argument("--ppcl_router_M", type=int, default=1)
    p.add_argument("--ppcl_subspace_k", type=int, default=32)
    p.add_argument("--ppcl_topL", type=int, default=2)
    p.add_argument("--ppcl_gamma", type=float, default=15.0)
    p.add_argument("--ppcl_eps", type=float, default=1e-6)
    p.add_argument("--ppcl_adapter_bottleneck", type=int, default=64)
    p.add_argument("--ppcl_train_raan_after_task1", action="store_true", default=False)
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

    save_task_order(os.path.join(args.output_root, "task_order.json"), task_order)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if args.rank_aware_loss: models = {"pos": None, "neg": None}
    else: models = {"att": None}


    effective_num_frames = args.num_samples

    for k in models.keys():
        models[k] = CAT(num_class=12, num_clip=effective_num_frames, dim_embedding=args.input_size,
                        feature_encoder='clip', use_TE=True, use_SeqAlign=True).cuda()

    model_uniform = None
    if getattr(args, 'disparity_loss', False) or getattr(args, 'rank_aware_loss', False):
        model_uniform = CAT(num_class=12, num_clip=effective_num_frames, dim_embedding=args.input_size,
                            feature_encoder='clip', use_TE=True, use_SeqAlign=True).cuda()


    flyprompt_module = None
    if getattr(args, "flyprompt_enabled", False):
        from flyprompt_egoexo import VideoFlyPrompt, FlyPromptWrapper
        flyprompt_module = VideoFlyPrompt(
            num_tasks=num_tasks_cfg, embed_dim=args.input_size, num_frames=effective_num_frames, M=5000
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
            num_frames=effective_num_frames,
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
        elif args.ppcl_router_type == "mean_cosine":
            ppcl_router = TaskMeanCosineRouter(M=args.ppcl_router_M, eps=args.ppcl_eps, normalize=True)
        else:
            ppcl_router = TaskSubspaceRouter(M=args.ppcl_router_M, k=args.ppcl_subspace_k, eps=args.ppcl_eps)

        base.ppcl_enabled = True
        base.ppcl_adapter_bank = ppcl_adapter_bank
        base.ppcl_router = ppcl_router
        base.ppcl_topL = args.ppcl_topL
        base.ppcl_gamma = args.ppcl_gamma
        base.ppcl_router_M = args.ppcl_router_M
        base.ppcl_router_type = args.ppcl_router_type

    algo = build_continual_algorithm(
        algo_name=getattr(args, "continual_algorithm", "none"),
        buffer_ratio=getattr(args, "continual_algorithm_buffer_ratio", 0.2),
        replay_batch_ratio=getattr(args, "continual_algorithm_replay_batch_ratio", 0.2),
        distill_alpha=getattr(args, "continual_algorithm_distill_alpha", 0.5),
        ewc_lambda=getattr(args, "ewc_lambda", 1e-2), ewc_gamma=getattr(args, "ewc_gamma", 1.0),
        ewc_fisher_batches=getattr(args, "ewc_fisher_batches", 50),
        lwf_alpha=getattr(args, "lwf_alpha", 0.5), seed=int(getattr(args, "seed", 42))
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

    criterion = torch.nn.CrossEntropyLoss().cuda()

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


    param_groups = [{'params': model_params, 'lr': args.lr, 'weight_decay': 5e-4}]
    if len(prompt_params) > 0:
        param_groups.append({'params': prompt_params, 'lr': args.lr * 100.0, 'weight_decay': 0.0})

    optimizer = torch.optim.AdamW(param_groups)
    if attention_params:
        optimizer_attention = torch.optim.AdamW(attention_params, args.lr * 0.1, weight_decay=1e-4)
    else:
        optimizer_attention = None

    stats = {"benchmark": "CVSD_benchmark", "task_order": task_order, "task_to_actions": {str(k): v for k, v in task_to_actions.items()}, "splits": {"train": {}, "val": {}}}
    rec = ContinualRecorder(task_order=task_order)
    base.l2p_enabled = False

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


    class AdaptedLoader:
        def __init__(self, loader, use_exo):
            self.loader = loader
            self.use_exo = use_exo
        def __iter__(self):
            old_mode = base.ppcl_mode
            base.ppcl_mode = "infer"
            with torch.no_grad():
                for batch in self.loader:
                    new_batch = list(batch) # 动态转为可修改的 List，完全保留所有冗余元素
                    if self.use_exo:
                        in1, in2, exo = new_batch[0].cuda(), new_batch[1].cuda(), new_batch[2].cuda()
                        in1, in2, exo = base._ppcl_apply_infer_pair(in1, in2, x_exo=exo)
                        new_batch[0], new_batch[1], new_batch[2] = in1, in2, exo
                    else:
                        in1, in2 = new_batch[0].cuda(), new_batch[1].cuda()
                        in1, in2, _ = base._ppcl_apply_infer_pair(in1, in2)
                        new_batch[0], new_batch[1] = in1, in2
                    yield tuple(new_batch) # 重组为 Tuple 返回给 FlyPrompt
            base.ppcl_mode = old_mode
        def __len__(self):
            return len(self.loader)
        @property
        def dataset(self):
            return self.loader.dataset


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

        if ppcl_adapter_bank is not None:
            ppcl_adapter_bank.add_task(int(tid), init_from_task=int(task_order[t_idx - 2]) if t_idx >= 2 else None)
            ppcl_adapter_bank.set_current_task(int(tid))
            ppcl_adapter_bank.freeze_all_except(int(tid))

            base.ppcl_adapter_optimizer = torch.optim.AdamW(
                [p for p in ppcl_adapter_bank.get(int(tid)).parameters() if p.requires_grad],
                lr=args.lr * 100.0, weight_decay=1e-4
            )
            base.ppcl_mode = "train"


        for m in models.values():
            for p in m.parameters(): p.requires_grad = True

        blurry_sampler.set_task(t_idx - 1)
        train_loader = torch.utils.data.DataLoader(full_train_ds, batch_size=args.batch_size, sampler=blurry_sampler, num_workers=args.workers, pin_memory=True)


        for ep in range(int(args.epochs_per_task)):
            phase = base.train_with_uniform(
                train_loader, models, model_uniform, criterion, optimizer, optimizer_attention,
                epoch=(t_idx - 1) * int(args.epochs_per_task) + ep, phase=phase,
                use_exo=args.use_exo, use_triplet_loss=args.triplet_loss, use_RN=args.relation_network,
            )


        if ppcl_router is not None:
            torch.set_grad_enabled(False)
            ppcl_router.fit_from_loader(task_id=int(tid), loader=build_loader(args.train_list, act_sel, shuffle=False), device="cpu", verbose=False)
            torch.set_grad_enabled(True)

        if flyprompt_module is not None:
            flyprompt_module.eval()
            wrapped_loader = AdaptedLoader(build_loader(args.train_list, act_sel, shuffle=False), args.use_exo)
            flyprompt_module.collect_features(wrapped_loader, t_idx - 1, torch.device('cuda'))


        if algo is not None:
            aname = str(getattr(algo, "name", "")).strip().lower()
            clean_train_loader = build_loader(args.train_list, act_sel, shuffle=False)
            if aname == "ewc":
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
                algo.update_fisher_from_loader(loader=clean_train_loader, loss_fn=_ewc_loss_from_batch, max_batches=args.ewc_fisher_batches)
            elif hasattr(algo, "capacity") and algo.capacity > 0:
                def _distill_target_fn(batch_in, _):
                    if args.use_exo:
                        in1, in2, exo_in, _ = batch_in
                    else:
                        in1, in2, _ = batch_in
                        exo_in = None
                    x1, x2 = in1.cuda(), in2.cuda()
                    out1_all, out2_all = None, None
                    for k in models.keys():
                        if args.use_exo and exo_in is not None:
                            x_exo = exo_in.cuda(non_blocking=True)
                            bs = x1.size(0)
                            o1_c = models[k](torch.cat([x1, x_exo], dim=0))[0]
                            o2_c = models[k](torch.cat([x2, x_exo], dim=0))[0]
                            o1 = (o1_c[:bs] + o1_c[bs:]) / 2.0
                            o2 = (o2_c[:bs] + o2_c[bs:]) / 2.0
                        else:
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

        if base.ppcl_enabled: base.ppcl_mode = "infer"

        seen = task_order[:t_idx]
        per_task_mAP, per_task_rank1, per_task_auc, per_task_cls = {}, {}, {}, {}
        weights = {}

        joint_actions = ",".join([task_to_actions[j_tid] for j_tid in seen])

        for j_tid in seen:
            if flyprompt_module is not None:
                flyprompt_module.current_task = int(j_tid) - 1
                flyprompt_module.oracle_mode = False
            if dualprompt_module is not None and bool(getattr(args, "dualprompt_use_task_id_eval", False)):
                dualprompt_module.set_current_task(int(j_tid) - 1)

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

        import json
        with open(os.path.join(task_dir, "metrics_task_end.json"), "w", encoding="utf-8") as f:
            json.dump({"metrics": {"mAP": {str(k): float(v) for k, v in per_task_mAP.items()},
                                  "Rank-1": {str(k): float(v) for k, v in per_task_rank1.items()},
                                  "AUC": {str(k): float(v) for k, v in per_task_auc.items()},
                                  "Cls_Acc": {str(k): float(v) for k, v in per_task_cls.items()}}}, f, indent=2)

        rec.update_after_task(t_idx=t_idx, metrics={"mAP": per_task_mAP, "Rank-1": per_task_rank1, "AUC": per_task_auc, "Cls_Acc": per_task_cls}, weights=weights)
        rec.save(args.output_root)
        save_task_stats(args.output_root, stats)

if __name__ == "__main__":
    main()
