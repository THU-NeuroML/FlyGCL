import argparse
import os
import sys
import time
from typing import Dict, List
import numpy as np
import torch
import torch.nn.functional as F
import types

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from models.model import GEVModel
from clego_cl.fitness_sampler import OnlineBatchSampler
from clego_cl.continual_recorder import ContinualRecorder
from clego_cl.task_stats import UnknownTracker, save_task_stats, save_unknown_ids
from clego_cl.task_order import save_task_order
from clego_cl.continual_algorithms import build_continual_algorithm


# 适配 GEV 任务 Dictionary 数据流，防止底层 Buffer 和 Collate 崩溃

import clego_cl.continual_algorithms.utils as cl_utils
import clego_cl.continual_algorithms.er as er_mod
try:
    import clego_cl.continual_algorithms.derpp as derpp_mod
except ImportError:
    derpp_mod = None

old_split = cl_utils.split_batch_to_samples

def enhanced_split(batch):
    if isinstance(batch, dict):
        bs = next((v.size(0) for v in batch.values() if hasattr(v, 'size')), 1)
        samples = []
        for i in range(bs):
            sample = {}
            for k, v in batch.items():
                if hasattr(v, '__getitem__') and not isinstance(v, str) and len(v) == bs:
                    sample[k] = v[i].cpu() if hasattr(v[i], 'cpu') else v[i]
                else:
                    sample[k] = v
            samples.append(sample)
        return samples
    elif isinstance(batch, (tuple, list)):
        bs = batch[0].size(0) if hasattr(batch[0], 'size') else len(batch[0])
        samples = []
        for i in range(bs):
            samples.append(tuple(item[i].cpu() if hasattr(item[i], 'cpu') else item[i] for item in batch))
        return samples
    return old_split(batch)

old_collate = cl_utils.collate_samples
def enhanced_collate(samples):
    if len(samples) > 0 and isinstance(samples[0], dict):
        from torch.utils.data.dataloader import default_collate
        return default_collate(samples)
    return old_collate(samples)

cl_utils.split_batch_to_samples = enhanced_split
cl_utils.collate_samples = enhanced_collate
er_mod.split_batch_to_samples = enhanced_split
if derpp_mod is not None:
    derpp_mod.split_batch_to_samples = enhanced_split


from dataset import GEVDataSet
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

    text_feat_path = args.text_feat_path
    gev_label_path = args.gev_label_path

    full_train_ds = GEVDataSet(
        args.root_path, text_feat_path, gev_label_path, list_file=args.train_list,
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

    base.models = {'att': None}
    dim_embed = getattr(args, 'input_size', 512)


    for k in base.models.keys():
        base.models[k] = GEVModel(dim_embedding=dim_embed, freeze_backbone=False).cuda()
    model_uniform = GEVModel(dim_embedding=dim_embed, freeze_backbone=False).cuda()


    flyprompt_module = None
    if getattr(args, "flyprompt_enabled", False):
        from flyprompt_egoexo import VideoFlyPrompt
        import torch.nn as nn


        class FlyPromptWrapper(nn.Module):
            def __init__(self, base_model, prompt_module):
                super().__init__()
                self.base_model = base_model
                self.prompt_module = prompt_module

            def forward(self, x):
                if isinstance(x, dict):
                    x_prompted = {k: v for k, v in x.items()}
                    v_feat = x['video_feat']

                    if getattr(base.args, 'use_exo', False) and 'exo_video_feat' not in x:
                        bs = v_feat.size(0) // 2
                        ego_feat = v_feat[:bs]
                        exo_feat = v_feat[bs:]

                        ego_prompted = self.prompt_module(ego_feat)
                        prompt_added = ego_prompted - ego_feat
                        exo_prompted = exo_feat + prompt_added

                        x_prompted['video_feat'] = torch.cat([ego_prompted, exo_prompted], dim=0)
                    else:
                        ego_prompted = self.prompt_module(v_feat)
                        x_prompted['video_feat'] = ego_prompted

                        if 'exo_video_feat' in x and x['exo_video_feat'] is not None:
                            prompt_added = ego_prompted - v_feat
                            x_prompted['exo_video_feat'] = x['exo_video_feat'] + prompt_added

                    return self.base_model(x_prompted)
                else:
                    return self.base_model(self.prompt_module(x))

        flyprompt_module = VideoFlyPrompt(num_tasks=num_tasks_cfg, embed_dim=args.input_size, num_frames=args.num_samples, M=5000).cuda()
        for k in base.models.keys(): base.models[k] = FlyPromptWrapper(base.models[k], flyprompt_module)
        if model_uniform is not None: model_uniform = FlyPromptWrapper(model_uniform, flyprompt_module)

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
        for k in base.models.keys():
            base.models[k] = DualPromptWrapper(base.models[k], dualprompt_module, feature_keys=("video_feat",))
        if model_uniform is not None:
            model_uniform = DualPromptWrapper(model_uniform, dualprompt_module, feature_keys=("video_feat",))

    base.criterion = None


    attention_params, model_params, prompt_params, head_params, seen_params = [], [], [], [], set()
    def add_params(module):
        for name, param in module.named_parameters():
            if not param.requires_grad or param in seen_params: continue
            seen_params.add(param)
            name_lower = name.lower()

            is_prompt = "prompt" in name_lower or "expert" in name_lower or "adapter" in name_lower
            is_head = "classifier" in name_lower or "head" in name_lower or "fc" in name_lower or "out" in name_lower or "proj" in name_lower

            if is_prompt:
                prompt_params.append(param)
            elif is_head:
                head_params.append(param)
            elif "att" in name_lower:
                attention_params.append(param)
            else:
                model_params.append(param)

    for m in base.models.values(): add_params(m)
    if model_uniform is not None: add_params(model_uniform)

    param_groups = []
    if len(model_params) > 0:
        param_groups.append({'params': model_params, 'lr': args.lr, 'weight_decay': 5e-4})
    if len(head_params) > 0:
        param_groups.append({'params': head_params, 'lr': args.lr * 5.0, 'weight_decay': 0.0})
    if len(prompt_params) > 0:
        # 激进倍率：Prompt 30x 演化
        param_groups.append({'params': prompt_params, 'lr': args.lr * 30.0, 'weight_decay': 0.0})

    optimizer = torch.optim.AdamW(param_groups)
    if attention_params:
        optimizer_attention = torch.optim.AdamW(attention_params, args.lr * 0.1, weight_decay=1e-4)
    else:
        optimizer_attention = None

    stats = {"benchmark": "CVSD_benchmark", "task_order": task_order, "task_to_actions": {str(k): v for k, v in task_to_actions.items()}, "splits": {"train": {}, "val": {}}}
    rec = ContinualRecorder(task_order=task_order)
    base.l2p_enabled = False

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


        if base.ppcl_router is not None and not hasattr(base.ppcl_router, "residuals"):
            def auto_residuals(self, x, device="cuda", normalize=True, **kwargs):
                methods = [m for m in dir(self) if not m.startswith('_') and callable(getattr(self, m)) and 'fit' not in m and 'save' not in m and 'load' not in m]
                test_calls = []
                for args_tuple in [(x,), (x, x), (x, device), (x, x, device)]:
                    test_calls.append((args_tuple, {}))
                    test_calls.append((args_tuple, {'normalize': True}))

                for m in methods:
                    func = getattr(self, m)
                    for args_tuple, kwargs_dict in test_calls:
                        try:
                            if len(args_tuple) == 1:
                                out = func(args_tuple[0], **kwargs_dict)
                            elif len(args_tuple) == 2 and isinstance(args_tuple[1], str):
                                out = func(args_tuple[0], device=args_tuple[1], **kwargs_dict)
                            elif len(args_tuple) == 2:
                                out = func(args_tuple[0], args_tuple[1], **kwargs_dict)
                            else:
                                out = func(args_tuple[0], args_tuple[1], device=args_tuple[2], **kwargs_dict)

                            if isinstance(out, tuple) and len(out) >= 2:
                                return out[0], out[1]

                            if isinstance(out, (np.ndarray, list)):
                                out = torch.tensor(out, dtype=torch.long, device=device)

                            if isinstance(out, torch.Tensor):
                                return torch.zeros((x.size(0), 1), device=device), out.to(device)
                        except Exception:
                            continue
                import sys
                raise AttributeError(f"TaskRouter inference failed! Checked methods: {methods}")

            base.ppcl_router.residuals = types.MethodType(auto_residuals, base.ppcl_router)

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

        if hasattr(algo, "mix_in_replay"):
            old_mix = algo.mix_in_replay
            def smart_mix(self, cur_batch, cur_batch_size):
                if isinstance(cur_batch, dict):
                    if not hasattr(self, "buffer") or self.buffer.is_empty(): return cur_batch
                    if aname == "derpp":
                        mem_batch, mem_logits = self.buffer.sample(cur_batch_size)
                        self.batch_penalty = mem_logits
                    else:
                        mem_batch = self.buffer.sample(cur_batch_size)

                    if isinstance(mem_batch, list):
                        from torch.utils.data.dataloader import default_collate
                        mem_batch = default_collate(mem_batch)

                    mixed = {}
                    for k in cur_batch.keys():
                        if isinstance(cur_batch[k], torch.Tensor) and k in mem_batch and isinstance(mem_batch[k], torch.Tensor):
                            mixed[k] = torch.cat([cur_batch[k], mem_batch[k].to(cur_batch[k].device)], dim=0)
                        else: mixed[k] = cur_batch[k]
                    return mixed
                return old_mix(cur_batch=cur_batch, cur_batch_size=cur_batch_size)
            algo.mix_in_replay = types.MethodType(smart_mix, algo)

        if aname == "derpp":
            def safe_distill_loss(self, student_z):
                out_all = student_z[0]
                if not hasattr(self, 'batch_penalty') or self.batch_penalty is None:
                    return torch.zeros((), device=out_all.device)
                alpha = float(getattr(self.cfg, 'distill_alpha', 0.5))
                mem_logits = self.batch_penalty[0].to(out_all.device) if isinstance(self.batch_penalty, tuple) else self.batch_penalty.to(out_all.device)
                mem_bs = mem_logits.size(0)
                if out_all.size(0) >= mem_bs:
                    student_mem_logits = out_all[-mem_bs:]
                    return torch.nn.functional.mse_loss(student_mem_logits, mem_logits, reduction="mean") * alpha
                return torch.zeros((), device=out_all.device)
            algo.distill_loss = types.MethodType(safe_distill_loss, algo)

        if aname == "lwf":
            def safe_lwf_loss(*, inputs, student_z, models, model_uniform, use_exo, use_RN):
                if not algo.has_teacher(): return torch.zeros((), device=student_z[0].device)
                alpha = float(algo.cfg.alpha)
                if alpha <= 0.0: return torch.zeros((), device=student_z[0].device)
                if isinstance(inputs, dict):
                    data_dict_cuda = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
                    out1_all = None
                    with torch.no_grad():
                        for k, tm in algo._teacher_models.items():
                            out, _ = tm(data_dict_cuda)
                            out1_all = out if out1_all is None else (out1_all + out)
                    return torch.nn.functional.mse_loss(student_z[0], out1_all, reduction="mean") * alpha
                else:
                    input_var1, input_var2, input_exo_var = inputs
                    out1_all, out2_all = None, None
                    with torch.no_grad():
                        for k, tm in algo._teacher_models.items():
                            o1, o2 = tm(input_var1)[0], tm(input_var2)[0]
                            out1_all = o1.mean(dim=1) if out1_all is None else (out1_all + o1.mean(dim=1))
                            out2_all = o2.mean(dim=1) if out2_all is None else (out2_all + o2.mean(dim=1))
                    return (torch.nn.functional.mse_loss(student_z[0], out1_all, reduction="mean") + \
                           torch.nn.functional.mse_loss(student_z[1], out2_all, reduction="mean")) * alpha
            algo.lwf_loss = safe_lwf_loss

        if hasattr(algo, "configure_total_capacity"):
            total_train = sum([int(len(GEVDataSet(args.root_path, text_feat_path, gev_label_path, list_file=args.train_list, action_select=task_to_actions[int(tid)], use_exo=args.use_exo))) for tid in task_order])
            algo.configure_total_capacity(total_train_samples=int(total_train))
        if hasattr(algo, "bind_models"):
            algo.bind_models(models=base.models, model_uniform=model_uniform)
        base.continual_algo = algo

    def build_loader(list_path: str, action_select: str, shuffle: bool) -> torch.utils.data.DataLoader:
        ds = GEVDataSet(args.root_path, text_feat_path, gev_label_path, list_file=list_path, action_select=action_select, use_exo=args.use_exo, exo_root_path=getattr(args, "exo_root_path", None), num_clip=args.num_samples)
        return torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers, pin_memory=True)

    def get_clean_loader(orig_loader):
        class CleanLoader:
            def __init__(self, loader): self.loader = loader
            def __iter__(self):
                for batch in self.loader:
                    if isinstance(batch, dict): yield batch
                    else:
                        if args.use_exo: yield (batch[0], batch[1], batch[2], batch[3])
                        else: yield (batch[0], batch[1], batch[2])
            def __len__(self): return len(self.loader)
        return CleanLoader(orig_loader)


    def get_router_loader(orig_loader):
        class RouterLoaderWrapper:
            def __init__(self, loader):
                self.loader = loader
            def __iter__(self):
                for batch in self.loader:
                    if isinstance(batch, dict):
                        x = batch['video_feat']
                        y = batch.get('labels', torch.zeros(x.size(0), dtype=torch.long))
                        yield (x, x, y)
                    else:
                        yield batch
            def __len__(self):
                return len(self.loader)
        return RouterLoaderWrapper(orig_loader)


    # 支持 Dictionary，让 VISTA 纠正完特征后再喂给 FlyPrompt 建库！

    class AdaptedLoader:
        def __init__(self, loader, use_exo):
            self.loader = loader
            self.use_exo = use_exo
        def __iter__(self):
            old_mode = base.ppcl_mode
            base.ppcl_mode = "infer"
            with torch.no_grad():
                for batch in self.loader:
                    if isinstance(batch, dict):
                        new_batch = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                        x = new_batch['video_feat'].cuda()
                        exo = new_batch.get('exo_video_feat', None)
                        if exo is not None: exo = exo.cuda()

                        # 兼容 _ppcl_apply_infer
                        x_adp, _, exo_adp = base._ppcl_apply_infer(x, x, x_exo=exo)
                        new_batch['video_feat'] = x_adp.cpu()
                        if exo_adp is not None:
                            new_batch['exo_video_feat'] = exo_adp.cpu()
                        yield new_batch
                    else:
                        new_batch = list(batch)
                        if self.use_exo:
                            in1, in2, exo = new_batch[0].cuda(), new_batch[1].cuda(), new_batch[2].cuda()
                            in1, in2, exo = base._ppcl_apply_infer(in1, in2, x_exo=exo)
                            new_batch[0], new_batch[1], new_batch[2] = in1, in2, exo
                        else:
                            in1, in2 = new_batch[0].cuda(), new_batch[1].cuda()
                            in1, in2, _ = base._ppcl_apply_infer(in1, in2)
                            new_batch[0], new_batch[1] = in1, in2
                        yield tuple(new_batch)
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

        if base.ppcl_adapter_bank is not None:
            base.ppcl_adapter_bank.add_task(int(tid), init_from_task=int(task_order[t_idx - 2]) if t_idx >= 2 else None)
            base.ppcl_adapter_bank.set_current_task(int(tid))
            base.ppcl_adapter_bank.freeze_all_except(int(tid))

            base.ppcl_adapter_optimizer = torch.optim.AdamW(
                [p for p in base.ppcl_adapter_bank.get(int(tid)).parameters() if p.requires_grad],
                lr=args.lr * 100.0, weight_decay=1e-4
            )
            base.ppcl_mode = "train"


        for m in list(base.models.values()) + ([model_uniform] if model_uniform else []):
            for p in m.parameters():
                if p.requires_grad and not hasattr(p, 'clip_hook_added'):
                    p.register_hook(lambda grad: torch.clamp(grad, -1.0, 1.0))
                    p.clip_hook_added = True

        blurry_sampler.set_task(t_idx - 1)
        train_loader = torch.utils.data.DataLoader(full_train_ds, batch_size=args.batch_size, sampler=blurry_sampler, num_workers=args.workers, pin_memory=True)


        for ep in range(int(args.epochs_per_task)):
            phase = base.train_with_uniform(
                train_loader, base.models, model_uniform, base.criterion, optimizer, optimizer_attention,
                epoch=(t_idx - 1) * int(args.epochs_per_task) + ep, phase=phase,
                use_exo=args.use_exo, use_triplet_loss=args.triplet_loss, use_RN=args.relation_network,
            )


        if base.ppcl_router is not None:
            torch.set_grad_enabled(False)
            router_loader = get_router_loader(build_loader(args.train_list, act_sel, shuffle=False))
            base.ppcl_router.fit_from_loader(task_id=int(tid), loader=router_loader, device="cpu", verbose=False)
            torch.set_grad_enabled(True)


        if flyprompt_module is not None:
            flyprompt_module.eval()
            wrapped_loader = AdaptedLoader(build_loader(args.train_list, act_sel, shuffle=False), args.use_exo)
            flyprompt_module.collect_features(wrapped_loader, t_idx - 1, torch.device('cuda'))


        if algo is not None:
            aname = str(getattr(algo, "name", "")).strip().lower()
            clean_train_loader = get_clean_loader(build_loader(args.train_list, act_sel, shuffle=False))
            if aname == "ewc":
                def _ewc_loss_from_batch(inputs) -> torch.Tensor:
                    if isinstance(inputs, dict):
                        data_dict_cuda = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
                        labels = data_dict_cuda['labels']
                        lan_mask = data_dict_cuda['language_mask']
                        loss_weights = labels * 1.0 + (1.0 - labels) * 5.0
                        t_loss = 0
                        for k in base.models.keys():
                            out, _ = base.models[k](data_dict_cuda)
                            bce_loss = torch.nn.functional.binary_cross_entropy(out, labels, weight=loss_weights, reduction='none')
                            valid_mask = (~lan_mask).float()
                            t_loss += (bce_loss * valid_mask).sum() / valid_mask.sum().clamp(min=1e-9)
                        return t_loss
                    else:
                        if args.use_exo: input1, input2, input_exo, target = inputs
                        else: input1, input2, target = inputs; input_exo = None
                        input_var1, input_var2, target_var = input1.cuda(), input2.cuda(), target.cuda().long()
                        t_loss = 0
                        for k in base.models.keys():
                            pred1, pred2 = base.models[k](input_var1)[0], base.models[k](input_var2)[0]
                            o1, o2 = pred1.mean(dim=1) if pred1.dim() > 2 else pred1, pred2.mean(dim=1) if pred2.dim() > 2 else pred2
                            t_loss += torch.nn.functional.cross_entropy(o1, target_var) + torch.nn.functional.cross_entropy(o2, target_var)
                        return t_loss
                algo.update_fisher_from_loader(loader=clean_train_loader, loss_fn=_ewc_loss_from_batch, max_batches=args.ewc_fisher_batches)

            elif hasattr(algo, "capacity") and algo.capacity > 0:
                def _distill_target_fn(batch_in, _):
                    if isinstance(batch_in, dict):
                        data_dict_cuda = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch_in.items()}
                        out1_all = None
                        for k in base.models.keys():
                            out, _ = base.models[k](data_dict_cuda)
                            out1_all = out if out1_all is None else (out1_all + out)
                        return (out1_all, out1_all)
                    else:
                        if args.use_exo: in1, in2, _, _ = batch_in
                        else: in1, in2, _ = batch_in
                        x1, x2 = in1.cuda(), in2.cuda()
                        out1_all, out2_all = None, None
                        for k in base.models.keys():
                            o1, o2 = base.models[k](x1)[0], base.models[k](x2)[0]
                            o1, o2 = o1.mean(dim=1) if o1.dim() > 2 else o1, o2.mean(dim=1) if o2.dim() > 2 else o2
                            out1_all = o1 if out1_all is None else (out1_all + o1)
                            out2_all = o2 if out2_all is None else (out2_all + o2)
                        return (out1_all, out2_all)

                if aname == "derpp":
                    algo.update_memory_from_loader(task_id=int(tid), loader=clean_train_loader, model=base.models[list(base.models.keys())[0]], distill_target_fn=_distill_target_fn)
                else:
                    algo.update_memory_from_loader(task_id=int(tid), loader=clean_train_loader)

        if base.ppcl_enabled: base.ppcl_mode = "infer"

        seen = task_order[:t_idx]
        per_task_w_error_f1, per_task_f1, per_task_acc = {}, {}, {}
        weights = {}


        for j_tid in seen:
            if flyprompt_module is not None:
                flyprompt_module.current_task = int(j_tid) - 1
                flyprompt_module.oracle_mode = False
            if dualprompt_module is not None and bool(getattr(args, "dualprompt_use_task_id_eval", False)):
                dualprompt_module.set_current_task(int(j_tid) - 1)

            j_loader = build_loader(args.val_list, task_to_actions[j_tid], shuffle=False)
            weights[j_tid] = float(len(j_loader.dataset))

            if len(j_loader.dataset) == 0:
                per_task_w_error_f1[j_tid], per_task_f1[j_tid], per_task_acc[j_tid] = [float("nan")]*3
            else:
                val_res = base.validate(j_loader, base.models, base.criterion, epoch=0, use_exo=args.use_exo, use_RN=getattr(args, "relation_network", False))
                per_task_w_error_f1[j_tid] = float(val_res.get("w_error_F1", 0.0))
                per_task_f1[j_tid] = float(val_res.get("F1", 0.0))
                per_task_acc[j_tid] = float(val_res.get("Acc", 0.0))

        import json
        with open(os.path.join(task_dir, "metrics_task_end.json"), "w", encoding="utf-8") as f:
            json.dump({"metrics": {"w_error_F1": {str(k): float(v) for k, v in per_task_w_error_f1.items()},
                                  "F1": {str(k): float(v) for k, v in per_task_f1.items()},
                                  "Acc": {str(k): float(v) for k, v in per_task_acc.items()}}}, f, indent=2)

        rec.update_after_task(t_idx=t_idx, metrics={"w_error_F1": per_task_w_error_f1, "F1": per_task_f1, "Acc": per_task_acc}, weights=weights)
        rec.save(args.output_root)
        save_task_stats(args.output_root, stats)

if __name__ == "__main__":
    main()
