import torch
import torch.nn.functional as F
import time, os
import shutil
import numpy as np
from typing import Optional, Tuple


writer = None
best_prec = 0
criterion = None
models = {}
args = None

continual_algo = None
ppcl_enabled = False
ppcl_mode = "none"
ppcl_adapter_bank = None
ppcl_router = None
ppcl_topL = 2
ppcl_gamma = 10.0
ppcl_router_M = 1
ppcl_router_type = "subspace"
ppcl_oracle_task_id: Optional[int] = None
ppcl_adapter_optimizer = None

l2p_enabled = False
l2p_mode = "none"
l2p_pool = None
l2p_topk = 2
l2p_router_M = 1
l2p_sim_lambda = 0.5
l2p_diversed_selection = True
l2p_batchwise_selection = False
l2p_optimizer = None

def compute_seq_loss(seq1, seq2, temperature=1):
    if seq1 is None or seq2 is None: return 0.0
    seq1 = F.normalize(seq1, p=2, dim=-1)
    seq2 = F.normalize(seq2, p=2, dim=-1)
    sim_matrix = torch.bmm(seq1, seq2.transpose(1, 2)) / temperature
    target = torch.arange(seq1.size(1), device=seq1.device).unsqueeze(0).expand(seq1.size(0), -1)
    loss1 = F.cross_entropy(sim_matrix.view(-1, sim_matrix.size(-1)), target.reshape(-1))
    loss2 = F.cross_entropy(sim_matrix.transpose(1, 2).reshape(-1, sim_matrix.size(-1)), target.reshape(-1))
    return (loss1 + loss2) / 2

def get_margin_loss(x1, x2, target, margin):
    B = x1.size(0)
    dist = F.pairwise_distance(x1, x2, p=2)
    loss = torch.where(target == 1, dist.pow(2), F.relu(margin - dist).pow(2))
    return loss.mean()

def bce_loss(pred, labels):
    loss = F.binary_cross_entropy(pred, labels, reduction='mean')
    return loss

def ranking_loss(pred1, pred2, target, margin):
    B = pred1.size(0)
    target = target.float()
    target = target * 2 - 1
    loss = F.margin_ranking_loss(pred1, pred2, target, margin=margin, reduction='mean')
    return loss

def bce_ranking_loss(pred1, pred2, target, margin):
    B = pred1.size(0)
    loss_cls = F.binary_cross_entropy(pred1, target) + F.binary_cross_entropy(pred2, target)
    target_rank = target.float()
    target_rank = target_rank * 2 - 1
    loss_rank = F.margin_ranking_loss(pred1, pred2, target_rank, margin=margin, reduction='mean')
    loss = loss_cls + loss_rank
    return loss

def compute_gev_metrics(preds, labels, masks):
    preds_bin = (preds > 0.5).float()
    valid_mask = (~masks).float()
    correct = (preds_bin == labels) * valid_mask
    acc = correct.sum() / valid_mask.sum().clamp(min=1e-9)

    w_preds, w_labels = 1.0 - preds_bin, 1.0 - labels
    tp_w = ((w_preds == 1.0) & (w_labels == 1.0) & (valid_mask == 1.0)).sum()
    fp_w = ((w_preds == 1.0) & (w_labels == 0.0) & (valid_mask == 1.0)).sum()
    fn_w = ((w_preds == 0.0) & (w_labels == 1.0) & (valid_mask == 1.0)).sum()
    prec_w = tp_w / (tp_w + fp_w + 1e-9)
    rec_w = tp_w / (tp_w + fn_w + 1e-9)
    f1_w = 2 * prec_w * rec_w / (prec_w + rec_w + 1e-9)

    tp_s = ((preds_bin == 1.0) & (labels == 1.0) & (valid_mask == 1.0)).sum()
    fp_s = ((preds_bin == 1.0) & (labels == 0.0) & (valid_mask == 1.0)).sum()
    fn_s = ((preds_bin == 0.0) & (labels == 1.0) & (valid_mask == 1.0)).sum()
    prec_s = tp_s / (tp_s + fp_s + 1e-9)
    rec_s = tp_s / (tp_s + fn_s + 1e-9)
    f1_s = 2 * prec_s * rec_s / (prec_s + rec_s + 1e-9)

    return acc.item(), f1_s.item(), f1_w.item()

def _ppcl_apply_train(x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    global ppcl_enabled, ppcl_mode, ppcl_adapter_bank
    if not ppcl_enabled or ppcl_mode != "train" or ppcl_adapter_bank is None: return x1, x2
    return ppcl_adapter_bank.forward_train(x1), ppcl_adapter_bank.forward_train(x2)

def _l2p_apply(x1: torch.Tensor, x2: torch.Tensor, *, x_exo: Optional[torch.Tensor] = None, training: bool) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    global l2p_enabled, l2p_mode, l2p_pool, l2p_router_M
    if not l2p_enabled or l2p_mode == "none" or l2p_pool is None: return x1, x2, x_exo, torch.zeros((), device=x1.device, dtype=x1.dtype)
    from task_router import extract_r
    r1, r2 = extract_r(x1, M=int(l2p_router_M)), extract_r(x2, M=int(l2p_router_M))
    match1, match2 = l2p_pool.cosine_match(r1), l2p_pool.cosine_match(r2)
    sel = l2p_pool.select_topk(match1, training=training)
    x1m = l2p_pool.apply_adapters(x1, sel)
    x2m = l2p_pool.apply_adapters(x2, sel)
    x3m = l2p_pool.apply_adapters(x_exo, sel) if x_exo is not None else None
    sim_loss = sel.match.mean()
    return x1m, x2m, x3m, sim_loss

def _ppcl_apply_infer(x1: torch.Tensor, x2: torch.Tensor, *, x_exo: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    global ppcl_enabled, ppcl_mode, ppcl_adapter_bank, ppcl_router, ppcl_topL, ppcl_gamma, ppcl_router_M
    if not ppcl_enabled or ppcl_mode != "infer" or ppcl_adapter_bank is None or ppcl_router is None: return x1, x2, x_exo
    if ppcl_router.num_tasks() <= 0 or ppcl_adapter_bank.num_tasks() <= 0: return x1, x2, x_exo
    from adapters import MixtureSpec
    from task_router import extract_r
    device = x1.device
    r1, r2 = extract_r(x1, M=int(ppcl_router_M)), extract_r(x2, M=int(ppcl_router_M))

    global ppcl_router_type
    rt = str(ppcl_router_type or "subspace").strip().lower()
    if rt in ("whitened_subspace", "whitened-subspace", "ws"):
        e1, tids = ppcl_router.augmented_residual_scores(r1, device=device)
        e2, _ = ppcl_router.augmented_residual_scores(r2, device=device)
        p = torch.softmax((-float(ppcl_gamma) * (e1 + e2)/2.0), dim=1)
        L = int(min(int(ppcl_topL), int(p.shape[1])))
        vals, idx = torch.topk(p, k=L, dim=1)
        tid_tensor = torch.tensor(tids, device=device, dtype=torch.long)
        task_ids = tid_tensor[idx]
        weights = vals / (vals.sum(dim=1, keepdim=True).clamp(min=1e-12))
        mix = MixtureSpec(task_ids=task_ids, weights=weights)
    elif rt in ("kmeans", "k-means", "k_means") and hasattr(ppcl_router, "mean_l2_distances"):
        d1, tids = ppcl_router.mean_l2_distances(r1, device=device)
        d2, _ = ppcl_router.mean_l2_distances(r2, device=device)
        d = 0.5 * (d1 + d2)
        idx = torch.argmin(d, dim=1, keepdim=True)
        tid_tensor = torch.tensor(tids, device=device, dtype=torch.long)
        task_ids = tid_tensor[idx]
        weights = torch.ones((int(task_ids.shape[0]), 1), device=device, dtype=torch.float32)
        mix = MixtureSpec(task_ids=task_ids, weights=weights)
    else:
        e1, tids = ppcl_router.residuals(r1, device=device, normalize=True)
        e2, _ = ppcl_router.residuals(r2, device=device, normalize=True)
        p = torch.softmax((-float(ppcl_gamma) * (e1 + e2)/2.0), dim=1)
        L = int(min(int(ppcl_topL), int(p.shape[1])))
        vals, idx = torch.topk(p, k=L, dim=1)
        tid_tensor = torch.tensor(tids, device=device, dtype=torch.long)
        task_ids = tid_tensor[idx]
        weights = vals / (vals.sum(dim=1, keepdim=True).clamp(min=1e-12))
        mix = MixtureSpec(task_ids=task_ids, weights=weights)

    x1m = ppcl_adapter_bank.forward_mixture(x1, mix)
    x2m = ppcl_adapter_bank.forward_mixture(x2, mix)
    x3m = ppcl_adapter_bank.forward_mixture(x_exo, mix) if x_exo is not None else None
    return x1m, x2m, x3m

class AverageMeter(object):
    def __init__(self): self.reset()
    def reset(self): self.val = 0; self.avg = 0; self.sum = 0; self.count = 0
    def update(self, val, n=1): self.val = val; self.sum += val * n; self.count += n; self.avg = self.sum / self.count

def console_log_train(av_meters, epoch, iter, epoch_len, is_gev=False):
    acc_key = 'gev_acc' if is_gev else 'acc'
    print(('Epoch: [{0}][{1}/{2}]\t'
           'Time: {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
           'Loss: {loss.val:.4f} ({loss.avg:.4f})\t'
           'Acc: {acc.val:.3f} ({acc.avg:.3f})'.format(
               epoch, iter, epoch_len, batch_time=av_meters['batch_time'],
               loss=av_meters['losses'], acc=av_meters[acc_key])))

def console_log_test(av_meters, iter, test_len, is_gev=False):
    acc_key = 'gev_acc' if is_gev else 'acc'
    print(('Test: [{0}/{1}]\t'
           'Time: {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
           'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
           'Acc {acc.val:.3f} ({acc.avg:.3f})'.format(
               iter, test_len, batch_time=av_meters['batch_time'], loss=av_meters['losses'],
               acc=av_meters[acc_key])))

def train_with_uniform(train_loader, models_dict, model_uniform, loss_criterion, optimizer, optimizer_attention, epoch, shuffle=True, phase=0, use_exo=False, use_triplet_loss=False, use_RN=False):
    global continual_algo, l2p_enabled, l2p_mode, l2p_sim_lambda, l2p_optimizer, ppcl_adapter_optimizer, args

    av_meters = {'batch_time': AverageMeter(), 'data_time': AverageMeter(), 'losses': AverageMeter(), 'acc': AverageMeter(), 'gev_acc': AverageMeter()}

    for k in models_dict.keys(): models_dict[k].train()
    if model_uniform is not None: model_uniform.train()

    end = time.time()
    optimizer.zero_grad()

    for i, inputs in enumerate(train_loader):
        is_gev = isinstance(inputs, dict)


        if continual_algo is not None and hasattr(continual_algo, "mix_in_replay"):
            cur_bs = int(inputs['video_feat'].size(0)) if is_gev else int(inputs[0].size(0))
            inputs = continual_algo.mix_in_replay(cur_batch=inputs, cur_batch_size=cur_bs)

        av_meters['data_time'].update(time.time() - end)

        if is_gev:
            data_dict = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

            input_var1 = data_dict['video_feat']
            input_var1.requires_grad = True
            input_exo_var = data_dict.get('exo_video_feat', None)
            if input_exo_var is not None: input_exo_var.requires_grad = True

            l2p_sim_loss = torch.zeros((), device=input_var1.device, dtype=input_var1.dtype)
            if l2p_enabled and l2p_mode == "train":
                input_var1, _, input_exo_var, l2p_sim_loss = _l2p_apply(input_var1, input_var1, x_exo=input_exo_var, training=True)

            input_var1, _ = _ppcl_apply_train(input_var1, input_var1)
            if input_exo_var is not None: input_exo_var, _ = _ppcl_apply_train(input_exo_var, input_exo_var)

            data_dict['video_feat'] = input_var1
            if input_exo_var is not None: data_dict['exo_video_feat'] = input_exo_var

            output1 = {}
            loss_cls = 0

            for k in models_dict.keys():
                if use_exo and 'exo_video_feat' in data_dict:
                    bs = data_dict['video_feat'].size(0)
                    data_concat = {
                        'video_feat': torch.cat([data_dict['video_feat'], data_dict['exo_video_feat']], dim=0),
                        'language_feat': torch.cat([data_dict['language_feat'], data_dict['language_feat']], dim=0),
                        'video_mask': torch.cat([data_dict['video_mask'], data_dict['video_mask']], dim=0),
                        'language_mask': torch.cat([data_dict['language_mask'], data_dict['language_mask']], dim=0),
                        'language_len': data_dict['language_len'].repeat(2),
                        'video_len': data_dict['video_len'].repeat(2)
                    }
                    out1_c, _ = models_dict[k](data_concat)
                    pred1 = (out1_c[:bs] + out1_c[bs:]) / 2.0
                else:
                    pred1, _ = models_dict[k](data_dict)
                output1[k] = pred1

                labels, lan_mask = data_dict['labels'], data_dict['language_mask']
                loss_weights = labels * 1.0 + (1.0 - labels) * 5.0
                bce_loss = F.binary_cross_entropy(pred1, labels, weight=loss_weights, reduction='none')
                valid_mask = (~lan_mask).float()
                loss_cls += (bce_loss * valid_mask).sum() / valid_mask.sum().clamp(min=1e-9)

            all_losses = loss_cls
            if l2p_enabled and l2p_mode == "train":
                all_losses = all_losses + (float(l2p_sim_lambda) * l2p_sim_loss)

            if continual_algo is not None:
                aname = getattr(continual_algo, "name", "").strip().lower()
                student_z = (output1[list(models_dict.keys())[0]], output1[list(models_dict.keys())[0]])
                if aname == "ewc": all_losses = all_losses + continual_algo.regularization_loss()
                elif aname == "lwf":
                    l_loss = continual_algo.lwf_loss(inputs=data_dict, student_z=student_z, models=models_dict, model_uniform=model_uniform, use_exo=use_exo, use_RN=use_RN)
                    all_losses = all_losses + l_loss
                elif aname == "derpp":
                    all_losses = all_losses + continual_algo.distill_loss(student_z)

            acc, _, _ = compute_gev_metrics(output1[list(models_dict.keys())[0]], data_dict['labels'], data_dict['language_mask'])
            av_meters['gev_acc'].update(acc, input_var1.size(0))

        else:
            if use_exo: input1, input2, input_exo, target = inputs
            else:
                input1, input2, target = inputs
                input_exo = None

            input_var1 = input1.cuda()
            input_var2 = input2.cuda()
            target_var = target.cuda().long()
            input_var1.requires_grad = True
            input_var2.requires_grad = True

            input_exo_var = None
            if use_exo and input_exo is not None:
                input_exo_var = input_exo.cuda(non_blocking=True)
                input_exo_var.requires_grad = True

            l2p_sim_loss = torch.zeros((), device=input_var1.device, dtype=input_var1.dtype)
            if l2p_enabled and l2p_mode == "train":
                input_var1, input_var2, input_exo_var, l2p_sim_loss = _l2p_apply(input_var1, input_var2, x_exo=input_exo_var, training=True)

            input_var1, input_var2 = _ppcl_apply_train(input_var1, input_var2)
            if input_exo_var is not None: input_exo_var, _ = _ppcl_apply_train(input_exo_var, input_exo_var)

            output1, output2 = {}, {}
            ranking_loss, loss_seq = 0, 0

            for k in models_dict.keys():
                if use_exo and input_exo_var is not None:
                    bs = input_var1.size(0)
                    o1_c, f1_c = models_dict[k](torch.cat([input_var1, input_exo_var], dim=0))
                    o2_c, f2_c = models_dict[k](torch.cat([input_var2, input_exo_var], dim=0))
                    pred1, feat1 = (o1_c[:bs] + o1_c[bs:]) / 2.0, (f1_c[:bs] + f1_c[bs:]) / 2.0
                    pred2, feat2 = (o2_c[:bs] + o2_c[bs:]) / 2.0, (f2_c[:bs] + f2_c[bs:]) / 2.0
                else:
                    pred1, feat1 = models_dict[k](input_var1)
                    pred2, feat2 = models_dict[k](input_var2)

                output1[k] = pred1
                output2[k] = pred2

                pred1_mean = pred1.mean(dim=1) if pred1.dim() > 2 else pred1
                pred2_mean = pred2.mean(dim=1) if pred2.dim() > 2 else pred2

                if use_RN: loss_cls = bce_ranking_loss(pred1_mean, pred2_mean, target_var, args.margin)
                else: loss_cls = loss_criterion(pred1_mean, target_var) + loss_criterion(pred2_mean, target_var)
                ranking_loss += loss_cls
                if getattr(args, 'use_SeqAlign', False): loss_seq += compute_seq_loss(feat1, feat2)

            all_losses = ranking_loss + loss_seq * getattr(args, 'seq_weight', 0.5)

            if continual_algo is not None:
                aname = getattr(continual_algo, "name", "").strip().lower()
                student_z = (output1[list(models_dict.keys())[0]], output2[list(models_dict.keys())[0]])
                if aname == "ewc": all_losses = all_losses + continual_algo.regularization_loss()
                elif aname == "lwf":
                    _exo_for_algo = input_exo_var if use_exo else None
                    l_loss = continual_algo.lwf_loss(inputs=(input_var1, input_var2, _exo_for_algo), student_z=student_z, models=models_dict, model_uniform=model_uniform, use_exo=use_exo, use_RN=use_RN)
                    all_losses = all_losses + l_loss
                elif aname == "derpp":
                    all_losses = all_losses + continual_algo.distill_loss(student_z)

            if l2p_enabled and l2p_mode == "train":
                all_losses = all_losses + (float(l2p_sim_lambda) * l2p_sim_loss)

            pred1_mean = output1[list(models_dict.keys())[0]].mean(dim=1) if output1[list(models_dict.keys())[0]].dim() > 2 else output1[list(models_dict.keys())[0]]
            _, pred1_lbl = torch.max(pred1_mean.data, 1)
            acc = (pred1_lbl == target_var).float().sum().item() / input_var1.size(0)
            av_meters['acc'].update(acc, input_var1.size(0))

        try:
            if not torch.isfinite(all_losses.detach()).all().item():
                optimizer.zero_grad(set_to_none=True)
                if ppcl_adapter_optimizer is not None: ppcl_adapter_optimizer.zero_grad(set_to_none=True)
                continue
        except Exception: pass

        all_losses.backward()
        if ppcl_adapter_optimizer is not None:
            ppcl_adapter_optimizer.step()
            ppcl_adapter_optimizer.zero_grad(set_to_none=True)
        if l2p_optimizer is not None and l2p_enabled and l2p_mode == "train":
            l2p_optimizer.step()
            l2p_optimizer.zero_grad(set_to_none=True)

        optimizer.step()
        optimizer.zero_grad()
        phase = 1

        bs_size = input_var1.size(0)
        av_meters['losses'].update(all_losses.data.item(), bs_size)
        av_meters['batch_time'].update(time.time() - end)
        end = time.time()

        if i % getattr(args, 'print_freq', 10) == 0:
            console_log_train(av_meters, epoch, i, len(train_loader), is_gev)

    if writer is not None:
        writer.add_scalar('train/total_loss', av_meters['losses'].avg, epoch)
        writer.add_scalar('train/acc', av_meters['acc'].avg, epoch)
    if l2p_enabled and l2p_mode == "train" and l2p_pool is not None: l2p_pool.update_frequency()
    return phase

def validate(val_loader, models_dict, loss_criterion, epoch, use_exo=False, use_RN=False):
    global l2p_enabled, l2p_mode, args
    av_meters = {'batch_time': AverageMeter(), 'losses': AverageMeter(), 'acc': AverageMeter(), 'gev_acc': AverageMeter()}

    for k in models_dict.keys(): models_dict[k].eval()
    end = time.time()

    is_gev = False
    all_preds_list, all_labels_list, all_masks_list = [], [], []
    all_scores, all_labels = [], []

    with torch.no_grad():
        for i, inputs in enumerate(val_loader):
            is_gev = isinstance(inputs, dict)

            if is_gev:
                data_dict = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
                input_var1 = data_dict['video_feat']
                input_exo_var = data_dict.get('exo_video_feat', None)

                if l2p_enabled and l2p_mode == "infer":
                    input_var1, _, input_exo_var, _ = _l2p_apply(input_var1, input_var1, x_exo=input_exo_var, training=False)
                input_var1, _, input_exo_var = _ppcl_apply_infer(input_var1, input_var1, x_exo=input_exo_var)

                data_dict['video_feat'] = input_var1
                if input_exo_var is not None: data_dict['exo_video_feat'] = input_exo_var

                output1 = {}
                for k in models_dict.keys():
                    if use_exo and 'exo_video_feat' in data_dict:
                        bs = data_dict['video_feat'].size(0)
                        data_concat = {
                            'video_feat': torch.cat([data_dict['video_feat'], data_dict['exo_video_feat']], dim=0),
                            'language_feat': torch.cat([data_dict['language_feat'], data_dict['language_feat']], dim=0),
                            'video_mask': torch.cat([data_dict['video_mask'], data_dict['video_mask']], dim=0),
                            'language_mask': torch.cat([data_dict['language_mask'], data_dict['language_mask']], dim=0),
                            'language_len': data_dict['language_len'].repeat(2),
                            'video_len': data_dict['video_len'].repeat(2)
                        }
                        out1_c, _ = models_dict[k](data_concat)
                        pred1 = (out1_c[:bs] + out1_c[bs:]) / 2.0
                    else:
                        pred1, _ = models_dict[k](data_dict)

                    output1[k] = pred1
                    all_preds_list.append(pred1.cpu())
                    all_labels_list.append(data_dict['labels'].cpu())
                    all_masks_list.append(data_dict['language_mask'].cpu())

                labels, lan_mask = data_dict['labels'], data_dict['language_mask']
                loss_weights = labels * 1.0 + (1.0 - labels) * 5.0
                bce_loss = F.binary_cross_entropy(pred1, labels, weight=loss_weights, reduction='none')
                valid_mask = (~lan_mask).float()
                loss_cls = (bce_loss * valid_mask).sum() / valid_mask.sum().clamp(min=1e-9)

                acc, _, _ = compute_gev_metrics(output1[list(models_dict.keys())[0]], labels, lan_mask)
                av_meters['losses'].update(loss_cls.item(), input_var1.size(0))
                av_meters['gev_acc'].update(acc, input_var1.size(0))

            else:
                if use_exo: input1, input_exo, target = inputs
                else:
                    input1, target = inputs
                    input_exo = None

                input_var1 = input1.cuda()
                target_var = target.cuda().long()
                input_exo_var = input_exo.cuda(non_blocking=True) if use_exo and input_exo is not None else None

                if l2p_enabled and l2p_mode == "infer":
                    input_var1, _, input_exo_var, _ = _l2p_apply(input_var1, input_var1, x_exo=input_exo_var, training=False)
                input_var1, _, input_exo_var = _ppcl_apply_infer(input_var1, input_var1, x_exo=input_exo_var)

                output1 = {}
                loss_cls = 0
                for k in models_dict.keys():
                    if use_exo and input_exo_var is not None:
                        bs = input_var1.size(0)
                        o1_c, _ = models_dict[k](torch.cat([input_var1, input_exo_var], dim=0))
                        pred1 = (o1_c[:bs] + o1_c[bs:]) / 2.0
                    else:
                        pred1, _ = models_dict[k](input_var1)
                    output1[k] = pred1
                    pred1_mean = pred1.mean(dim=1) if pred1.dim() > 2 else pred1
                    loss_cls += loss_criterion(pred1_mean, target_var)

                av_meters['losses'].update(loss_cls.item(), input_var1.size(0))
                pred1_mean = output1[list(models_dict.keys())[0]].mean(dim=1) if output1[list(models_dict.keys())[0]].dim() > 2 else output1[list(models_dict.keys())[0]]
                _, pred1_lbl = torch.max(pred1_mean.data, 1)
                acc = (pred1_lbl == target_var).float().sum().item() / input_var1.size(0)
                av_meters['acc'].update(acc, input_var1.size(0))

                all_scores.append(pred1_mean.cpu().numpy())
                all_labels.append(target_var.cpu().numpy())

            av_meters['batch_time'].update(time.time() - end)
            end = time.time()

            if i % getattr(args, 'print_freq', 10) == 0:
                console_log_test(av_meters, i, len(val_loader), is_gev)

    if is_gev:
        total_preds = torch.cat(all_preds_list, dim=0)
        total_labels = torch.cat(all_labels_list, dim=0)
        total_masks = torch.cat(all_masks_list, dim=0)
        g_acc, g_f1_s, g_f1_w = compute_gev_metrics(total_preds, total_labels, total_masks)
        print((f'Testing Results: Cls Acc {g_acc:.4f} | F1 (Satisfies): {g_f1_s:.4f} | w_error_F1 (Unsatisfies): {g_f1_w:.4f}'))
        if writer is not None:
            writer.add_scalar('val/F1', g_f1_s, epoch)
            writer.add_scalar('val/w_error_F1', g_f1_w, epoch)
        return {"Acc": g_acc, "F1": g_f1_s, "w_error_F1": g_f1_w}
    else:
        all_scores = np.concatenate(all_scores, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        from dataset import get_metrics
        eval_metrics = get_metrics(all_scores, all_labels)
        print(f"Testing Results: mAP {eval_metrics['mAP']:.4f} | Rank-1 {eval_metrics['Rank-1']:.4f} | Cls_Acc {av_meters['acc'].avg:.4f}")
        return {"mAP": eval_metrics["mAP"], "Rank-1": eval_metrics["Rank-1"], "AUC": eval_metrics.get("AUC", 0.0), "Cls_Acc": av_meters['acc'].avg}

def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    global args
    filename = '_'.join((args.snapshot_pref, 'gev_model', filename))
    if not os.path.exists(os.path.dirname(filename)): os.makedirs(os.path.dirname(filename))
    torch.save(state, filename)
    if is_best:
        best_name = '_'.join((args.snapshot_pref, 'model_best.pth.tar'))
        shutil.copyfile(filename, best_name)

def tensorboard_log(av_meters, mode, epoch):
    pass
