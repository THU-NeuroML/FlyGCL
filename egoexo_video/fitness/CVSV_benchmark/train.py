import torch
import torch.nn.functional as F
import time, os
import shutil
from sklearn.metrics import auc, roc_curve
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
    if seq1 is None or seq2 is None:
        return torch.tensor(0.0)
    seq1 = F.normalize(seq1, 2, dim=-1)
    seq2 = F.normalize(seq2, 2, dim=-1)
    bs = seq1.size(0)
    corr = torch.bmm(seq1, seq2.transpose(1, 2))
    corr /= temperature
    corr1 = torch.nn.Softmax(dim=1)(corr)
    corr2 = torch.nn.Softmax(dim=2)(corr)
    corr = (corr1 + corr2) / 2
    sims = torch.diagonal(corr, dim1=1, dim2=2)
    loss = torch.sum(torch.tensor(1.0).to(seq1.device) - sims) / bs
    return loss

def cls_accuracy(output, target):
    pred = output.argmax(dim=1)
    correct = (pred == target).sum().float()
    return float(correct) / output.size(0)

def retreival_metrics(feature_list, label_list):
    n = feature_list.shape[0]
    if n <= 1: return 0.0, 0.0, 0.0
    dist_matrix = torch.cdist(feature_list, feature_list, p=2)
    sim_matrix = -1 * (dist_matrix ** 2)
    label_list_exp = label_list.unsqueeze(1).repeat(1, n)
    label_matrix = (label_list_exp == label_list_exp.transpose(0, 1)).int()
    sim_matrix.fill_diagonal_(-float('inf'))
    label_matrix.fill_diagonal_(0)

    _, top_sim_idx = torch.topk(sim_matrix, k=1, dim=1)
    rank_1 = torch.mean(torch.sum(label_matrix.float()[torch.arange(n).unsqueeze(1), top_sim_idx], dim=1))
    k_val = min(5, n)
    _, top_sim_idx5 = torch.topk(sim_matrix, k=k_val, dim=1)
    rank_5 = torch.mean(((torch.sum(label_matrix.float()[torch.arange(n).unsqueeze(1), top_sim_idx5], dim=1) / k_val) > 0).float())

    sorted_indices = torch.argsort(sim_matrix, dim=1, descending=True)
    sorted_label_matrix = torch.gather(label_matrix, dim=1, index=sorted_indices)
    cumulative_sum = torch.cumsum(sorted_label_matrix, dim=1) * sorted_label_matrix
    weights = 1.0 / torch.arange(1, n+1, dtype=torch.float, device=feature_list.device).unsqueeze(0)
    APs = torch.matmul(cumulative_sum.float(), weights.T).reshape(-1) / torch.sum(label_matrix.float(), dim=1).clamp(min=1e-6)

    mAP = torch.mean(APs[~torch.isnan(APs)])
    return float(rank_1), float(rank_5), float(mAP)

def _ppcl_apply_train(x: torch.Tensor) -> torch.Tensor:
    global ppcl_enabled, ppcl_mode, ppcl_adapter_bank
    if not ppcl_enabled or ppcl_mode != "train" or ppcl_adapter_bank is None:
        return x
    return ppcl_adapter_bank.forward_train(x)

def _l2p_apply_pair(x1: torch.Tensor, x2: torch.Tensor, *, x_exo: Optional[torch.Tensor] = None, training: bool) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    global l2p_enabled, l2p_mode, l2p_pool, l2p_router_M
    if not l2p_enabled or l2p_mode == "none" or l2p_pool is None:
        return x1, x2, x_exo, torch.zeros((), device=x1.device, dtype=x1.dtype)
    from task_router import extract_r
    r1 = extract_r(x1, M=int(l2p_router_M))
    r2 = extract_r(x2, M=int(l2p_router_M))
    match1 = l2p_pool.cosine_match(r1)
    match2 = l2p_pool.cosine_match(r2)
    B1 = int(match1.shape[0])
    B2 = int(match2.shape[0])
    B3 = int(x_exo.shape[0]) if x_exo is not None else 0
    aligned = (B1 == B2) and (x_exo is None or B3 == B1)
    if aligned:
        match = 0.5 * (match1 + match2)
        sel = l2p_pool.select_topk(match, training=training)
        x1m = l2p_pool.apply_adapters(x1, sel)
        x2m = l2p_pool.apply_adapters(x2, sel)
        x3m = l2p_pool.apply_adapters(x_exo, sel) if x_exo is not None else None
        sim_loss = sel.match.mean()
        return x1m, x2m, x3m, sim_loss

    from clego_cl.l2p import L2PSelection
    pooled = 0.5 * (match1.mean(dim=0) + match2.mean(dim=0))
    pooled_match = pooled.view(1, -1).expand(B1 + B2 + B3, -1)
    sel_all = l2p_pool.select_topk(pooled_match, training=training)
    idx1 = sel_all.indices[:B1]
    idx2 = sel_all.indices[B1 : B1 + B2]
    m1 = match1.gather(1, idx1)
    m2 = match2.gather(1, idx2)
    sel1 = L2PSelection(indices=idx1, match=m1)
    sel2 = L2PSelection(indices=idx2, match=m2)
    x1m = l2p_pool.apply_adapters(x1, sel1)
    x2m = l2p_pool.apply_adapters(x2, sel2)
    x3m = None
    if x_exo is not None:
        idx3 = sel_all.indices[B1 + B2 : B1 + B2 + B3]
        m3 = pooled.view(1, -1).gather(1, idx3[:1]).expand(B3, -1) if B3 > 0 else pooled.new_zeros((0, int(idx1.shape[1])))
        sel3 = L2PSelection(indices=idx3, match=m3)
        x3m = l2p_pool.apply_adapters(x_exo, sel3)
    sim_loss = 0.5 * (m1.mean() + m2.mean())
    return x1m, x2m, x3m, sim_loss

def _ppcl_apply_infer_pair(x1: torch.Tensor, x2: torch.Tensor, *, x_exo: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    global ppcl_enabled, ppcl_mode, ppcl_adapter_bank, ppcl_router, ppcl_topL, ppcl_gamma, ppcl_router_M
    if not ppcl_enabled or ppcl_mode != "infer" or ppcl_adapter_bank is None or ppcl_router is None:
        return x1, x2, x_exo
    if ppcl_router.num_tasks() <= 0 or ppcl_adapter_bank.num_tasks() <= 0:
        return x1, x2, x_exo
    from adapters import MixtureSpec
    from task_router import extract_r
    device = x1.device
    r1 = extract_r(x1, M=int(ppcl_router_M))
    r2 = extract_r(x2, M=int(ppcl_router_M))
    global ppcl_router_type
    rt = str(ppcl_router_type or "subspace").strip().lower()
    if rt == "subspace":
        e1, tids = ppcl_router.residuals(r1, device=device, normalize=True)
        e2, _ = ppcl_router.residuals(r2, device=device, normalize=True)
        p1 = torch.softmax((-float(ppcl_gamma) * e1), dim=1)
        p2 = torch.softmax((-float(ppcl_gamma) * e2), dim=1)
        p = 0.5 * (p1 + p2)
        L = int(min(int(ppcl_topL), int(p.shape[1])))
        vals, idx = torch.topk(p, k=L, dim=1)
        tid_tensor = torch.tensor(tids, device=device, dtype=torch.long)
        task_ids = tid_tensor[idx]
        weights = vals / (vals.sum(dim=1, keepdim=True).clamp(min=1e-12))
        mix = MixtureSpec(task_ids=task_ids, weights=weights)
    elif rt in ("whitened_subspace", "whitened-subspace", "ws"):
        e1, tids = ppcl_router.augmented_residual_scores(r1, device=device)
        e2, _ = ppcl_router.augmented_residual_scores(r2, device=device)
        e = 0.5 * (e1 + e2)
        p = torch.softmax((-float(ppcl_gamma) * e), dim=1)
        L = int(min(int(ppcl_topL), int(p.shape[1])))
        vals, idx = torch.topk(p, k=L, dim=1)
        tid_tensor = torch.tensor(tids, device=device, dtype=torch.long)
        task_ids = tid_tensor[idx]
        weights = vals / (vals.sum(dim=1, keepdim=True).clamp(min=1e-12))
        mix = MixtureSpec(task_ids=task_ids, weights=weights)
    elif rt in ("mean_cosine", "mean-cosine", "mean"):
        s1, tids = ppcl_router.cosine_scores(r1, device=device)
        s2, _ = ppcl_router.cosine_scores(r2, device=device)
        s = 0.5 * (s1 + s2)
        L = int(min(int(ppcl_topL), int(s.shape[1])))
        vals, idx = torch.topk(s, k=L, dim=1)
        tid_tensor = torch.tensor(tids, device=device, dtype=torch.long)
        task_ids = tid_tensor[idx]
        if L == 1:
            weights = torch.ones_like(vals)
        else:
            weights = torch.softmax((float(ppcl_gamma) * vals), dim=1)
        mix = MixtureSpec(task_ids=task_ids, weights=weights)
    elif rt in ("kmeans", "k-means", "k_means"):
        d1, tids = ppcl_router.mean_l2_distances(r1, device=device)
        d2, _ = ppcl_router.mean_l2_distances(r2, device=device)
        d = 0.5 * (d1 + d2)
        idx = torch.argmin(d, dim=1, keepdim=True)
        tid_tensor = torch.tensor(tids, device=device, dtype=torch.long)
        task_ids = tid_tensor[idx]
        weights = torch.ones((int(task_ids.shape[0]), 1), device=device, dtype=torch.float32)
        mix = MixtureSpec(task_ids=task_ids, weights=weights)
    elif rt in ("oracle", "ppcl_oracle", "gt"):
        global ppcl_oracle_task_id
        tid = int(ppcl_oracle_task_id)
        B = int(r1.shape[0])
        task_ids = torch.full((B, 1), tid, device=device, dtype=torch.long)
        weights = torch.ones((B, 1), device=device, dtype=torch.float32)
        mix = MixtureSpec(task_ids=task_ids, weights=weights)
    else:
        raise ValueError(f"Unsupported ppcl_router_type={rt}")
    x1m = ppcl_adapter_bank.forward_mixture(x1, mix)
    x2m = ppcl_adapter_bank.forward_mixture(x2, mix)
    x3m = ppcl_adapter_bank.forward_mixture(x_exo, mix) if x_exo is not None else None
    return x1m, x2m, x3m


def train_with_uniform(train_loader, models_dict, model_uniform, loss_criterion, optimizer, optimizer_attention, epoch, shuffle=True, phase=0, use_exo=False, use_triplet_loss=False, use_RN=False):
    global continual_algo, l2p_enabled, l2p_mode, l2p_sim_lambda, l2p_optimizer, ppcl_adapter_optimizer, args

    av_meters = {'batch_time': AverageMeter(), 'data_time': AverageMeter(), 'losses': AverageMeter(),
                 'ranking_losses': AverageMeter(), 'ranking_losses_uniform': AverageMeter(),
                 'acc': AverageMeter(), 'acc_uniform': AverageMeter()}

    for k in models_dict.keys():
        models_dict[k].train()
    if model_uniform is not None:
        model_uniform.train()

    end = time.time()
    optimizer.zero_grad()

    for i, inputs in enumerate(train_loader):
        if use_exo:
            clean_inputs = (inputs[0], inputs[1], inputs[2], inputs[3])
        else:
            clean_inputs = (inputs[0], inputs[1], inputs[2])

        if continual_algo is not None and hasattr(continual_algo, "mix_in_replay"):
            cur_bs = int(clean_inputs[0].size(0))
            clean_inputs = continual_algo.mix_in_replay(cur_batch=clean_inputs, cur_batch_size=cur_bs)

        if use_exo:
            input1, input2, input_exo, target = clean_inputs
        else:
            input1, input2, target = clean_inputs
            input_exo = None

        av_meters['data_time'].update(time.time() - end)
        input_var1 = torch.autograd.Variable(input1.cuda(), requires_grad=True)
        input_var2 = torch.autograd.Variable(input2.cuda(), requires_grad=True)
        target = torch.autograd.Variable(target.cuda().long(), requires_grad=False)
        input_exo_var = torch.autograd.Variable(input_exo.cuda(), requires_grad=True) if use_exo else None

        l2p_sim_loss = torch.zeros((), device=input_var1.device, dtype=input_var1.dtype)
        if l2p_enabled and l2p_mode == "train":
            input_var1, input_var2, input_exo_var, l2p_sim_loss = _l2p_apply_pair(
                input_var1, input_var2, x_exo=input_exo_var if use_exo else None, training=True
            )

        input_var1 = _ppcl_apply_train(input_var1)
        input_var2 = _ppcl_apply_train(input_var2)
        if use_exo and input_exo_var is not None:
            input_exo_var = _ppcl_apply_train(input_exo_var)

        output1, output2, sq1_dict, sq2_dict = {}, {}, {}, {}
        ranking_loss = 0


        for k in models_dict.keys():
            if use_exo and input_exo_var is not None:
                bs = input_var1.size(0)
                in1_combined = torch.cat([input_var1, input_exo_var], dim=0)
                in2_combined = torch.cat([input_var2, input_exo_var], dim=0)
                out1_c = models_dict[k](in1_combined)
                out2_c = models_dict[k](in2_combined)

                if isinstance(out1_c, tuple) and len(out1_c) >= 2:
                    p1_c, s1_c = out1_c[0], out1_c[-1]
                    p2_c, s2_c = out2_c[0], out2_c[-1]
                    pred1 = (p1_c[:bs] + p1_c[bs:]) / 2.0
                    pred2 = (p2_c[:bs] + p2_c[bs:]) / 2.0
                    sq1 = (s1_c[:bs] + s1_c[bs:]) / 2.0 if s1_c is not None else None
                    sq2 = (s2_c[:bs] + s2_c[bs:]) / 2.0 if s2_c is not None else None
                else:
                    pred1 = (out1_c[:bs] + out1_c[bs:]) / 2.0
                    pred2 = (out2_c[:bs] + out2_c[bs:]) / 2.0
                    sq1, sq2 = None, None
            else:
                out1 = models_dict[k](input_var1)
                out2 = models_dict[k](input_var2)
                if isinstance(out1, tuple) and len(out1) >= 2:
                    pred1, sq1 = out1[0], out1[-1]
                    pred2, sq2 = out2[0], out2[-1]
                else:
                    pred1, sq1 = out1, None
                    pred2, sq2 = out2, None

            output1[k] = pred1.mean(dim=1) if pred1.dim() > 2 else pred1
            output2[k] = pred2.mean(dim=1) if pred2.dim() > 2 else pred2
            sq1_dict[k], sq2_dict[k] = sq1, sq2

            loss_cls = loss_criterion(output1[k], target) + loss_criterion(output2[k], target)
            loss_seq = compute_seq_loss(sq1, sq2)
            ranking_loss += loss_cls + getattr(args, 'seq_loss_coef', 1.0) * loss_seq

        all_losses = ranking_loss

        if l2p_enabled and l2p_mode == "train":
            all_losses = all_losses + (float(l2p_sim_lambda) * l2p_sim_loss)

        if continual_algo is not None:
            aname = getattr(continual_algo, "name", "")
            student_z = (output1[list(models_dict.keys())[0]], output2[list(models_dict.keys())[0]])

            if aname == "ewc":
                all_losses = all_losses + continual_algo.regularization_loss()
            elif aname == "lwf":
                _exo_for_algo = input_exo_var if use_exo else None
                l_loss = continual_algo.lwf_loss(
                    inputs=(input_var1, input_var2, _exo_for_algo),
                    student_z=student_z, models=models_dict, model_uniform=model_uniform,
                    use_exo=use_exo, use_RN=use_RN
                )
                all_losses = all_losses + l_loss
            elif aname == "derpp":
                d_loss = continual_algo.distill_loss(student_z)
                all_losses = all_losses + d_loss

        try:
            if not torch.isfinite(all_losses.detach()).all().item():
                optimizer.zero_grad(set_to_none=True)
                if ppcl_adapter_optimizer is not None: ppcl_adapter_optimizer.zero_grad(set_to_none=True)
                continue
        except Exception:
            pass

        prec = (cls_accuracy(output1[list(models_dict.keys())[0]], target) + cls_accuracy(output2[list(models_dict.keys())[0]], target)) / 2.0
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

        av_meters['ranking_losses'].update(ranking_loss.item(), input1.size(0))
        av_meters['losses'].update(all_losses.data.item(), input1.size(0))
        av_meters['acc'].update(prec, input1.size(0))
        av_meters['batch_time'].update(time.time() - end)
        end = time.time()

        if i % getattr(args, 'print_freq', 10) == 0:
            console_log_train(av_meters, epoch, i, len(train_loader))

    tensorboard_log_with_uniform(av_meters, 'train', epoch)
    if l2p_enabled and l2p_mode == "train" and l2p_pool is not None:
        l2p_pool.update_frequency()
    return phase

def validate(val_loader, models_dict, loss_criterion, epoch, use_exo=False, use_RN=False):
    global l2p_enabled, l2p_mode, args

    av_meters = {'batch_time': AverageMeter(), 'losses': AverageMeter(),
                 'ranking_losses': AverageMeter(), 'acc': AverageMeter()}

    for k in models_dict.keys():
        models_dict[k].eval()

    end = time.time()
    feature_list, label_list = [], []

    with torch.no_grad():
        for i, inputs in enumerate(val_loader):
            if use_exo:
                input1, input2, input_exo, target, _, _, _ = inputs
            else:
                input1, input2, target, _, _, _ = inputs
                input_exo = None

            input_var1 = torch.autograd.Variable(input1.cuda())
            input_var2 = torch.autograd.Variable(input2.cuda())
            target = torch.autograd.Variable(target.cuda().long())
            input_exo_var = torch.autograd.Variable(input_exo.cuda()) if use_exo else None

            if l2p_enabled and l2p_mode == "infer":
                input_var1, input_var2, input_exo_var, _ = _l2p_apply_pair(
                    input_var1, input_var2, x_exo=input_exo_var if use_exo else None, training=False
                )

            input_var1, input_var2, input_exo_var = _ppcl_apply_infer_pair(input_var1, input_var2, x_exo=input_exo_var)

            output1, output2 = {}, {}

            for k in models_dict.keys():
                if use_exo and input_exo_var is not None:
                    bs = input_var1.size(0)
                    in1_combined = torch.cat([input_var1, input_exo_var], dim=0)
                    in2_combined = torch.cat([input_var2, input_exo_var], dim=0)
                    out1_c = models_dict[k](in1_combined)
                    out2_c = models_dict[k](in2_combined)

                    if isinstance(out1_c, tuple) and len(out1_c) >= 2:
                        p1_c, s1_c = out1_c[0], out1_c[-1]
                        p2_c, s2_c = out2_c[0], out2_c[-1]
                        pred1 = (p1_c[:bs] + p1_c[bs:]) / 2.0
                        pred2 = (p2_c[:bs] + p2_c[bs:]) / 2.0
                        sq1 = (s1_c[:bs] + s1_c[bs:]) / 2.0 if s1_c is not None else None
                        sq2 = (s2_c[:bs] + s2_c[bs:]) / 2.0 if s2_c is not None else None
                    else:
                        pred1 = (out1_c[:bs] + out1_c[bs:]) / 2.0
                        pred2 = (out2_c[:bs] + out2_c[bs:]) / 2.0
                        sq1, sq2 = pred1, pred2
                else:
                    out1 = models_dict[k](input_var1)
                    out2 = models_dict[k](input_var2)
                    if isinstance(out1, tuple) and len(out1) >= 2:
                        pred1, sq1 = out1[0], out1[-1]
                        pred2, sq2 = out2[0], out2[-1]
                    else:
                        pred1, sq1 = out1, out1
                        pred2, sq2 = out2, out2

                output1[k] = pred1.mean(dim=1) if pred1.dim() > 2 else pred1
                output2[k] = pred2.mean(dim=1) if pred2.dim() > 2 else pred2

                feat1 = sq1.mean(dim=1) if sq1 is not None and sq1.dim() > 2 else output1[k]
                feat2 = sq2.mean(dim=1) if sq2 is not None and sq2.dim() > 2 else output2[k]

                feature_list.append(feat1.cpu())
                feature_list.append(feat2.cpu())
                label_list.append(target.cpu())
                label_list.append(target.cpu())

            ranking_loss = 0
            for k in models_dict.keys():
                ranking_loss += loss_criterion(output1[k], target) + loss_criterion(output2[k], target)
            all_losses = ranking_loss

            prec = (cls_accuracy(output1[list(models_dict.keys())[0]], target) + cls_accuracy(output2[list(models_dict.keys())[0]], target)) / 2.0

            av_meters['ranking_losses'].update(ranking_loss.item(), input1.size(0))
            av_meters['losses'].update(all_losses.data.item(), input1.size(0))
            av_meters['acc'].update(prec, input1.size(0))
            av_meters['batch_time'].update(time.time() - end)
            end = time.time()

            if i % getattr(args, 'print_freq', 10) == 0:
                console_log_test(av_meters, i, len(val_loader))

    all_features = torch.cat(feature_list, dim=0).cuda()
    all_labels = torch.cat(label_list, dim=0).cuda()

    r1, r5, mAP = retreival_metrics(all_features, all_labels)

    auc_value = 0.0
    try:
        feats1 = all_features[0::2]
        feats2 = all_features[1::2]
        labels1 = all_labels[0::2]
        labels2 = all_labels[1::2]
        preds_dist = torch.sum((F.normalize(feats1, p=2, dim=1) - F.normalize(feats2, p=2, dim=1)) ** 2, dim=1)
        gt_is_same = (labels1 == labels2)
        fpr, tpr, thresholds = roc_curve(gt_is_same.cpu().numpy(), preds_dist.cpu().numpy(), pos_label=False)
        auc_value = auc(fpr, tpr)
    except Exception as e:
        print(f"[警告] AUC 计算失败: {e}")

    print((f'Testing Results: Cls Acc {av_meters["acc"].avg:.4f} | '
           f'Rank-1: {r1:.4f} | Rank-5: {r5:.4f} | mAP: {mAP:.4f} | AUC: {auc_value:.4f}'))

    tensorboard_log(av_meters, 'val', epoch)
    if writer is not None:
        writer.add_scalar('val/mAP', mAP, epoch)
        writer.add_scalar('val/Rank-1', r1, epoch)
        writer.add_scalar('val/AUC', auc_value, epoch)

    return {"mAP": mAP, "Rank-1": r1, "AUC": auc_value}

def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    global args
    filename = '_'.join((args.snapshot_pref, 'cvsv_model', filename))
    if not os.path.exists(os.path.dirname(filename)):
        os.makedirs(os.path.dirname(filename))
    torch.save(state, filename)
    if is_best:
        best_name = '_'.join((args.snapshot_pref, 'model_best.pth.tar'))
        shutil.copyfile(filename, best_name)

class AverageMeter(object):
    def __init__(self): self.reset()
    def reset(self): self.val = 0; self.avg = 0; self.sum = 0; self.count = 0
    def update(self, val, n=1): self.val = val; self.sum += val * n; self.count += n; self.avg = self.sum / self.count

def console_log_train(av_meters, epoch, iter, epoch_len):
    print(('Epoch: [{0}][{1}/{2}]\t'
           'Time: {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
           'Loss: {loss.val:.4f} ({loss.avg:.4f})\t'
           'Cls_Acc: {acc.val:.3f} ({acc.avg:.3f})'.format(
               epoch, iter, epoch_len, batch_time=av_meters['batch_time'],
               loss=av_meters['losses'], acc=av_meters['acc'])))

def console_log_test(av_meters, iter, test_len):
    print(('Test: [{0}/{1}]\t'
           'Time: {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
           'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
           'Cls_Acc {acc.val:.3f} ({acc.avg:.3f})'.format(
               iter, test_len, batch_time=av_meters['batch_time'], loss=av_meters['losses'],
               acc=av_meters['acc'])))

def tensorboard_log(av_meters, mode, epoch):
    global writer
    if writer is None: return
    writer.add_scalar(mode+'/total_loss', av_meters['losses'].avg, epoch)
    writer.add_scalar(mode+'/cls_acc', av_meters['acc'].avg, epoch)

def tensorboard_log_with_uniform(av_meters, mode, epoch):
    tensorboard_log(av_meters, mode, epoch)
