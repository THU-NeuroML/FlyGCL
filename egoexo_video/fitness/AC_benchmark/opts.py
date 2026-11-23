import argparse
import os


parser = argparse.ArgumentParser(description="EgoExo-Fitness action classification")

parser.add_argument("--num_samples", default=10, type=int)
parser.add_argument("--input_size", default=512, type=int)
parser.add_argument("--num_classes", default=None, type=int)
parser.add_argument("--hidden_dim", default=256, type=int)
parser.add_argument("--dropout", default=0.1, type=float)

parser.add_argument("--train_list", default=None, type=str)
parser.add_argument("--val_list", default=None, type=str)
parser.add_argument("--annotation_file", default=None, type=str)
parser.add_argument("--annotation_root", default=None, type=str)
parser.add_argument("--root_path", default=None, type=str)
parser.add_argument("--feat_root", default=None, type=str)
parser.add_argument("--use_exo", action="store_true", default=False)
parser.add_argument("--exo_root_path", default=None, type=str)
parser.add_argument("--allow_multi_label_first", action="store_true", default=False)
parser.add_argument(
    "--ac_multiview_mode",
    default="single",
    type=str,
    choices=["single", "paired_official_mixed", "ego_anchor_exo_aux"],
)
parser.add_argument("--paired_same_subset_only", action="store_true", default=True)
parser.add_argument("--ac_aux_anchor_loss_weight", default=0.0, type=float)

parser.add_argument("--epochs_per_task", type=int, default=1)
parser.add_argument("--num_tasks", type=int, default=4)
parser.add_argument("--n", type=int, default=50)
parser.add_argument("--m", type=int, default=30)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--randomize_order", action="store_true", default=True)
parser.add_argument("--no_randomize_order", action="store_true")
parser.add_argument("--continual_algorithm", type=str, default="none")
parser.add_argument("--continual_algorithm_buffer_ratio", type=float, default=0.2)
parser.add_argument("--continual_algorithm_replay_batch_ratio", type=float, default=0.2)
parser.add_argument("--continual_algorithm_distill_alpha", type=float, default=0.5)
parser.add_argument("--ewc_lambda", type=float, default=1e-2)
parser.add_argument("--ewc_gamma", type=float, default=1.0)
parser.add_argument("--ewc_fisher_batches", type=int, default=50)
parser.add_argument("--lwf_alpha", type=float, default=0.5)

parser.add_argument("--flyprompt_enabled", action="store_true", default=False)
parser.add_argument("--flyprompt_init_std", type=float, default=0.01)
parser.add_argument("--flyprompt_gate_init", type=float, default=0.01)
parser.add_argument("--flyprompt_router_temperature", type=float, default=1.0)
parser.add_argument("--ppcl_enabled", action="store_true", default=False)
parser.add_argument("--ppcl_router_type", type=str, default="subspace")
parser.add_argument("--ppcl_router_M", type=int, default=1)
parser.add_argument("--ppcl_subspace_k", type=int, default=16)
parser.add_argument("--ppcl_topL", type=int, default=2)
parser.add_argument("--ppcl_gamma", type=float, default=15.0)
parser.add_argument("--ppcl_eps", type=float, default=1e-6)
parser.add_argument("--ppcl_adapter_bottleneck", type=int, default=64)
parser.add_argument("--ppcl_adapter_gate_init", type=float, default=0.01)
parser.add_argument("--ppcl_identity_ablation", action="store_true", default=False)
parser.add_argument("--ppcl_router_fallback", action="store_true", default=False)
parser.add_argument("--ppcl_router_conf_threshold", type=float, default=0.0)

parser.add_argument("--l2p_enabled", action="store_true", default=False)
parser.add_argument("--l2p_pool_size", type=int, default=20)
parser.add_argument("--l2p_topk", type=int, default=2)
parser.add_argument("--l2p_adapter_bottleneck", type=int, default=64)
parser.add_argument("--l2p_adapter_gate_init", type=float, default=0.01)
parser.add_argument("--l2p_sim_lambda", type=float, default=0.5)
parser.add_argument("--l2p_diversed_selection", action="store_true", default=True)
parser.add_argument("--l2p_batchwise_selection", action="store_true", default=False)
parser.add_argument("--l2p_force_task_id_train", action="store_true", default=False)
parser.add_argument("--l2p_no_force_task_id_train", action="store_true")

parser.add_argument("--dualprompt_enabled", action="store_true", default=False)
parser.add_argument("--dualprompt_g_prompt_len", type=int, default=5)
parser.add_argument("--dualprompt_e_prompt_len", type=int, default=5)
parser.add_argument("--dualprompt_top_k", type=int, default=1)
parser.add_argument("--dualprompt_init_std", type=float, default=0.02)
parser.add_argument("--dualprompt_alpha_g", type=float, default=1.0)
parser.add_argument("--dualprompt_alpha_e", type=float, default=1.0)
parser.add_argument("--dualprompt_use_task_id_train", action="store_true", default=True)
parser.add_argument("--dualprompt_no_task_id_train", action="store_true")
parser.add_argument("--dualprompt_use_task_id_eval", action="store_true", default=False)
parser.add_argument("--dualprompt_key_loss_weight", type=float, default=0.0)
parser.add_argument("--dualprompt_learnable_alpha", action="store_true", default=False)

parser.add_argument("--lr", "--learning-rate", default=1e-4, type=float)
parser.add_argument("--head_lr_multiplier", default=5.0, type=float)
parser.add_argument("--prompt_lr_multiplier", default=30.0, type=float)
parser.add_argument("--adapter_lr_multiplier", default=30.0, type=float)
parser.add_argument("--eval_task_masked_diagnostics", action="store_true", default=False)
parser.add_argument("--save_diagnostics", action="store_true", default=False)
parser.add_argument("--eval_disjoint_blurry_diagnostics", action="store_true", default=False)
parser.add_argument("--ac_router_logit_prior", action="store_true", default=False)
parser.add_argument("--ac_router_logit_prior_beta", type=float, default=0.0)
parser.add_argument("--ac_router_logit_prior_source", type=str, default="auto", choices=["auto", "flyprompt", "ppcl"])
parser.add_argument("--ac_prototype_calibration", action="store_true", default=False)
parser.add_argument("--ac_prototype_lambda", type=float, default=0.0)
parser.add_argument("--ac_prototype_temperature", type=float, default=10.0)
parser.add_argument("--batch_size", default=32, type=int)
parser.add_argument("--workers", default=4, type=int)
parser.add_argument("--output_root", default="exps/fitness_ac_none_blurry", type=str)
parser.add_argument("--print_freq", default=10, type=int)
parser.add_argument("--dry_run", action="store_true", default=False)
parser.add_argument("--dry_run_max_batches", type=int, default=2)
parser.add_argument("--dry_run_num_tasks", type=int, default=1)


def update_paths_from_args(args):
    if getattr(args, "feat_root", None) and not getattr(args, "root_path", None):
        args.root_path = args.feat_root
    if args.output_root is not None:
        os.makedirs(args.output_root, exist_ok=True)
    return args
