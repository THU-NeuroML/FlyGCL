import argparse
import os
parser = argparse.ArgumentParser(description="PyTorch implementation of Rank-aware Attention Network for Cross-view Referenced Skill Assessment")

# ============================= Model Configs ================================

parser.add_argument("--n", type=int, default=50)
parser.add_argument("--m", type=int, default=30)
parser.add_argument('--attention', action='store_true', default=True)
parser.add_argument('--num_filters', type=int, default=3)
parser.add_argument('--diversity_loss', action='store_true', default=True)
parser.add_argument('--disparity_loss', action='store_true', default=True)
parser.add_argument('--rank_aware_loss', action='store_true', default=True)
parser.add_argument('--lambda_param', type=float, default=0.1, help='weight of the diversity loss')
parser.add_argument('--m1', type=float, default=1.0, help='margin for ranking loss')
parser.add_argument('--m2', type=float, default=0.05, help='margin for disparity loss')
parser.add_argument('--m3', type=float, default=0.15, help='margin for rank aware loss')

# =========================== Learning Configs ===============================
parser.add_argument('--epochs', default=2000, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--transform', action='store_true', default=True)
parser.add_argument('-b', '--batch-size', default=128, type=int,
                    metavar='N', help='mini-batch size (default: 128)')
parser.add_argument('--lr', '--learning-rate', default=0.0001, type=float,
                    metavar='LR', help='initial learning rate')

# ============================ Monitor Configs ===============================
parser.add_argument('--print-freq', '-p', default=20, type=int,
                    metavar='N', help='print frequency (default: 20)')
parser.add_argument('--eval-freq', '-ef', default=10, type=int,
                    metavar='N', help='evaluation frequency (default: 10)')

# ============================ Runtime Configs ===============================
parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
                    help='number of data loading workers (default: 4)')
parser.add_argument('-e', '--evaluate', dest='evaluate', action='store_true', default=False,
                    help='evaluate model on validation set')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('--gpus', nargs='+', type=int, default=None)

parser.add_argument('--train_list', type=str, default='annotations/fitness_train.txt')
parser.add_argument('--val_list', type=str, default='annotations/fitness_val.txt')


parser.add_argument("--root_path", default="../data/egoexo_fitness/processed_features")
parser.add_argument("--exo_root_path", default=None)
parser.add_argument("--resume_train", action="store_true")
parser.add_argument("--resume_ckpt", default=None)
parser.add_argument("--use_gpu_num", default="0")
parser.add_argument("--action_select", default="06,13,14,15,18,20")
parser.add_argument("--snapshot_pref", default=None)
parser.add_argument("--run_folder", default=None)
parser.add_argument("--use_exo", action="store_true")
parser.add_argument("--triplet_loss", action="store_true")
parser.add_argument("--relation_network", action="store_true")
parser.add_argument("--num_samples", type=int, default=10)
parser.add_argument("--input_size", type=int, default=1024)


def update_paths_from_args(args):
    if args.snapshot_pref is None:
        args.snapshot_pref = os.path.join(args.output_root, "checkpoints")
    if args.run_folder is None:
        args.run_folder = os.path.join(args.output_root, "runs")
