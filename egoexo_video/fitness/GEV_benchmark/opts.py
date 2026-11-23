import argparse
import os

parser = argparse.ArgumentParser(description="EgoExo-Fitness GEV benchmark")


parser.add_argument("--n", type=int, default=50)
parser.add_argument("--m", type=int, default=30)
parser.add_argument('--num_samples', default=10, type=int, help='每个视频采样的帧数 (CVSV 默认为 16，但在特征实验中建议与 CVSD 保持一致 10)')
parser.add_argument('--attention', action='store_true', help='是否在 RAAN/CAT 中使用注意力机制')
parser.add_argument('--num_filters', default=1, type=int, help='RAAN 滤波器数量')
parser.add_argument('--input_size', default=512, type=int, help='输入特征维度 (CLIP 为 512, I3D 为 1024)')


parser.add_argument('--train_list', default='annotations/fitness_train.txt', type=str, help='训练对列表')
parser.add_argument('--val_list', default='annotations/fitness_val.txt', type=str, help='测试对列表')
parser.add_argument('--root_path', default='../data/egoexo_fitness/processed_features', type=str, help='特征文件存放根目录')
parser.add_argument('--use_exo', action='store_true', help='Use third-person reference features')
parser.add_argument('--exo_root_path', default=None, type=str, help='Exo 特征根目录 (若不同)')


parser.add_argument('--config', default=None, help='CVSV 官方 YML 配置文件路径')
parser.add_argument('--debug', default=False, action='store_true', help='调试模式')
parser.add_argument('--pair', default=True, action='store_true', help='是否使用成对数据进行验证 (CVSV 必须)')
parser.add_argument('--dist', type=str, default='NormL2', help='推理时的得分计算距离度量 (如 NormL2, Cosine)')

# 损失函数开关 (对应双引擎中的语义引导)
parser.add_argument('--use_txt', default=False, action='store_true', help='使用文本特征损失 (Language-guided)')
parser.add_argument('--use_neg_txt', default=False, action='store_true', help='使用负样本文本损失')
parser.add_argument('--use_gumbel', default=False, action='store_true', help='使用 Gumbel 序列损失')
parser.add_argument('--gt_type', type=str, default='sort', help='Gumbel 损失的 Ground Truth 类型')


# 1-Epoch OCL 设定
parser.add_argument("--epochs_per_task", type=int, default=1)
parser.add_argument("--num_tasks", type=int, default=4)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--continual_algorithm", type=str, default="none", help="er, derpp, ewc, lwf, etc.")

# FlyPrompt+ 引擎
parser.add_argument("--flyprompt_enabled", action="store_true", default=False)

# VISTA+ (PPCL) 引擎
parser.add_argument("--ppcl_enabled", action="store_true", default=False)
parser.add_argument("--ppcl_router_type", type=str, default="whitened_subspace")
parser.add_argument("--ppcl_router_M", type=int, default=1)
parser.add_argument("--ppcl_subspace_k", type=int, default=32)
parser.add_argument("--ppcl_topL", type=int, default=2)
parser.add_argument("--ppcl_gamma", type=float, default=15.0)
parser.add_argument("--ppcl_adapter_bottleneck", type=int, default=128)


parser.add_argument('--lr', '--learning-rate', default=1e-4, type=float, help='初始学习率')
parser.add_argument('--lr_decay', action='store_true', help='是否使用学习率衰减策略')
parser.add_argument('--batch_size', default=32, type=int, help='Batch 大小')
parser.add_argument('--workers', default=8, type=int, help='DataLoader 线程数')
parser.add_argument('--output_root', default='exps/continual_cvsv/', type=str, help='结果输出根目录')


parser.add_argument('--triplet_loss', action='store_true', help='是否使用三元组损失')
parser.add_argument('--rank_aware_loss', action='store_true', help='是否使用排名感知损失')
parser.add_argument('--m1', default=1.0, type=float, help='Margin 1')


parser.add_argument('--disparity_loss', action='store_true', help='Legacy CVSD flag')
parser.add_argument('--relation_network', action='store_true', help='Legacy CVSD flag')
parser.add_argument('--diversity_loss', action='store_true', help='Legacy CVSD flag')
parser.add_argument('--lambda_param', default=0.1, type=float, help='Legacy CVSD flag')
parser.add_argument('--eval_freq', default=1, type=int, help='Legacy CVSD flag')
parser.add_argument('--print_freq', default=10, type=int, help='Legacy CVSD flag')

parser.add_argument("--text_feat_path", default="GEV_benchmark/annotations/text_features.npz")
parser.add_argument("--gev_label_path", default="GEV_benchmark/annotations/gev_labels.npz")


def update_paths_from_args(args):
    """
    根据 output_root 自动更新各种保存路径的辅助函数
    """
    if args.output_root is not None:
        if not os.path.exists(args.output_root):
            os.makedirs(args.output_root)

    return args
