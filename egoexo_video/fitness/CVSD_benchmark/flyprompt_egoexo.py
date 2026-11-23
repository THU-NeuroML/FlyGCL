import torch
import torch.nn as nn
import torch.nn.functional as F

class RPFC(nn.Module):
    """Random projection classifier with an analytic readout."""
    def __init__(self, M=5000, ridge=1e4, embed_dim=512, num_classes=4):
        super().__init__()
        self.ridge = ridge
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.M = M

        self.register_buffer('W_rand', torch.randn(embed_dim, M))
        self.register_buffer('Q', torch.zeros(M, num_classes))
        self.register_buffer('G', torch.zeros(M, M))
        self.fc = nn.Linear(self.M, num_classes, bias=False)

        # 冻结所有参数，不由优化器更新
        for param in self.parameters():
            param.requires_grad = False

    def target2onehot(self, targets):
        device = targets.device
        onehot = torch.zeros(targets.size(0), self.num_classes, device=device)
        onehot.scatter_(1, targets.unsqueeze(1), 1)
        return onehot

    @torch.no_grad()
    def collect(self, features, labels):
        features_h = F.relu(features @ self.W_rand)
        Y = self.target2onehot(labels)
        self.Q += features_h.T @ Y
        self.G += features_h.T @ features_h

    @torch.no_grad()
    def update(self):
        device = self.fc.weight.device
        # 加上岭回归惩罚项防止矩阵不可逆
        reg = self.ridge * torch.eye(self.M, device=device)
        Wo = torch.linalg.solve(self.G + reg, self.Q).T
        self.fc.weight.data = Wo

    def forward(self, x):
        x = F.relu(x @ self.W_rand)
        return self.fc(x)


class VideoFlyPrompt(nn.Module):
    def __init__(self, num_tasks=4, embed_dim=512, num_frames=10, M=5000):
        super().__init__()
        self.num_tasks = num_tasks
        self.rp_head = RPFC(M=M, embed_dim=embed_dim, num_classes=num_tasks)


        # 这能让 Prompt 初始时就带有更强的信号，更容易在 1 个 Epoch 内被激活
        self.prompts = nn.Parameter(torch.empty(num_tasks, num_frames, embed_dim))
        nn.init.trunc_normal_(self.prompts, std=0.05)

        self.current_task = 0

    def forward(self, x):
        if self.training or getattr(self, 'oracle_mode', False):
            p = self.prompts[self.current_task]
            return x + p.unsqueeze(0)
        else:
            feat_mean = x.mean(dim=1)
            logits = self.rp_head(feat_mean)


            # 改用 0.8 会让预测结果向 Top-1 倾斜，纠正那些“模棱两可”的错误
            pred_task = (logits / 0.8).argmax(dim=1)

            p = self.prompts[pred_task]
            return x + p

    def init_new_expert(self, task_id):
        """Initialize a new prompt from the mean of the previous prompts."""
        if task_id == 0 or task_id >= self.num_tasks:
            return
        with torch.no_grad():
            mean_prompt = self.prompts[:task_id].mean(dim=0)
            self.prompts[task_id].copy_(mean_prompt)

    @torch.no_grad()
    def collect_features(self, loader, task_id, device):
        """将当前任务的特征全量输入给 RPFC 路由器"""
        self.rp_head.to(device)
        for batch in loader:
            x1 = batch[0].to(device)
            x2 = batch[1].to(device)

            # 提取视频特征用于构建路由库
            feat1 = x1.mean(dim=1)
            feat2 = x2.mean(dim=1)
            labels = torch.full((feat1.size(0),), task_id, dtype=torch.long, device=device)

            self.rp_head.collect(feat1, labels)
            self.rp_head.collect(feat2, labels)

        self.rp_head.update()


class FlyPromptWrapper(nn.Module):
    """Apply a visual prompt to features before evaluating the model."""
    def __init__(self, base_model, prompt_module):
        super().__init__()
        self.base_model = base_model
        self.prompt_module = prompt_module

    def forward(self, x, *args, **kwargs):
        x_prompted = self.prompt_module(x)
        return self.base_model(x_prompted, *args, **kwargs)
