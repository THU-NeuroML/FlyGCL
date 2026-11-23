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
    def __init__(
        self,
        num_tasks=4,
        embed_dim=512,
        num_frames=10,
        M=5000,
        init_std=0.01,
        gate_init=0.01,
        router_temperature=1.0,
    ):
        super().__init__()
        self.num_tasks = num_tasks
        self.rp_head = RPFC(M=M, embed_dim=embed_dim, num_classes=num_tasks)

        self.router_temperature = float(router_temperature)
        self.prompts = nn.Parameter(torch.empty(num_tasks, num_frames, embed_dim))
        nn.init.trunc_normal_(self.prompts, std=float(init_std))
        self.prompt_alpha = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))

        self.current_task = 0

    def forward(self, x):
        if self.training or getattr(self, 'oracle_mode', False):
            p = self.prompts[self.current_task]
            return x + self.prompt_alpha.to(dtype=x.dtype) * p.unsqueeze(0)
        else:
            feat_mean = x.mean(dim=1)
            logits = self.rp_head(feat_mean)

            temp = max(float(self.router_temperature), 1e-6)
            pred_task = (logits / temp).argmax(dim=1)

            p = self.prompts[pred_task]
            return x + self.prompt_alpha.to(dtype=x.dtype) * p

    def init_new_expert(self, task_id):
        """Initialize a new prompt from the mean of the previous prompts."""
        if task_id == 0 or task_id >= self.num_tasks:
            return
        with torch.no_grad():
            mean_prompt = self.prompts[:task_id].mean(dim=0)
            self.prompts[task_id].copy_(mean_prompt)

    @torch.no_grad()
    def collect_features(self, loader, task_id, device):
        """将当前任务的特征全量输入给 RPFC 路由器 (智能兼容字典与元组数据)"""
        self.rp_head.to(device)
        for batch in loader:

            if isinstance(batch, dict):
                x1 = batch['video_feat'].to(device)
                feat1 = x1.mean(dim=1) if x1.dim() > 2 else x1
                labels = torch.full((feat1.size(0),), task_id, dtype=torch.long, device=device)

                self.rp_head.collect(feat1, labels)

                # 如果存在 exo 视角的视频特征，也一并收集
                if 'exo_video_feat' in batch and batch['exo_video_feat'] is not None:
                    x2 = batch['exo_video_feat'].to(device)
                    feat2 = x2.mean(dim=1) if x2.dim() > 2 else x2
                    self.rp_head.collect(feat2, labels)


            else:
                x1 = batch[0].to(device)
                x2 = batch[1].to(device)

                # 提取视频特征用于构建路由库 (增加维度保护以防万一)
                feat1 = x1.mean(dim=1) if x1.dim() > 2 else x1
                feat2 = x2.mean(dim=1) if x2.dim() > 2 else x2
                labels = torch.full((feat1.size(0),), task_id, dtype=torch.long, device=device)

                self.rp_head.collect(feat1, labels)
                self.rp_head.collect(feat2, labels)

        self.rp_head.update()


class FlyPromptWrapper(nn.Module):
    def __init__(self, base_model, prompt_module):
        super().__init__()
        self.base_model = base_model
        self.prompt_module = prompt_module

    def forward(self, x):
        if isinstance(x, dict):

            x_prompted = {k: v for k, v in x.items()}
            x_prompted['video_feat'] = self.prompt_module(x['video_feat'])
            # 如果存在 exo 视觉特征，也给它加上 Prompt
            if 'exo_video_feat' in x_prompted:
                x_prompted['exo_video_feat'] = self.prompt_module(x['exo_video_feat'])
            return self.base_model(x_prompted)
        else:

            x_prompted = self.prompt_module(x)
            return self.base_model(x_prompted)
