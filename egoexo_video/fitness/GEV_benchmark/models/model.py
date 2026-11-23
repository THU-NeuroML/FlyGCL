import torch
import torch.nn as nn
import sys


from models.video_encoder import Video_Encoder
from models.modal_fuser import Modal_Fuser
from models.MLP import MLP_block

# 这是一个用来适配 GEV 官方传参方式的配置类 (Mock Config)

class GEVConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class GEVModel(nn.Module):
    """Cross-modal verification of exercise execution against text guidance."""
    def __init__(self,
                 dim_embedding=512,  # 假设你提取的 CLIP 特征维度为 512 (如果是 768 请根据实际特征更改)
                 num_heads=8,
                 dropout=0.1,
                 freeze_backbone=False):
        super(GEVModel, self).__init__()

        self.freeze_backbone = freeze_backbone


        # 1. 构造适配 GEV 源码的配置对象 (严格对齐 _C 配置节点命名)
        self.encoder_cfg = GEVConfig(
            hidden_dim=dim_embedding,
            src_dim=dim_embedding,
            tgt_dim=dim_embedding,
            num_head=num_heads,
            num_layer=2,
            dim_ffm=2048,
            dropout=dropout
        )

        self.fuser_cfg = GEVConfig(
            hidden_dim=dim_embedding,
            memory_dim=dim_embedding,
            tgt_dim=dim_embedding,
            num_head=num_heads,
            num_layer=2,
            dim_ffm=2048,
            dropout=dropout
        )

        # 2. 实例化官方的 Video Encoder (强化视频帧时序)
        self.vid_encoder = Video_Encoder(arch='Tr_Enc', cfg=self.encoder_cfg)

        # 3. 实例化官方的 Modal Fuser (跨模态注意力验证器)
        self.modal_fuser = Modal_Fuser(arch='Tr_Dec', cfg=self.fuser_cfg)

        # 4. 实例化分类器 (MLP)
        self.classifier = MLP_block(in_dim=dim_embedding * 2, out_dim=1)


    def train(self, mode=True):
        """
        重写 train() 以支持 CL 脚本中的冻结主干逻辑 (如果需要)
        """
        super(GEVModel, self).train(mode)
        if self.freeze_backbone:
            print('Freezing Video Encoder (acting as backbone).')
            for param in self.vid_encoder.parameters():
                param.requires_grad = False


    def forward(self, data, embed=False):
        import torch.nn.functional as F  # 确保导入 F

        # 1. 解析多模态字典数据
        lan_feat = data['language_feat']
        lan_mask = data['language_mask']
        l_len = data['language_len']

        vid_feat = data['video_feat']
        vid_mask = data['video_mask']
        v_len = data['video_len']


        max_v_len = self.vid_encoder.pos_embed.size(1)  # 获取官方硬编码的 111
        curr_v_len = vid_feat.size(1)

        if curr_v_len < max_v_len:
            pad_len = max_v_len - curr_v_len
            # 将 [Batch, 10, Dim] 填充到 [Batch, 111, Dim]，填充值为 0
            vid_feat = F.pad(vid_feat, (0, 0, 0, pad_len), value=0.0)
            # 将 [Batch, 10] 填充到 [Batch, 111]，多出来的帧全部标记为 True (无效)
            vid_mask = F.pad(vid_mask, (0, pad_len), value=True)
        elif curr_v_len > max_v_len:
            vid_feat = vid_feat[:, :max_v_len, :]
            vid_mask = vid_mask[:, :max_v_len]

        # 2. 视频时序强化 (Video Encoder)
        vid_feat_encoded = self.vid_encoder(vid_feat, src_key_padding_mask=vid_mask, v_len=v_len)

        # 3. 跨模态融合匹配 (Modal Fuser)
        fused_feat = self.modal_fuser(v=vid_feat_encoded, t=lan_feat,
                                      v_mask=vid_mask, t_mask=lan_mask,
                                      t_len=l_len, v_len=v_len)

        # 4. 预测输出
        y_hat = self.classifier(fused_feat)[:, :, 0]


        valid_mask = (~vid_mask).unsqueeze(-1).float()
        sum_feat = torch.sum(vid_feat_encoded * valid_mask, dim=1)
        valid_counts = torch.sum(valid_mask, dim=1).clamp(min=1e-9)
        avg_vid_feat = sum_feat / valid_counts

        if embed:
            return avg_vid_feat

        return y_hat, avg_vid_feat
