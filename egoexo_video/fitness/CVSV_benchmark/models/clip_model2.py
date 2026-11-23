import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from utils.builder import Builder

class baseline(nn.Module):
    def __init__(self,
                 model_log=False,
                 num_class=20,
                 num_clip=16,
                 dim_embedding=128,
                 feature_encoder='resnet',
                 pretrain=None,
                 dropout=0,
                 concat_sim=False,
                 device='cpu',
                 temperature=13.544,
                 use_TE=False,
                 use_text=False,
                 use_gumbel=False,
                 use_SeqAlign=False,
                 freeze_backbone=True):
        super().__init__()
        self.model_log = model_log
        self.num_clip = num_clip
        self.use_TE = use_TE
        self.scale = 4
        self.use_SeqAlign = use_SeqAlign
        self.freeze_backbone = freeze_backbone
        self.feature_encoder = feature_encoder
        self.pretrain = pretrain
        self.use_text = use_text
        self.use_gumbel = use_gumbel
        self.concat_sim = concat_sim
        self.conv_channels = 64 if self.concat_sim else 64
        self.head = 8
        self.temperature = temperature
        self.dim_embedding = dim_embedding if not self.use_text else 512

        self.backbone, module_builder = self._init_backbone()

        self.seq_features_extractor = module_builder.build_seq_features_extractor()
        self.TE = module_builder.build_transformer_encoder()
        self.embed_head = module_builder.build_embed_head()

        self.vit_dim = 1024
        self.ffn3 = nn.Linear(1024, self.vit_dim)


        self.ffn_gumbel = nn.Linear(self.vit_dim, 512)
        self.dropout = nn.Dropout(dropout)

        # 这个是最终特征输出到分类头的映射
        self.cls_fc = nn.Linear(self.dim_embedding, num_class)
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(1 / 0.07)))
        self.logit_scale2 = nn.Parameter(torch.log(torch.tensor(1 / 0.07)))
        self.initialize_weights()

    def _init_backbone(self):
        module_builder = Builder(num_clip=self.num_clip, pretrain=self.pretrain, use_TE=self.use_TE,
                                 use_gumbel=self.use_gumbel, dim_embedding=self.dim_embedding)

        return None, module_builder

    def initialize_weights(self):
        self._init_ffn(self.ffn3)
        self._init_ffn(self.ffn_gumbel)

    @staticmethod
    def _init_ffn(m):
        torch.nn.init.xavier_uniform_(m.weight)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.constant_(m.bias, 0)

    @staticmethod
    def _init_conv(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def train(self, mode=True):
        super().train(mode)

        if self.backbone is not None:
            if self.freeze_backbone:
                for param in self.backbone.parameters():
                    param.requires_grad = False
            else:
                for param in self.backbone.parameters():
                    param.requires_grad = True

    def forward(self, x, text_token=None, text_token_phrase=None, neg_text_token=None, embed=False, retrieval=False):
        text_feature = None
        all_text_feature = None
        text_feature_phrase = None

        logit_scale = self.logit_scale.exp()
        logit_scale2 = self.logit_scale2.exp()

        if self.feature_encoder == 'clip':

            b, t, d = x.shape


            if not hasattr(self, 'feature_proj') or self.feature_proj.in_features != d:
                self.feature_proj = nn.Linear(d, self.vit_dim).to(x.device)

            x = x.reshape(-1, d)
            x = self.feature_proj(x)  # -> [b*t, vit_dim=1024]
            x = rearrange(x, '(b t) d -> b t d', t=t)


            x = F.relu(self.ffn3(x))
            x = self.TE(x, embedded=True)  # -> [bs, num_clip, 1024]

            if self.use_gumbel:
                x = self.ffn_gumbel(x)

            if self.use_SeqAlign:
                seq_features = x
            else:
                seq_features = None

            x = self.embed_head(x)

            if embed:
                return x
            else:
                embed_x = x

            x = self.dropout(x)
            x = self.cls_fc(x)

            if not self.use_text:
                return x, seq_features

            return x, text_feature, seq_features, embed_x, logit_scale, all_text_feature, text_feature_phrase, logit_scale2
