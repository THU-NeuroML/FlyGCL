import torch.nn as nn
import torch

from .transformer import *


class Modal_Fuser(nn.Module):
    def __init__(self, arch=None, cfg=None, return_attn=False):
        super(Modal_Fuser, self).__init__()

        self.arch = arch
        self.return_attn = return_attn

        if self.arch == 'Tr_Dec':
            self.norm1 = LayerNorm(cfg.hidden_dim, eps=1e-5)
            self.norm2 = LayerNorm(cfg.hidden_dim, eps=1e-5)
            self.tgt_mapper = nn.Linear(cfg.tgt_dim, cfg.hidden_dim)
            self.memory_mapper = nn.Linear(cfg.memory_dim, cfg.hidden_dim)
            decoder_layer = TransformerDecoderLayer(d_model=cfg.hidden_dim, nhead=cfg.num_head, dim_feedforward=cfg.dim_ffm, dropout=cfg.dropout,
                                                    activation='relu', layer_norm_eps=1e-5, batch_first=True, return_attn=return_attn)
            decoder_norm = LayerNorm(cfg.hidden_dim, eps=1e-5)
            self.fuser = TransformerDecoder(decoder_layer, cfg.num_layer, decoder_norm, return_attn=return_attn)
        print('modal_fuser architecture: ', self.arch)


    def forward(self, v, t=None, v_mask=None, t_mask=None, v_len=111, t_len=165):
        """
            v: video features
            t: text features
        """
        if self.arch == None:
            return t
        if self.arch == 'Pool_Concat':
            v_mask_ = (~v_mask).int().unsqueeze(-1).expand(v.shape)
            t_ = v_len
            v = torch.sum(v*v_mask_, dim=1) # B, L, hidden_dim -> B, hidden_dim
            v = v / t_.unsqueeze(-1).expand(v.shape)
            v = v.unsqueeze(1)
            v = v.repeat(1, t.shape[1], 1)

            return torch.cat([v, t], dim=-1)
        if self.arch == 'Tr_Dec':
            t = self.tgt_mapper(t)
            v = self.memory_mapper(v)
            if  self.return_attn:
                output, attns_list = self.fuser(t, v, memory_key_padding_mask=v_mask, tgt_key_padding_mask=t_mask)
            else:
                output = self.fuser(t, v, memory_key_padding_mask=v_mask, tgt_key_padding_mask=t_mask)

            v_mask_ = (~v_mask).int().unsqueeze(-1).expand(v.shape)
            t_ = v_len
            v = torch.sum(v*v_mask_, dim=1) # B, L, hidden_dim -> B, hidden_dim
            v = v / t_.unsqueeze(-1).expand(v.shape)
            v = v.unsqueeze(1)
            v = v.repeat(1, t.shape[1], 1)

            if self.return_attn:
                return torch.cat([v, output], dim=-1), attns_list[0]
            return torch.cat([v, output], dim=-1)
