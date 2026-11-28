import torch
from model.feed_forward import build_ffn
from model.normalization import build_norm
from pre_process import KasualConfig
from model.kasual_attention import KasualAttention


class KasualBlock(torch.nn.Module):
    def __init__(self, config: KasualConfig, use_shortcut: bool = True):
        super().__init__()
        self.shortcut = use_shortcut
        self.norm1 = build_norm(config)
        self.attention = KasualAttention(config)
        self.norm2 = build_norm(config)
        self.ffn = build_ffn(config)
        self.dropout = torch.nn.Dropout(config.model_params.drop_rate)
    
    def forward(self, x: torch.Tensor, document_ids=None):
        shortcut = x
        x = self.norm1(x)
        x = self.attention(x, document_ids=document_ids)
        x = self.dropout(x)
        if self.shortcut:
            x = x + shortcut
        
        shortcut = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = self.dropout(x)
        if self.shortcut:
            x = x + shortcut
            
        return x