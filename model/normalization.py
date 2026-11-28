import torch
from pre_process import KasualConfig
class LayerNormalization(torch.nn.Module):
    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()
        self.emb_dim = emb_dim
        self.eps = eps
        self.scale = torch.nn.Parameter(torch.ones(emb_dim))
        self.shift = torch.nn.Parameter(torch.zeros(emb_dim))
    
    def forward(self, x: torch.Tensor):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True,unbiased=False)
        return self.scale * (x - mean) / torch.sqrt(var + self.eps) + self.shift



class RMSNorm(torch.nn.Module):
    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        rms_inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms_inv * self.weight

class KimiNorm(torch.nn.Module):
    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(emb_dim))
    
    def forward(self, x):
        dtype = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)

def build_norm(config: KasualConfig):
    if config.model_params.norm == 'rmsnorm':
        return RMSNorm(config.model_params.embedding_dim, eps=config.model_params.norm_eps)
    elif config.model_params.norm == 'layernorm':
        return LayerNormalization(config.model_params.embedding_dim, eps=config.model_params.norm_eps)
    elif config.model_params.norm == 'kimi':
        return KimiNorm(config.model_params.embedding_dim, eps=config.model_params.norm_eps)
        
    