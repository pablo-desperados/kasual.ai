import torch
import torch.nn.functional as F
from pre_process import KasualConfig

class KasualFeedForward(torch.nn.Module):
    def __init__(self, params: KasualConfig.model_params):
        super().__init__()
        self.ffn_type = params.ffn
        self.hidden_dim = params.ffn_hidden_dim
        self.input_dim = params.embedding_dim
        
        self.gate_project = torch.nn.Linear(self.input_dim, self.hidden_dim, bias=False)
        self.up_project = torch.nn.Linear(self.input_dim, self.hidden_dim, bias=False)
        self.down_project = torch.nn.Linear(self.hidden_dim, self.input_dim, bias=False)
    
    def forward(self, x: torch.Tensor):
        return self.down_project(F.silu(self.gate_project(x)) * self.up_project(x)) 


class GeluFeedForward(torch.nn.Module):
    def __init__(self, params: KasualConfig.model_params):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(params.embedding_dim, params.ffn_hidden_dim, bias=False),
            torch.nn.GELU(approximate="tanh"),
            torch.nn.Linear(params.ffn_hidden_dim, params.embedding_dim, bias=False),
        )

    def forward(self, x):
        return self.layers(x)


def build_ffn(config: KasualConfig):
    params = config.model_params
    if params.ffn == 'gated':
        return KasualFeedForward(params)
    elif params.ffn == 'gelu':
        return GeluFeedForward(params)
    