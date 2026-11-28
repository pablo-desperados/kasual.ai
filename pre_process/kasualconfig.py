import json
from dataclasses import dataclass, fields
from pathlib import Path
import torch.nn.functional as F 
# Plain dict that pydantic reads when it's installed (dev) and Python ignores otherwise. No import needed.
PYDANTIC = {"strict": True, "extra": "forbid"}




@dataclass(frozen=True,  kw_only=True)
class SpecialTokens:
    __pydantic_config__ = PYDANTIC
    bos_token: str
    eos_token: str
    pad_token: str
    unk_token: str
    
    def __post_init__(self):
        for role, token in self.__dict__.items():
            if not isinstance(token, str) or not token:
                raise ValueError(f"{role} must be a non-empty string, got {token!r}")



@dataclass(frozen=True,  kw_only=True)
class PreProcessor:
    __pydantic_config__ = PYDANTIC
    stride: int
    window_size: int
    
    ### With some https://www.opensubtitles.org/ files, the transcripts contains a lot of pauses and noise 
    pause_s: int
    
    def __post_init__(self):
        
        if min(self.stride, self.window_size, self.pause_s) <=0:
             raise ValueError(f"values for the processor must be positive")


@dataclass(frozen=True,  kw_only=True)
class Attention:
    __pydantic_config__ = PYDANTIC
    num_heads: int
    attention_dropout: float
    implementation: str = 'eager'
    output_gate: bool = True 
    
    def __post_init__(self):
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {self.num_heads}")
        if not (0.0 <= self.attention_dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.attention_dropout}")
        if self.implementation not in ['eager', 'sdpa']:
            raise ValueError(f"implementation must be 'eager' or 'sdpa', got {self.implementation!r}")


@dataclass(frozen=True,  kw_only=True)
class TrainingParams:
    __pydantic_config__ = PYDANTIC
    batch_size: int
    train_test_split: float  # share of tokens held out for validation
    seed: int
    learning_rate: float
    weight_decay: float
    num_epochs: int
    eval_freq: int  # run a validation check every eval_freq optimizer steps
    eval_iter: int  # batches per validation check


    def __post_init__(self):
        if min(self.batch_size, self.num_epochs, self.eval_freq, self.eval_iter) <= 0:
            raise ValueError(f"batch_size, num_epochs, eval_freq and eval_iter must be positive, "
                             f"got {self.batch_size}, {self.num_epochs}, {self.eval_freq}, {self.eval_iter}")
        if not (0.0 < self.train_test_split < 1.0):
            raise ValueError(f"train_test_split must be in (0.0, 1.0), got {self.train_test_split}")
        if self.seed < 0:
            raise ValueError(f"seed must be non-negative, got {self.seed}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must be non-negative, got {self.weight_decay}")

@dataclass(frozen=True, kw_only=True)
class ModelParams:
    __pydantic_config__ = PYDANTIC
    embedding_dim: int
    n_layers: int
    drop_rate: float
    norm: str
    norm_eps: float
    ffn_hidden_dim: int
    ffn:str 
    
    NORM_OPTIONS = ["layernorm", "rmsnorm", "kimi"]
    FFN_OPTIONS = ["gelu", "gated"]
    
    
    def __post_init__(self):
        if min(self.embedding_dim, self.n_layers, self.ffn_hidden_dim) <= 0:
            raise ValueError(f"embedding_dim, n_layers and ffn_hidden_dim must be positive, "
                             f"got {self.embedding_dim}, {self.n_layers}, {self.ffn_hidden_dim}")
        if not (0.0 <= self.drop_rate < 1.0):
            raise ValueError(f"drop_rate must be in [0.0, 1.0), got {self.drop_rate}")
        if self.norm_eps <= 0:
            raise ValueError(f"norm_eps must be positive, got {self.norm_eps}")
        if self.norm not in self.NORM_OPTIONS:
            raise ValueError(f"norm must be one of {self.NORM_OPTIONS}, got {self.norm!r}")
        if self.ffn not in self.FFN_OPTIONS:
            raise ValueError(f"ffn must be one of {self.FFN_OPTIONS}, got {self.ffn!r}")


        
@dataclass(frozen=True,  kw_only=True)
class KasualConfig:
    """A kasual.ai config file (configs/tokenizers/<name>.json), loaded and validated.
    """
    path: Path
    tokenizer_path: str
    special_tokens: SpecialTokens
    preprocessor: PreProcessor
    attention: Attention
    model_params: ModelParams
    training_params: TrainingParams
    revision: str | None = None
    trust_remote_code: bool = False
    
    # rules that span sections go here
    def __post_init__(self):
        if self.model_params.embedding_dim % self.attention.num_heads != 0:
            raise ValueError(f"embedding_dim {self.model_params.embedding_dim} must be divisible by num_heads {self.attention.num_heads}")
    
    
    
    @property
    def norm_options(self):
        return self.model_params.NORM_OPTIONS
    

    @property
    def ffn_options(self):
        return self.model_params.FFN_OPTIONS
    
    @property
    def head_dims_split(self):
        return self.model_params.embedding_dim // self.attention.num_heads
    
   
    @classmethod
    def from_json(cls, path):
        """Load and validate a kasual.ai config file (configs/tokenizers/<name>.json)."""
        path = Path(path.with_suffix('.json'))
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        data = json.loads(path.read_text())
        return cls(path=path,**{**data,
                            "special_tokens": SpecialTokens(**data["special_tokens"]),
                            "preprocessor": PreProcessor(**data["preprocessor"]),
                            "attention": Attention(**data["attention"]),
                            "model_params": ModelParams(**data["model_params"]),
                            "training_params": TrainingParams(**data["training_params"])
                            })

