import torch
from model.normalization import build_norm
from model.embeddings import KasualInputEmbedding
from model.block import KasualBlock
from pre_process import KasualConfig

class KasualModel(torch.nn.Module):
    def __init__(self, config: KasualConfig, vocab_size: int):
        super().__init__()
        self.embedding = KasualInputEmbedding(vocab_size, config.model_params.embedding_dim)
        self.dropout = torch.nn.Dropout(config.model_params.drop_rate)
        self.blocks = torch.nn.ModuleList([KasualBlock(config) for _ in range(config.model_params.n_layers)])
        self.final_norm = build_norm(config)
        self.out_head = torch.nn.Linear(config.model_params.embedding_dim, vocab_size, bias=False)
        
    def forward(self, input_ids, document_ids=None):
        x = self.embedding(input_ids)
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x, document_ids=document_ids)
        x = self.final_norm(x)
        x = self.out_head(x)
        return x