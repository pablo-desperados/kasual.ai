from pathlib import Path
from argparse import ArgumentParser
from transformers import AutoTokenizer
from pre_process.kasualconfig import KasualConfig
from pre_process.kasual_processor import KasualProcessor
from pre_process.kasual_dataset import create_dataloader, split_documents
from model.model import KasualModel
from train.trainer import train_model_v1
import torch

ROOT = Path(__file__).parent
TOKENIZER_CONFIG = ROOT / "configs" 



if __name__ == "__main__":
    
    # Initialize args and configs
    args = ArgumentParser()
    args.add_argument("tokenizer")
    vars = args.parse_args()
    TOKENIZER_CONFIG_PATH =  TOKENIZER_CONFIG / "tokenizers" / vars.tokenizer
    config = KasualConfig.from_json(TOKENIZER_CONFIG_PATH)
    
    # Tokenize inputs
    tokenizer = tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_path, revision=config.revision,
                                          trust_remote_code=config.trust_remote_code)
    processor = KasualProcessor(tokenizer=tokenizer, pause_s=config.preprocessor.pause_s, manual_config=config)
    batch = processor([ROOT / "test_data/srt/Louis.C.K.Hilarious.2010.1080p.AMZN.WEB-DL.DD+2.0.x264-Cinefeel.eng.srt", ROOT / "test_data/txt/1.txt"])
    
    # Create dataset with inputs
    window_size = config.preprocessor.window_size
    stride = config.preprocessor.stride
    batch_size = config.training_params.batch_size
    
    
    # train and test split laoders
    
    train_docs, val_docs = split_documents(batch["input_ids"], config.training_params.train_test_split, config.training_params.seed)
    
    train_loader = create_dataloader(train_docs, window_size, stride, batch_size,return_document_ids=True)
    val_loader = create_dataloader(val_docs, window_size, stride, batch_size, return_document_ids=True, shuffle=False, drop_last=False)
    
    
    
    
    ## model: embeddings -> blocks -> final norm -> out_head
    torch.manual_seed(config.training_params.seed)
    model = KasualModel(config, vocab_size=len(tokenizer))
    
    # TODO: This is super specific to my machine, but I don't have a fancy GPU on this laptop. Change to whatever device you have.
    
    device = torch.device("mps" if torch.mps.is_available() else "cpu")    
    
    model.to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.training_params.learning_rate, betas=(0.9, 0.95), weight_decay=config.training_params.weight_decay)
    
    n_train, n_val = sum(map(len, train_docs)), sum(map(len, val_docs))
    print(f"train: {len(train_docs)} docs, {n_train:,} tokens, {len(train_loader)} batches")
    print(f"val:   {len(val_docs)} docs, {n_val:,} tokens ({n_val / (n_train + n_val):.1%}), {len(val_loader)} batches")
    print("docs in both splits:", len(set(map(tuple, train_docs)) & set(map(tuple, val_docs))))
    
    train_model_v1(model, train_loader, val_loader, optimizer, device, num_epochs=config.training_params.num_epochs, eval_freq=config.training_params.eval_freq, eval_iter=config.training_params.eval_iter)
    
