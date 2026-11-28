import torch
from model.model import KasualModel
from train.loss import calc_loss_loader, calc_loss_batch


def evaluate(model: KasualModel, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    
    model.train()
    return train_loss, val_loss


def train_model_v1(model: KasualModel, train_loader, val_loader, optimizer: torch.optim.Optimizer, device, num_epochs, eval_freq, eval_iter):
    train_losses, val_losses, tokens_seen_log = [], [], []
    tokens_seen, step = 0, -1
    for epoch in range(num_epochs):
        model.train()
        for inputs, targets, document_ids in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(inputs, targets, document_ids, model, device)
            loss.backward()
            optimizer.step()
            tokens_seen += inputs.numel()
            step += 1
            if step % eval_freq == 0:
                train_loss, val_loss = evaluate(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                tokens_seen_log.append(tokens_seen)
                print(f"Step {step}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Tokens Seen: {tokens_seen}")
    return train_losses, val_losses, tokens_seen_log