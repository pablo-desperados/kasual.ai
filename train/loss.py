from torch.nn import functional as F

def calc_loss_batch(inputs, targets, document_ids, model, device):
    inputs, targets, document_ids = inputs.to(device), targets.to(device), document_ids.to(device)
    logits = model(inputs, document_ids=document_ids)           # (b, t, vocab)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())  # (b·t, vocab) vs (b·t)


def calc_loss_loader(loader, model, device, num_batches=None):
    if len(loader) == 0:
        return float("nan")
    num_batches = len(loader) if num_batches is None else min(num_batches, len(loader))
    total = 0.0
    for i, (inputs, targets, document_ids) in enumerate(loader):
        if i >= num_batches:
            break
        total += calc_loss_batch(inputs, targets, document_ids, model, device).item()
    return total / num_batches