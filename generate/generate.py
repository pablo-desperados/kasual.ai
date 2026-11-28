from model.model import KasualModel
import torch

def generate(model: KasualModel, inputs_ids, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):
    """
    Generate text from a trained model and batch of tokenized inputs
    """
    for _ in range(max_new_tokens):
        context = inputs_ids[:, -context_size:]  # crop context if needed
        with torch.no_grad():
            logits = model(context)[:, -1, :] 
        if top_k is not None:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float('Inf')
        if temperature > 0.0:
            probs = torch.softmax(logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1) # sample from the distribution
        else:
            next_id = torch.argmax(logits, dim=-1, keepdim=True) #greedy sampling
        if eos_id is not None and (next_id == eos_id).all():
            break
        inputs_ids = torch.cat((inputs_ids, next_id), dim=1)
    return inputs_ids
            