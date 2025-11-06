
import torch
from .losses import ce_loss, consistency_loss, temporal_contrastive_loss

def train_epoch(model, data_loader, optimizer, λ_cons=0.2, λ_tcl=0.1, device="cpu"):
    model.train()
    total_loss = 0

    for slices, target in data_loader:
        optimizer.zero_grad()
        logits = model(slices)
        loss_ce = ce_loss(logits, target)
        loss_cons = consistency_loss(logits, logits)
        loss_tcl = temporal_contrastive_loss(logits.unsqueeze(1))
        loss = loss_ce + λ_cons * loss_cons + λ_tcl * loss_tcl
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(data_loader)

def evaluate_model(model, data_loader, device="cpu"):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for slices, target in data_loader:
            logits = model(slices)
            pred = logits.argmax(-1)
            correct += (pred == target).sum().item()
            total += target.size(0)
    return correct / total
