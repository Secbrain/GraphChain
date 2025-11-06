
import torch
import torch.nn.functional as F

def ce_loss(pred, target):
    return F.cross_entropy(pred, target)

def consistency_loss(slice_logits, final_logits):
    return F.mse_loss(slice_logits.mean(0), final_logits)

def temporal_contrastive_loss(embeddings):
    """
    Encourage difference between consecutive slice embeddings.
    """
    diff = embeddings[:, 1:, :] - embeddings[:, :-1, :]
    return diff.pow(2).mean()
