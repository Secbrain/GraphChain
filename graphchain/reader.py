
import torch
import torch.nn as nn

class GRUReader(nn.Module):
    """Sequential GRU-based inter-slice reader."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

    def forward(self, slice_embeddings):
        """
        slice_embeddings: (B, T, H)
        """
        out, _ = self.gru(slice_embeddings)
        return out[:, -1, :]  # last hidden state


class CausalAttentionReader(nn.Module):
    """Transformer-style reader with causal masking."""

    def __init__(self, hidden_dim, n_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, n_heads, batch_first=True)
        self.layernorm = nn.LayerNorm(hidden_dim)

    def forward(self, slice_embeddings):
        B, T, H = slice_embeddings.shape
        mask = torch.triu(torch.ones(T, T, device=slice_embeddings.device), diagonal=1).bool()
        out, _ = self.attn(slice_embeddings, slice_embeddings, slice_embeddings, attn_mask=mask)
        return self.layernorm(out[:, -1, :])
