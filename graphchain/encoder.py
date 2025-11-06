
import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalGNNEncoder(nn.Module):
    """
    Causal Intra-Slice Encoder.
    Processes one micro-slice in temporal order using message passing.
    """

    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.msg_layer = nn.Linear(in_dim, hidden_dim)
        self.update_gru = nn.GRUCell(hidden_dim, hidden_dim)

    def forward(self, x, edges):
        """
        x: (N, in_dim) node features
        edges: list of (src, dst, timestamp)
        """
        h = self.msg_layer(x)
        node_states = h.clone()

        # Sort edges by timestamp to preserve causality
        edges = sorted(edges, key=lambda e: e[2])

        for (src, dst, _) in edges:
            msg = node_states[src]
            node_states[dst] = self.update_gru(msg.unsqueeze(0), node_states[dst].unsqueeze(0)).squeeze(0)

        return node_states
