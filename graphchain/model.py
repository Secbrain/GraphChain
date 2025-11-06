
import torch
import torch.nn as nn
from .encoder import CausalGNNEncoder
from .reader import GRUReader, CausalAttentionReader

class GraphChainModel(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes, reader="gru"):
        super().__init__()
        self.encoder = CausalGNNEncoder(in_dim, hidden_dim)
        self.reader_type = reader.lower()

        if self.reader_type == "gru":
            self.reader = GRUReader(hidden_dim)
        else:
            self.reader = CausalAttentionReader(hidden_dim)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, slices):
        """
        slices: list of (x, edges) tuples
        """
        slice_embeds = []
        for x, edges in slices:
            node_states = self.encoder(x, edges)
            slice_embeds.append(node_states.mean(0, keepdim=True))  # mean pooling

        slice_chain = torch.stack(slice_embeds, dim=1)  # (1, T, H)
        graph_repr = self.reader(slice_chain)
        logits = self.classifier(graph_repr)
        return logits
