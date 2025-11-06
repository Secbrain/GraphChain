
import torch
from torch.utils.data import DataLoader
from graphchain import GraphChainModel, build_slices, train_epoch
from graphchain.utils import evaluate_model

# Dummy dataset placeholder
train_data = [([], torch.tensor([0])) for _ in range(10)]
train_loader = DataLoader(train_data, batch_size=1)

model = GraphChainModel(in_dim=16, hidden_dim=32, num_classes=2)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(5):
    loss = train_epoch(model, train_loader, optimizer)
    acc = evaluate_model(model, train_loader)
    print(f"Epoch {epoch}: loss={loss:.4f}, acc={acc:.4f}")
