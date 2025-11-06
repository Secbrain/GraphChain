
import torch
from graphchain import GraphChainModel, build_slices
from graphchain.utils import evaluate_model

model = GraphChainModel(in_dim=16, hidden_dim=32, num_classes=2)
model.load_state_dict(torch.load("graphchain.pt"))

# Replace with your evaluation data
test_loader = []
acc = evaluate_model(model, test_loader)
print(f"Test Accuracy: {acc:.4f}")
