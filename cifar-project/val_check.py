import torch
from src.data import get_loaders
from src.model import CIFARNet

train_dl, val_dl, test_dl, classes = get_loaders()
model = CIFARNet(len(classes))
model.load_state_dict(torch.load("models/best_model.pth", map_location="cpu"))
model.eval()

correct = n = 0
with torch.no_grad():
    for x, y in val_dl:
        correct += (model(x).argmax(1) == y).sum().item()
        n += len(y)
print(f"Validation accuracy: {correct / n:.3f}")