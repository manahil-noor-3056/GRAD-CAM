import torch, torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path
from src.data import get_loaders
from src.model import CIFARNet

Path("reports").mkdir(exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using", device)

train_dl, val_dl, test_dl, classes = get_loaders()
model = CIFARNet(len(classes)).to(device)
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
EPOCHS = 20
hist = {"tl": [], "vl": [], "ta": [], "va": []}
best = 0

def run(dl, train):
    model.train(train)
    total_loss, correct, n = 0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n

for ep in range(EPOCHS):
    tl, ta = run(train_dl, True)
    vl, va = run(val_dl, False)
    for k, v in zip(["tl", "vl", "ta", "va"], [tl, vl, ta, va]):
        hist[k].append(v)
    print(f"Epoch {ep+1}/{EPOCHS}: train acc {ta:.3f} | val acc {va:.3f}")
    if va > best:
        best = va
        torch.save(model.state_dict(), "models/best_model.pth")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(hist["tl"], label="train"); ax[0].plot(hist["vl"], label="val"); ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(hist["ta"], label="train"); ax[1].plot(hist["va"], label="val"); ax[1].set_title("Accuracy"); ax[1].legend()
plt.savefig("reports/curves.png")
print("Best val acc:", best)