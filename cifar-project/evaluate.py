import torch
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from src.data import get_loaders
from src.model import CIFARNet

device = "cuda" if torch.cuda.is_available() else "cpu"
_, _, test_dl, classes = get_loaders()
model = CIFARNet(len(classes)).to(device)
model.load_state_dict(torch.load("models/best_model.pth", map_location=device))
model.eval()

preds, labels = [], []
with torch.no_grad():
    for x, y in test_dl:
        preds += model(x.to(device)).argmax(1).cpu().tolist()
        labels += y.tolist()

print(classification_report(labels, preds, target_names=classes))
fig, ax = plt.subplots(figsize=(9, 9))
ConfusionMatrixDisplay.from_predictions(
    labels, preds, display_labels=classes, xticks_rotation=45, ax=ax)
plt.tight_layout()
plt.savefig("reports/confusion_matrix.png")