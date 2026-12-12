import torch, matplotlib.pyplot as plt
from src.data import get_loaders, MEAN, STD
from src.model import CIFARNet
from src.gradcam import gradcam

_, _, test_dl, classes = get_loaders()
model = CIFARNet(len(classes))
model.load_state_dict(torch.load("models/best_model.pth", map_location="cpu"))
model.eval()

layer = model.features[-2][2]
wrong = []
for x, y in test_dl:
    with torch.no_grad():
        pred = model(x).argmax(1)
    for i in range(len(y)):
        if pred[i] != y[i]:
            wrong.append((x[i], y[i].item(), pred[i].item()))
    if len(wrong) >= 6:
        break

fig, ax = plt.subplots(2, 6, figsize=(18, 6))
for i, (img, true, pred) in enumerate(wrong[:6]):
    cam = gradcam(model, img.unsqueeze(0), layer)
    show = (img * torch.tensor(STD)[:, None, None] + torch.tensor(MEAN)[:, None, None]).permute(1, 2, 0).clamp(0, 1)
    ax[0, i].imshow(show)
    ax[0, i].set_title(f"true: {classes[true]}\npred: {classes[pred]}", fontsize=9)
    ax[1, i].imshow(show); ax[1, i].imshow(cam, cmap="jet", alpha=0.45)
    ax[0, i].axis("off"); ax[1, i].axis("off")
plt.savefig("reports/gradcam_wrong.png")
plt.show()