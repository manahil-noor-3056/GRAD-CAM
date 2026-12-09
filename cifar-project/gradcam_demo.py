import torch, matplotlib.pyplot as plt
from src.data import get_loaders, MEAN, STD
from src.model import CIFARNet
from src.gradcam import gradcam

_, _, test_dl, classes = get_loaders()
model = CIFARNet(len(classes))
model.load_state_dict(torch.load("models/best_model.pth", map_location="cpu"))
model.eval()

x, y = next(iter(test_dl))
layer = model.features[-2][2]   # try model.features[-1][2] too
fig, ax = plt.subplots(2, 6, figsize=(18, 6))
for i in range(6):
    img = x[i:i+1]
    cam = gradcam(model, img, layer)
    with torch.no_grad():
        pred = model(img).argmax(1).item()
    show = (x[i] * torch.tensor(STD)[:, None, None] + torch.tensor(MEAN)[:, None, None]).permute(1, 2, 0).clamp(0, 1)
    ax[0, i].imshow(show)
    ax[0, i].set_title(f"true: {classes[y[i]]}\npred: {classes[pred]}", fontsize=9)
    ax[1, i].imshow(show); ax[1, i].imshow(cam, cmap="jet", alpha=0.45)
    ax[0, i].axis("off"); ax[1, i].axis("off")
plt.savefig("reports/gradcam.png")
plt.show()