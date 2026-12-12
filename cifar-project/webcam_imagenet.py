import cv2, numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models

weights = models.ResNet50_Weights.DEFAULT
model = models.resnet50(weights=weights).eval()
preprocess = weights.transforms()
categories = weights.meta["categories"]
layer = model.layer4[-1]          # last convolution block

def cam_and_probs(x):
    store = {}
    def fwd(m, i, o):
        store["act"] = o
        o.register_hook(lambda g: store.update(grad=g))
    h = layer.register_forward_hook(fwd)
    out = model(x)
    probs = torch.softmax(out, 1)[0].detach()
    model.zero_grad()
    out[0, probs.argmax()].backward()
    h.remove()
    w = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0].detach()
    cam = ((cam - cam.min()) / (cam.max() - cam.min() + 1e-8)).numpy()
    return probs, cam

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Could not open the camera")

SIZE = 480
frame_id = 0
avg = None
lines = ["starting..."]
heat = np.zeros((SIZE, SIZE, 3), np.uint8)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    crop = cv2.resize(np.ascontiguousarray(frame[y0:y0 + side, x0:x0 + side]), (SIZE, SIZE))

    if frame_id % 3 == 0:     # run the model on every 3rd frame to keep it smooth
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        x = preprocess(Image.fromarray(rgb)).unsqueeze(0)
        probs, cam = cam_and_probs(x)
        avg = probs if avg is None else 0.6 * avg + 0.4 * probs
        top = avg.topk(3)
        lines = [f"{categories[i]} {p:.0%}" for p, i in zip(top.values.tolist(), top.indices.tolist())]
        heat = cv2.resize(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), (SIZE, SIZE))
    frame_id += 1

    overlay = cv2.addWeighted(crop, 0.55, heat, 0.45, 0)
    for k, line in enumerate(lines):
        color = (0, 255, 0) if k == 0 else (255, 255, 255)
        cv2.putText(crop, line, (10, 35 + 30 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(overlay, "Grad-CAM", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Real-time detector (press q to quit)", np.hstack([crop, overlay]))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()