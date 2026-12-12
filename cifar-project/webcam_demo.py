import json
import cv2, numpy as np, torch
from PIL import Image
from src.model import CIFARNet
from src.data import eval_tf
from src.gradcam import gradcam

classes = json.load(open("models/class_names.json"))
model = CIFARNet(len(classes))
model.load_state_dict(torch.load("models/best_model.pth", map_location="cpu"))
model.eval()
layer = model.features[-2][2]

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Could not open the camera")

THRESHOLD = 0.60   # below this, the label says "not sure"
SIZE = 480
avg = None         # smoothed probabilities, so the label doesn't flicker

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)

    # centre square crop, so the image is not stretched
    h, w = frame.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    crop = np.ascontiguousarray(frame[y0:y0 + side, x0:x0 + side])
    crop = cv2.resize(crop, (SIZE, SIZE))

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    x = eval_tf(Image.fromarray(rgb)).unsqueeze(0)

    with torch.no_grad():
        probs = torch.softmax(model(x), 1)[0]
    avg = probs if avg is None else 0.7 * avg + 0.3 * probs
    conf, idx = avg.max(0)

    cam = gradcam(model, x, layer, class_idx=idx.item())
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.resize(heat, (SIZE, SIZE))
    overlay = cv2.addWeighted(crop, 0.55, heat, 0.45, 0)

    sure = conf.item() >= THRESHOLD
    label = f"{classes[idx]} {conf:.0%}" if sure else f"not sure ({classes[idx]} {conf:.0%})"
    color = (0, 255, 0) if sure else (0, 165, 255)
    cv2.putText(crop, label, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(overlay, "Grad-CAM", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    cv2.imshow("Real-time detector (press q to quit)", np.hstack([crop, overlay]))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()