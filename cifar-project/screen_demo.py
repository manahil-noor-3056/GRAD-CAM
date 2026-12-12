import json
import cv2, mss, numpy as np, torch
from PIL import Image
from src.model import CIFARNet
from src.data import eval_tf

classes = json.load(open("models/class_names.json"))
model = CIFARNet(len(classes))
model.load_state_dict(torch.load("models/best_model.pth", map_location="cpu"))
model.eval()

# Screen area to watch (pixels). Change these to fit your screen.
box = {"left": 0, "top": 100, "width": 600, "height": 600}

cv2.namedWindow("Detector")
cv2.moveWindow("Detector", 700, 100)  # keep this window outside the box above

with mss.mss() as sct:
    while True:
        frame = np.ascontiguousarray(np.array(sct.grab(box))[:, :, :3])   # BGR
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            probs = torch.softmax(model(eval_tf(Image.fromarray(rgb)).unsqueeze(0)), 1)[0]
        conf, idx = probs.max(0)
        label = f"{classes[idx]} {conf:.0%}"
        cv2.putText(frame, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
cv2.destroyAllWindows()