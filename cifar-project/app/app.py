import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch, streamlit as st
from PIL import Image
from src.model import CIFARNet
from src.data import eval_tf

st.title("Image Classifier (CIFAR-10 CNN)")
st.caption("Classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck")

@st.cache_resource
def load():
    classes = json.load(open("models/class_names.json"))
    model = CIFARNet(len(classes))
    model.load_state_dict(torch.load("models/best_model.pth", map_location="cpu"))
    model.eval()
    return model, classes

model, classes = load()
file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, use_container_width=True)
    with torch.no_grad():
        probs = torch.softmax(model(eval_tf(img).unsqueeze(0)), 1)[0]
    top = probs.topk(3)
    st.subheader(f"Prediction: {classes[top.indices[0]]}")
    for p, i in zip(top.values, top.indices):
        st.write(f"{classes[i]}: {p:.1%}")