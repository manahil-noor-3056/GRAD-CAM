import torch
import torch.nn.functional as F

def gradcam(model, x, layer, class_idx=None):
    """x: one image tensor (1,3,H,W). Returns heatmap (H,W) in 0..1."""
    store = {}

    def fwd(m, i, o):
        store["act"] = o
        o.register_hook(lambda g: store.update(grad=g))

    h = layer.register_forward_hook(fwd)
    model.eval()
    out = model(x)
    if class_idx is None:
        class_idx = out.argmax(1).item()
    model.zero_grad()
    out[0, class_idx].backward()
    h.remove()

    weights = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach()
    return ((cam - cam.min()) / (cam.max() - cam.min() + 1e-8)).numpy()