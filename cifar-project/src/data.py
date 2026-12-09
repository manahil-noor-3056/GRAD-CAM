import json
import torch
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

train_tf = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
eval_tf = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

def get_loaders(batch_size=128, seed=42):
    train_full = datasets.CIFAR10("data", train=True, download=True, transform=train_tf)
    val_full = datasets.CIFAR10("data", train=True, download=True, transform=eval_tf)
    test_set = datasets.CIFAR10("data", train=False, download=True, transform=eval_tf)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(train_full), generator=g).tolist()
    train_idx, val_idx = perm[:45000], perm[45000:]

    Path("models").mkdir(exist_ok=True)
    with open("models/class_names.json", "w") as f:
        json.dump(train_full.classes, f)

    train_dl = DataLoader(Subset(train_full, train_idx), batch_size, shuffle=True)
    val_dl = DataLoader(Subset(val_full, val_idx), batch_size)
    test_dl = DataLoader(test_set, batch_size)
    return train_dl, val_dl, test_dl, train_full.classes