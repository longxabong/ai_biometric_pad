# face_pad/compute_threshold.py
import os
import json
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np

from face_pad.model import SmallCNN, predict_proba

def load_model(model_path, device="cpu"):
    ckpt = torch.load(model_path, map_location=device)
    model = SmallCNN(num_classes=2)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    classes = ckpt.get("classes", ["real","spoof"])
    return model, classes

def make_val_loader(val_root, img_size=160, batch_size=16):
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
    ])
    ds = datasets.ImageFolder(val_root, transform=transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    return loader, ds.classes

def compute_probs_labels(model, loader, device="cpu"):
    probs = []
    labels = []
    with torch.no_grad():
        for imgs, labs in loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            p = predict_proba(logits).cpu().numpy()  # prob of spoof
            probs.extend(p.tolist())
            labels.extend(labs.numpy().tolist())
    return np.array(probs), np.array(labels)

def find_best_threshold(probs, labels):
    ths = np.linspace(0,1,201)
    best_t = 0.5
    best_acer = 1.0
    for t in ths:
        preds = (probs >= t).astype(int)  # 1 = spoof
        # APCER: spoof predicted as real => spoof & pred==0
        apcer = np.sum((labels==1) & (preds==0)) / max(1, np.sum(labels==1))
        # BPCER: real predicted as spoof => real & pred==1
        bpcer = np.sum((labels==0) & (preds==1)) / max(1, np.sum(labels==0))
        acer = (apcer + bpcer) / 2.0
        if acer < best_acer:
            best_acer = acer
            best_t = t
    return best_t, best_acer

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="artifacts/face_pad/best_model.pt")
    p.add_argument("--val_root", default="data/face/val")
    p.add_argument("--img_size", type=int, default=160)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="artifacts/face_pad/threshold.json")
    args = p.parse_args()

    if not os.path.exists(args.model):
        raise SystemExit(f"Model not found: {args.model}. Train first.")

    loader, classes = make_val_loader(args.val_root, img_size=args.img_size, batch_size=args.batch_size)
    model, _ = load_model(args.model, device=args.device)
    probs, labels = compute_probs_labels(model, loader, device=args.device)
    best_t, best_acer = find_best_threshold(probs, labels)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    outd = {"threshold": float(best_t), "acer": float(best_acer), "classes": classes}
    with open(args.out, "w") as f:
        json.dump(outd, f, indent=2)
    print("Saved threshold:", outd)
