# face_pad/train.py
import os
import argparse
import time
import random
import math

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import accuracy_score, confusion_matrix

from .dataset import build_dataloaders
from .model import SmallCNN, predict_proba

def set_seed(seed=42):
    random.seed(seed)
    import numpy as _np
    _np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def calc_apcer_bpcer(y_true, y_pred):
    # Assume label: real=0, spoof=1
    import numpy as _np
    y_true = _np.array(y_true)
    y_pred = _np.array(y_pred)
    if y_true.size == 0:
        return 0.0, 0.0, 0.0, _np.zeros((2,2), dtype=int)
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    # ensure shape
    if cm.shape != (2,2):
        # pad if necessary
        full = _np.zeros((2,2), dtype=int)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                full[i,j] = cm[i,j]
        cm = full
    tn, fp, fn, tp = cm.ravel()
    # APCER: % spoof misclassified as bona fide (accepted)
    apcer = (fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    # BPCER: % bona fide misclassified as attack (rejected)
    bpcer = (fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    acer = (apcer + bpcer) / 2.0
    return float(apcer), float(bpcer), float(acer), cm

def compute_class_weights_from_dataset(train_dataset):
    """
    train_dataset expected ImageFolder-like with .samples (list of (path,label))
    Return weights for CrossEntropyLoss as tensor (num_classes,)
    """
    import numpy as _np
    labels = None
    if hasattr(train_dataset, "targets"):
        labels = _np.array(train_dataset.targets)
    elif hasattr(train_dataset, "samples"):
        labels = _np.array([lab for (_, lab) in train_dataset.samples])
    else:
        return None
    classes, counts = _np.unique(labels, return_counts=True)
    num_classes = int(_np.max(classes)) + 1
    counts_full = _np.zeros((num_classes,), dtype=float)
    counts_full[classes] = counts
    # avoid zero division
    counts_full = _np.maximum(counts_full, 1.0)
    # weight = inverse frequency
    inv = 1.0 / counts_full
    # normalize to sum = num_classes
    weights = inv * (num_classes / inv.sum())
    return torch.tensor(weights, dtype=torch.float32)

def train(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs("artifacts/face_pad", exist_ok=True)

    # Config snapshot
    cfg = {
        "img_size": args.img_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "augment": args.augment,
        "num_workers": args.num_workers,
        "seed": args.seed
    }

    # Build dataloaders (try to pass num_workers if supported)
    try:
        train_loader, val_loader, classes = build_dataloaders(
            data_root=args.data_root,
            img_size=args.img_size,
            batch_size=args.batch_size,
            augment=args.augment,
            num_workers=args.num_workers
        )
    except TypeError:
        # fallback if build_dataloaders signature doesn't accept num_workers/augment
        train_loader, val_loader, classes = build_dataloaders(
            data_root=args.data_root,
            img_size=args.img_size,
            batch_size=args.batch_size,
            augment=args.augment
        )

    print(f"[INFO] Classes: {classes} (expected order: real=0, spoof=1)")

    # compute class weights (to mitigate imbalance)
    class_weights_tensor = None
    try:
        class_weights = compute_class_weights_from_dataset(train_loader.dataset)
        if class_weights is not None:
            class_weights_tensor = class_weights.to(device)
            print(f"[INFO] Class weights: {class_weights_tensor.cpu().numpy().tolist()}")
    except Exception as e:
        print("[WARN] Cannot compute class weights:", e)

    # Model
    model = SmallCNN(num_classes=2).to(device)

    # Loss (with optional class weights)
    if class_weights_tensor is not None:
        crit = nn.CrossEntropyLoss(weight=class_weights_tensor)
    else:
        crit = nn.CrossEntropyLoss()

    # Optimizer (create optimizer BEFORE scheduler)
    optim = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Scheduler (ReduceLROnPlateau) - avoid verbose param for compatibility
    scheduler = ReduceLROnPlateau(optim, mode='min', factor=0.5, patience=3)

    # helper để in LR khi scheduler giảm LR (an toàn, không dùng nonlocal)
    lr_state = {"last_lr": optim.param_groups[0]['lr']}
    def maybe_print_lr():
        cur_lr = optim.param_groups[0]['lr']
        if cur_lr != lr_state["last_lr"]:
            print(f"[LR] Learning rate reduced: {lr_state['last_lr']:.6g} -> {cur_lr:.6g}")
            lr_state["last_lr"] = cur_lr

    # monitoring / early stopping
    monitor = args.monitor.lower()  # 'acer' or 'val_acc'
    if monitor not in ('acer', 'val_acc'):
        monitor = 'acer'
    best_metric = math.inf if monitor == 'acer' else -math.inf
    # For 'acer' lower is better; for 'val_acc' higher better
    best_path = "artifacts/face_pad/best_model.pt"
    patience = args.patience
    no_improve = 0

    best_epoch = -1

    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_loss = 0.0
            y_true_tr, y_pred_tr = [], []

            start_time = time.time()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optim.zero_grad()
                logits = model(xb)
                loss = crit(logits, yb)
                loss.backward()
                optim.step()
                train_loss += loss.item() * xb.size(0)
                y_true_tr.extend(yb.detach().cpu().tolist())
                y_pred_tr.extend(torch.argmax(logits, dim=1).detach().cpu().tolist())

            train_loss = train_loss / max(1, len(train_loader.dataset))
            train_acc = accuracy_score(y_true_tr, y_pred_tr)

            # Eval on validation
            model.eval()
            y_true, y_pred = [], []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    logits = model(xb)
                    y_true.extend(yb.detach().cpu().tolist())
                    y_pred.extend(torch.argmax(logits, dim=1).detach().cpu().tolist())

            val_acc = accuracy_score(y_true, y_pred)
            apcer, bpcer, acer, cm = calc_apcer_bpcer(y_true, y_pred)

            # scheduler step: use ACER (lower is better) as signal
            # (ReduceLROnPlateau expects a metric to minimize)
            scheduler.step(acer)
            maybe_print_lr()

            elapsed = time.time() - start_time
            print(f"[EPOCH {epoch}/{args.epochs}] loss={train_loss:.4f} "
                  f"train_acc={train_acc:.3f} val_acc={val_acc:.3f} "
                  f"APCER={apcer:.3f} BPCER={bpcer:.3f} ACER={acer:.3f} "
                  f"time={elapsed:.1f}s")
            print(f"Confusion Matrix (labels real=0, spoof=1):\n{cm}")

            # decide if improved
            improved = False
            if monitor == 'acer':
                if acer < best_metric:
                    improved = True
            else:  # val_acc
                if val_acc > best_metric:
                    improved = True

            if improved:
                # update best metric
                best_metric = acer if monitor == 'acer' else val_acc
                no_improve = 0
                best_epoch = epoch
                torch.save({"model": model.state_dict(), "cfg": cfg, "classes": classes}, best_path)
                print(f"[INFO] Saved best model to {best_path} ({monitor}={best_metric:.4f})")
            else:
                no_improve += 1
                print(f"[INFO] No improvement count: {no_improve}/{patience}")

            if no_improve >= patience:
                print(f"[INFO] Early stopping triggered at epoch {epoch} (no_improve={no_improve})")
                break

        print(f"[DONE] Best {monitor}={best_metric:.4f} at epoch {best_epoch}, model saved to {best_path}")

    except KeyboardInterrupt:
        print("\n[INFO] Training interrupted by user. Saving last model state...")
        last_path = "artifacts/face_pad/last_model_interrupted.pt"
        try:
            torch.save({"model": model.state_dict(), "cfg": cfg, "classes": classes}, last_path)
            print(f"[INFO] Saved interrupted model to {last_path}")
        except Exception as e:
            print("[WARN] Failed to save interrupted model:", e)
    except Exception as e:
        print("[ERROR] Exception during training:", e)
        raise

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True, help="Root folder with train/ and val/")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--img_size", type=int, default=160)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--num_workers", type=int, default=0, help="Number of DataLoader workers (use 0 on Windows)")
    p.add_argument("--monitor", type=str, default="acer", help="Metric to monitor for best model: 'acer' or 'val_acc'")
    p.add_argument("--patience", type=int, default=6, help="Early stopping patience (epochs)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    train(args)
