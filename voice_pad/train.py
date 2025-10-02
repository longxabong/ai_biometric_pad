
import argparse, os
import torch
import torch.nn as nn
from torch.optim import AdamW
from sklearn.metrics import accuracy_score
from .dataset import build_dataloaders
from .model import CNN1DVoice

def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs("artifacts/voice_pad", exist_ok=True)
    tr_loader, va_loader = build_dataloaders(args.data_root, batch_size=args.batch_size,
                                             sample_rate=args.sample_rate, n_mfcc=args.n_mfcc)
    model = CNN1DVoice(num_classes=2).to(device)
    crit = nn.CrossEntropyLoss()
    optim = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best = 0.0
    best_path = "artifacts/voice_pad/best_model.pt"
    for ep in range(1, args.epochs+1):
        model.train()
        y_true, y_pred = [], []
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            optim.step()
            y_true += yb.detach().cpu().tolist()
            y_pred += torch.argmax(logits, dim=1).detach().cpu().tolist()
        tr_acc = accuracy_score(y_true, y_pred)

        # val
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                y_true += yb.detach().cpu().tolist()
                y_pred += torch.argmax(logits, dim=1).detach().cpu().tolist()
        va_acc = accuracy_score(y_true, y_pred)
        print(f"[EPOCH {ep}/{args.epochs}] train_acc={tr_acc:.3f} val_acc={va_acc:.3f}")
        if va_acc > best:
            best = va_acc
            torch.save({"model": model.state_dict()}, best_path)
            print(f"[SAVE] {best_path} (val_acc={best:.3f})")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True, type=str)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--sample_rate", type=int, default=16000)
    p.add_argument("--n_mfcc", type=int, default=40)
    args = p.parse_args()
    train(args)
