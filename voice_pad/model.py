
import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN1DVoice(nn.Module):
    """Simple 1D-CNN over MFCC time axis: input (B, 1, n_mfcc, T)."""
    def __init__(self, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, (5,5), padding=(2,2)),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((1,2)),
            nn.Conv2d(16, 32, (5,5), padding=(2,2)),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2,2)),
            nn.Conv2d(32, 64, (3,3), padding=(1,1)),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1,1)),
        )
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.net(x)  # (B,64,1,1)
        x = x.view(x.size(0), -1)
        return self.fc(x)

def predict_proba(logits):
    probs = F.softmax(logits, dim=1)
    return probs[:,1]  # prob spoof
