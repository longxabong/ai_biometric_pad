
import os, glob, torch
import soundfile as sf
import librosa
from torch.utils.data import Dataset, DataLoader

class VoiceFolder(Dataset):
    def __init__(self, root, split="train", sample_rate=16000, n_mfcc=40):
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.files = []
        for cls_idx, cls in enumerate(["real", "spoof"]):
            d = os.path.join(root, split, cls)
            for p in glob.glob(os.path.join(d, "*.wav")):
                self.files.append((p, cls_idx))

    def __len__(self): return len(self.files)

    def __getitem__(self, i):
        path, label = self.files[i]
        wav, sr = sf.read(path, dtype="float32")
        if sr != self.sample_rate:
            wav = librosa.resample(wav, sr, self.sample_rate)
        # MFCC
        mfcc = librosa.feature.mfcc(y=wav, sr=self.sample_rate, n_mfcc=self.n_mfcc)
        # (n_mfcc, T) -> (1, n_mfcc, T)
        x = torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0)
        y = torch.tensor(label, dtype=torch.long)
        return x, y

def build_dataloaders(root, batch_size=32, sample_rate=16000, n_mfcc=40, num_workers=2):
    tr = VoiceFolder(root, "train", sample_rate, n_mfcc)
    va = VoiceFolder(root, "val", sample_rate, n_mfcc)
    tr_loader = DataLoader(tr, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    va_loader = DataLoader(va, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return tr_loader, va_loader
