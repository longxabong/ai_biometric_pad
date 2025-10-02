# api/server.py
import io
import os
import json
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse
from PIL import Image
import torch
from torchvision import transforms

# Face model
from face_pad.model import SmallCNN, predict_proba as face_prob
# Voice (optional)
try:
    import librosa, soundfile as sf  # type: ignore
    from voice_pad.model import CNN1DVoice, predict_proba as voice_prob
    VOICE_AVAILABLE = True
except Exception:
    VOICE_AVAILABLE = False

app = FastAPI(title="AI Biometrics PAD API", version="1.0.0")

# Config / paths
FACE_MODEL_PATH = os.getenv("FACE_MODEL_PATH", "artifacts/face_pad/best_model.pt")
THRESH_PATH = os.getenv("FACE_THRESHOLD_PATH", "artifacts/face_pad/threshold.json")
VOICE_MODEL_PATH = os.getenv("VOICE_MODEL_PATH", "artifacts/voice_pad/best_model.pt")

# Globals
face_model = None
face_classes = ["real", "spoof"]
device = "cuda" if torch.cuda.is_available() else "cpu"
threshold_value = 0.5  # default if no threshold file

# Utils: load face model
def _load_face_model():
    global face_model, face_classes
    if os.path.exists(FACE_MODEL_PATH):
        ckpt = torch.load(FACE_MODEL_PATH, map_location=device)
        model = SmallCNN(num_classes=2)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval().to(device)
        face_model = model
        face_classes = ckpt.get("classes", ["real","spoof"])
        return True
    return False

# Utils: load threshold json
def _load_threshold():
    global threshold_value, face_classes
    if os.path.exists(THRESH_PATH):
        try:
            with open(THRESH_PATH, "r") as f:
                j = json.load(f)
            threshold_value = float(j.get("threshold", 0.5))
            if "classes" in j and isinstance(j["classes"], list):
                face_classes = j["classes"]
            return True
        except Exception:
            threshold_value = 0.5
            return False
    else:
        threshold_value = 0.5
        return False

# Initial load
_loaded = _load_face_model()
_thresh_loaded = _load_threshold()

# Image transform for inference
transform = transforms.Compose([
    transforms.Resize((160,160)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
])

@app.get("/health")
def health():
    return {
        "status": "ok",
        "face_model_loaded": _loaded,
        "threshold_loaded": _thresh_loaded,
        "threshold_value": threshold_value,
        "voice_available": VOICE_AVAILABLE
    }

@app.post("/predict/face")
async def predict_face(file: UploadFile = File(...)):
    """
    Nhận ảnh, trả về CHỈ một chuỗi văn bản: 'real' hoặc 'spoof'.
    """
    global face_model, threshold_value, face_classes
    if face_model is None:
        raise HTTPException(status_code=503, detail="Face model not loaded. Train a model and set FACE_MODEL_PATH.")
    data = await file.read()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = face_model(x)
        prob_spoof = float(face_prob(logits).item())  # probability of spoof
    label = "spoof" if prob_spoof >= threshold_value else "real"
    # trả về plain text chỉ label
    return PlainTextResponse(label)

@app.post("/predict/voice")
async def predict_voice(file: UploadFile = File(...)):
    """
    Nhận audio, trả về CHỈ một chuỗi văn bản: 'real' hoặc 'spoof'.
    (Chỉ hoạt động nếu librosa & soundfile + voice model tồn tại)
    """
    if not VOICE_AVAILABLE:
        raise HTTPException(status_code=503, detail="Voice components not installed. Install librosa & soundfile and train voice model.")
    if not os.path.exists(VOICE_MODEL_PATH):
        raise HTTPException(status_code=503, detail="Voice model not loaded. Train and set VOICE_MODEL_PATH.")

    data = await file.read()
    try:
        buf = io.BytesIO(data)
        wav, sr = sf.read(buf, dtype="float32")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid audio: {e}")

    target_sr = 16000
    if sr != target_sr:
        wav = librosa.resample(wav, sr, target_sr)
    n_mfcc = 40
    mfcc = librosa.feature.mfcc(y=wav, sr=target_sr, n_mfcc=n_mfcc)
    x = torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

    # load voice model on first call into app.state
    if not hasattr(app.state, "voice_model"):
        vm = CNN1DVoice(num_classes=2).to(device)
        ckpt = torch.load(VOICE_MODEL_PATH, map_location=device)
        vm.load_state_dict(ckpt["model"], strict=True)
        vm.eval()
        app.state.voice_model = vm

    with torch.no_grad():
        logits = app.state.voice_model(x)
        prob_spoof = float(voice_prob(logits).item())
        pred = int(torch.argmax(logits, dim=1).item())
        label = "spoof" if pred == 1 else "real"
    return PlainTextResponse(label)

# Optional: admin endpoints to reload model/threshold without restarting server
@app.post("/admin/reload_model")
def admin_reload_model():
    ok = _load_face_model()
    return {"reloaded": ok}

@app.post("/admin/reload_threshold")
def admin_reload_threshold():
    ok = _load_threshold()
    return {"reloaded": ok, "threshold": threshold_value}
