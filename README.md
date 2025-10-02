
# AI + Biometrics PAD Demo (Face & Voice) for Digital Banking

This repo contains a minimal, **production-style** prototype for Chapter 3 of your report:
- A lightweight **Face PAD** (Presentation Attack Detection) model using PyTorch (CNN).
- An optional **Voice PAD** prototype (1D CNN over MFCCs) — can be used if you have audio data.
- A **FastAPI** server exposing `/predict/face` and `/predict/voice` endpoints.
- A simple **mock banking flow** that calls the PAD API and applies **Risk-Based Authentication (RBA)** rules.
- Export to **ONNX** and a **quantization** example to meet real-time constraints on mobile/edge.

> ⚠️ Note: This is a reference implementation. You can train on public datasets like **CASIA-FASD** (face) or **ASVspoof** (voice). The code expects local folders. No datasets are bundled.

---

## 1) Folder Structure

```
ai_biometric_pad_demo/
├─ README.md
├─ requirements.txt
├─ config.yaml
├─ face_pad/
│  ├─ dataset.py
│  ├─ model.py
│  ├─ train.py
│  ├─ infer.py
│  ├─ onnx_export.py
│  └─ transforms.py
├─ voice_pad/
│  ├─ dataset.py
│  ├─ model.py
│  └─ train.py
├─ api/
│  └─ server.py
├─ bank_mock/
│  ├─ risk_engine.py
│  └─ simulate_login.py
└─ examples/
   └─ sample_request.http
```

---

## 2) Quick Start

### 2.1. Setup
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2.2. Prepare data

**Face PAD** expects an ImageFolder-like structure:

```
data/face/train/real/   ...images...
data/face/train/spoof/  ...images...
data/face/val/real/     ...images...
data/face/val/spoof/    ...images...
```

**Voice PAD** (optional) expects WAV files + a CSV split:
```
data/voice/train/{real,spoof}/*.wav
data/voice/val/{real,spoof}/*.wav
```

### 2.3. Train Face PAD
```bash
python face_pad/train.py --data_root data/face --epochs 10 --img_size 160 --batch_size 32
```
This will save the best model to: `artifacts/face_pad/best_model.pt`

### 2.4. Run Inference on a Single Image
```bash
python face_pad/infer.py --model_path artifacts/face_pad/best_model.pt --image path/to/test.jpg
```

### 2.5. Export to ONNX (and optional int8 quantization)
```bash
python face_pad/onnx_export.py --model_path artifacts/face_pad/best_model.pt --onnx_path artifacts/face_pad/model.onnx
```

### 2.6. Start API Server
```bash
uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
```
Endpoints:
- `GET /health`
- `POST /predict/face` (multipart/form-data: `file`)
- `POST /predict/voice` (multipart/form-data: `file`) — optional if you trained voice model

Use the HTTP sample in `examples/sample_request.http`.

### 2.7. Mock Banking Login (RBA + PAD)
```bash
python bank_mock/simulate_login.py --image path/to/test.jpg --api http://localhost:8000
```
Simulates a login that calls the Face PAD endpoint; then applies simple RBA rules.

---

## 3) Design Notes (aligns with your Chapter 3)

- **Input module**: image/video (Face), audio (Voice).
- **Feature extraction**: CNN (2D) for image; 1D CNN over MFCC for audio.
- **Classifier**: binary (real vs spoof). Outputs score (0..1) = "spoof probability".
- **Integration**: FastAPI with `/predict/*` endpoints; mock banking client shows how to integrate.
- **Realtime**: small CNN; ONNX export; quantization; room for TFLite/CoreML port.
- **Metrics**: accuracy, confusion matrix, **APCER**, **BPCER**, **ACER**, **FAR/FRR** (see `face_pad/train.py`).

---

## 4) Tips for Report (copy as needed)
- Emphasize **ISO/IEC 30107-3** metrics (APCER/BPCER/ACER) in your evaluation section.
- State **AAL** targets per **NIST SP 800-63** (e.g., aiming for AAL2+ with PAD).
- Add **fallbacks** in RBA: if risk high or PAD uncertain ⇒ escalate to stronger MFA.
- Clarify **privacy**: on-device inference with ONNX/TFLite; only send model outputs to server.
- Discuss **datasets**: CASIA-FASD (Face), OULU-NPU, SiW; **ASVspoof** (Voice).

Good luck with your presentation!
