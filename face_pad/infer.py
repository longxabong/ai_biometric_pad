
import argparse, torch
from PIL import Image
from torchvision import transforms
from .model import SmallCNN, predict_proba

def load_model(model_path: str, device: str = "cpu"):
    ckpt = torch.load(model_path, map_location=device)
    model = SmallCNN(num_classes=2)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval().to(device)
    classes = ckpt.get("classes", ["real", "spoof"])
    return model, classes

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True, type=str)
    p.add_argument("--image", required=True, type=str)
    p.add_argument("--img_size", type=int, default=160)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_model(args.model_path, device)
    normalize = transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
    t = transforms.Compose([transforms.Resize((args.img_size, args.img_size)), transforms.ToTensor(), normalize])

    img = Image.open(args.image).convert("RGB")
    x = t(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        prob_spoof = predict_proba(logits).item()
        pred = int(logits.argmax(dim=1).item())
        label = classes[pred] if pred < len(classes) else str(pred)

    print(f"Prediction: {label} | spoof_prob={prob_spoof:.4f} (0=real,1=spoof)")

if __name__ == "__main__":
    main()
