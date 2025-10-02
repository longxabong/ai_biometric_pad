
import os, argparse, torch
from .model import SmallCNN

def export_onnx(model_path: str, onnx_path: str, img_size: int = 160):
    device = "cpu"
    ckpt = torch.load(model_path, map_location=device)
    model = SmallCNN(num_classes=2)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    dummy = torch.randn(1,3,img_size,img_size, device=device)
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    torch.onnx.export(
        model, dummy, onnx_path,
        input_names=["image"], output_names=["logits"],
        opset_version=17, dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}
    )
    print(f"[OK] Exported ONNX to {onnx_path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True, type=str)
    p.add_argument("--onnx_path", required=True, type=str)
    p.add_argument("--img_size", type=int, default=160)
    args = p.parse_args()
    export_onnx(args.model_path, args.onnx_path, img_size=args.img_size)
