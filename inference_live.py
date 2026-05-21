import argparse, time, cv2
from PIL import Image
import torch
import torch.nn.functional as F
from models import build_resnet18_classifier, build_resnet18_regressor, get_transforms

def annotate(frame, model, task, classes, transform, device):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor = transform(Image.fromarray(rgb)).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor)[0]
        if task == "classification":
            probs = F.softmax(out, dim=0)
            idx = int(torch.argmax(probs).item())
            cv2.putText(frame, f"{classes[idx]} ({probs[idx].item()*100:.1f}%)", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        else:
            h, w, _ = frame.shape
            px, py = int(((out[0].item() + 1.0) / 2.0) * w), int(((out[1].item() + 1.0) / 2.0) * h)
            cv2.circle(frame, (px, py), 10, (0, 0, 255), -1)
            cv2.putText(frame, f"Target: ({out[0].item():.2f}, {out[1].item():.2f})", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
    return frame

def main():
    p = argparse.ArgumentParser(description="Live webcam or single-image inference with ResNet-18")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--image", type=str, default="", help="Optional image path for headless inference")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    task, classes = ckpt["task"], ckpt.get("classes", [])
    model = build_resnet18_classifier(len(classes), False).to(device) if task == "classification" else build_resnet18_regressor(2, False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    transform = get_transforms()

    if args.image:
        frame = annotate(cv2.imread(args.image), model, task, classes, transform, device)
        cv2.imwrite("prediction_output.jpg", frame)
        print("Saved headless inference result to prediction_output.jpg")
        return

    cap = cv2.VideoCapture(args.camera)
    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret: break
        frame = annotate(frame, model, task, classes, transform, device)
        cv2.putText(frame, f"FPS: {1.0/max(1e-5, time.time()-t0):.1f}", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        try:
            cv2.imshow("EdgeVision Live Inference", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"): break
        except cv2.error:
            cv2.imwrite("prediction_output.jpg", frame)
            print("Headless OpenCV detected: saved frame to prediction_output.jpg")
            break
    cap.release()

if __name__ == "__main__":
    main()
