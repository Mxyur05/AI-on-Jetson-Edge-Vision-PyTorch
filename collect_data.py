import argparse
import os
import uuid
import cv2


def collect_classification(classes: list[str], out_dir: str, camera_id: int):
    for cls in classes:
        os.makedirs(os.path.join(out_dir, cls), exist_ok=True)
    cap = cv2.VideoCapture(camera_id)
    active_idx = 0
    print("Keys: [0-9] switch class | [s] save frame | [q] quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        display = frame.copy()
        cls_name = classes[active_idx]
        count = len(os.listdir(os.path.join(out_dir, cls_name)))
        cv2.putText(display, f"Class: {cls_name} ({count} imgs) | Press 's' to save", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("EdgeVision Classification Collector", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            fname = os.path.join(out_dir, cls_name, f"{uuid.uuid4().hex[:8]}.jpg")
            cv2.imwrite(fname, frame)
        elif ord("0") <= key <= ord("9"):
            idx = key - ord("0")
            if idx < len(classes):
                active_idx = idx
    cap.release()
    cv2.destroyAllWindows()


def collect_regression(out_dir: str, camera_id: int):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(camera_id)
    latest_frame = None

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and latest_frame is not None:
            h, w, _ = latest_frame.shape
            nx = round((x / w) * 2.0 - 1.0, 4)
            ny = round((y / h) * 2.0 - 1.0, 4)
            fname = os.path.join(out_dir, f"{nx}_{ny}_{uuid.uuid4().hex[:6]}.jpg")
            cv2.imwrite(fname, latest_frame)
            print(f"Saved keypoint ({nx}, {ny}) -> {fname}")

    cv2.namedWindow("EdgeVision Face-XY Keypoint Collector")
    cv2.setMouseCallback("EdgeVision Face-XY Keypoint Collector", on_click)
    print("Click target feature on live feed to save normalized (x, y) sample | [q] quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        latest_frame = frame.copy()
        cv2.putText(frame, "Click target point to annotate | 'q' to quit", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
        cv2.imshow("EdgeVision Face-XY Keypoint Collector", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Webcam dataset collector for classification & regression")
    parser.add_argument("--mode", choices=["classification", "regression"], default="classification")
    parser.add_argument("--classes", nargs="+", default=["thumbs_up", "thumbs_down"])
    parser.add_argument("--out-dir", type=str, default="dataset")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "classification":
        collect_classification(args.classes, args.out_dir, args.camera)
    else:
        collect_regression(args.out_dir, args.camera)
