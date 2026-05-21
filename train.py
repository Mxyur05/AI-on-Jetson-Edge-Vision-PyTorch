import argparse
import glob
import os
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.datasets import ImageFolder

from models import build_resnet18_classifier, build_resnet18_regressor, get_transforms


class KeypointRegressionDataset(Dataset):
    """Parses normalized (x, y) coordinates from filenames formatted as x_y_id.jpg."""

    def __init__(self, root_dir: str, transform=None):
        self.paths = glob.glob(os.path.join(root_dir, "*.jpg"))
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        parts = os.path.basename(path).split("_")
        target = torch.tensor([float(parts[0]), float(parts[1])], dtype=torch.float32)
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, target


def main():
    parser = argparse.ArgumentParser(description="Train ResNet-18 for Classification or 2D Regression")
    parser.add_argument("--task", choices=["classification", "regression"], default="classification")
    parser.add_argument("--data-dir", type=str, default="dataset")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--synthetic", action="store_true", help="Run smoke test with synthetic tensors")
    parser.add_argument("--no-pretrained", action="store_true", help="Skip downloading ImageNet weights")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pretrained = not args.no_pretrained
    class_names = []

    if args.synthetic:
        x = torch.randn(32, 3, 224, 224)
        if args.task == "classification":
            class_names = ["class_0", "class_1"]
            y = torch.randint(0, 2, (32,))
        else:
            y = torch.empty(32, 2).uniform_(-1.0, 1.0)
        loader = DataLoader(TensorDataset(x, y), batch_size=args.batch_size, shuffle=True)
    elif args.task == "classification":
        ds = ImageFolder(args.data_dir, transform=get_transforms())
        class_names = ds.classes
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    else:
        ds = KeypointRegressionDataset(args.data_dir, transform=get_transforms())
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    if args.task == "classification":
        model = build_resnet18_classifier(num_classes=max(2, len(class_names)), pretrained=pretrained).to(device)
        criterion = nn.CrossEntropyLoss()
    else:
        model = build_resnet18_regressor(num_outputs=2, pretrained=pretrained).to(device)
        criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for imgs, targets in loader:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"[{args.task.upper()}] Epoch {epoch}/{args.epochs} | Loss: {total_loss / len(loader):.4f}")

    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = f"checkpoints/resnet18_{args.task}.pt"
    torch.save({"task": args.task, "classes": class_names, "state_dict": model.state_dict()}, ckpt_path)
    print(f"Saved model checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
