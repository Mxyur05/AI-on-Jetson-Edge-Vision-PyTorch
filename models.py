import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms


def build_resnet18_classifier(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """ResNet-18 transfer learning model for multi-class image classification (e.g., Thumbs / Emotions)."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_resnet18_regressor(num_outputs: int = 2, pretrained: bool = True) -> nn.Module:
    """ResNet-18 adapted for continuous normalized (x, y) keypoint localization (Face XY)."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_outputs)
    return model


def get_transforms(img_size: int = 224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
