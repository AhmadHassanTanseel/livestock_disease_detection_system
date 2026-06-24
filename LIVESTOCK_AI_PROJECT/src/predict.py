"""PyTorch MobileNetV2 inference for livestock disease classification."""

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


def _get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(model_path):
    """Load MobileNetV2 checkpoint and return model, class_names, device."""
    device = _get_device()
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(model_path, map_location=device)

    class_names = checkpoint["class_names"]
    num_classes = checkpoint.get("num_classes", len(class_names))

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, class_names, device


def predict_image(image, model, class_names, device):
    """
    Run inference on a PIL image.
    Returns (label, confidence_percent).
    """
    if image.mode != "RGB":
        image = image.convert("RGB")

    tensor = TRANSFORM(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)

    label = class_names[predicted_idx.item()]
    confidence_percent = round(confidence.item() * 100, 2)

    return label, confidence_percent


def get_confidence_status(confidence):
    """Return human-readable confidence status string."""
    if confidence >= 75:
        return "Strong Prediction"
    if confidence >= 50:
        return "Possible Disease / Medium Confidence"
    return "Uncertain / Low Confidence — upload clearer image"
