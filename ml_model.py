"""Inference wrapper for EcoSpray's fine-tuned EfficientNet-B0 checkpoint.

The checkpoint format is deliberately simple so training and serving remain
independent: {"class_names": [...], "model_state": state_dict}.
"""

from __future__ import annotations

import os


class ModelUnavailable(RuntimeError):
    """Raised when a model cannot be used; the web app can safely fall back."""


class PlantDiseaseClassifier:
    def __init__(self, model, class_names, transform, device):
        self.model = model
        self.class_names = class_names
        self.transform = transform
        self.device = device

    @classmethod
    def load(cls, checkpoint_path: str):
        if not os.path.isfile(checkpoint_path):
            raise ModelUnavailable(f"Model checkpoint not found: {checkpoint_path}")

        try:
            import torch
            from torchvision.models import efficientnet_b0
            from torchvision.transforms import Compose, CenterCrop, Normalize, Resize, ToTensor
        except ImportError as exc:
            raise ModelUnavailable("Install torch and torchvision to enable ML inference") from exc

        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            class_names = checkpoint["class_names"]
            state_dict = checkpoint["model_state"]
        except (KeyError, TypeError, RuntimeError, ValueError) as exc:
            raise ModelUnavailable("Checkpoint is invalid or incompatible") from exc

        if not isinstance(class_names, list) or not class_names:
            raise ModelUnavailable("Checkpoint has no class names")

        model = efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(in_features, len(class_names))
        model.load_state_dict(state_dict)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        transform = Compose([
            Resize(256), CenterCrop(224), ToTensor(),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        return cls(model, class_names, transform, device)

    def predict_bgr(self, image, top_k=3):
        """Return the top disease labels and confidence for an OpenCV BGR image."""
        import cv2
        import torch
        from PIL import Image

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = self.transform(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor)[0], dim=0)

        top_k = min(max(1, top_k), len(self.class_names))
        values, indexes = torch.topk(probabilities, k=top_k)
        predictions = [
            {"label": self.class_names[index.item()], "confidence": round(value.item() * 100, 2)}
            for value, index in zip(values.cpu(), indexes.cpu())
        ]
        return {"label": predictions[0]["label"], "confidence": predictions[0]["confidence"], "top_predictions": predictions}
