"""Fine-tune EfficientNet-B0 on an ImageFolder-format plant disease dataset.

Example:
    python train_disease_model.py --data-dir data/PlantVillage/color --epochs 12
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def make_loaders(data_dir, batch_size, workers, seed):
    weights = EfficientNet_B0_Weights.DEFAULT
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=weights.transforms().mean, std=weights.transforms().std),
    ])
    validation_transform = weights.transforms()
    raw_dataset = datasets.ImageFolder(data_dir)
    if len(raw_dataset.classes) < 2:
        raise ValueError("The dataset needs at least two class directories")

    indexes = list(range(len(raw_dataset)))
    random.Random(seed).shuffle(indexes)
    split = max(1, int(len(indexes) * 0.2))
    validation_indexes, train_indexes = indexes[:split], indexes[split:]
    train_dataset = datasets.ImageFolder(data_dir, transform=train_transform)
    validation_dataset = datasets.ImageFolder(data_dir, transform=validation_transform)
    loader_options = {"batch_size": batch_size, "num_workers": workers, "pin_memory": torch.cuda.is_available()}
    return (
        DataLoader(Subset(train_dataset, train_indexes), shuffle=True, **loader_options),
        DataLoader(Subset(validation_dataset, validation_indexes), shuffle=False, **loader_options),
        raw_dataset.classes,
    )


def evaluate(model, loader, criterion, device):
    model.eval()
    correct = total = 0
    total_loss = 0.0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="ImageFolder root: one subdirectory per class")
    parser.add_argument("--output", default="models/plant_disease_efficientnet_b0.pt")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train_loader, validation_loader, class_names = make_loaders(
        args.data_dir, args.batch_size, args.workers, args.seed
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {len(class_names)} classes on {device} ({len(train_loader.dataset)} train images)")

    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    best_accuracy = -1.0
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        val_loss, val_accuracy = evaluate(model, validation_loader, criterion, device)
        print(f"epoch={epoch} val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}")
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save({
                "architecture": "efficientnet_b0",
                "class_names": class_names,
                "model_state": model.state_dict(),
                "validation_accuracy": val_accuracy,
            }, output_path)

    print(json.dumps({"checkpoint": str(output_path), "best_validation_accuracy": best_accuracy}, indent=2))


if __name__ == "__main__":
    main()
