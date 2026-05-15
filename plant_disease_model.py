from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image


DEFAULT_MODEL_PATH = Path("plant-disease-model.pth")
DEFAULT_TRAIN_DIR = Path(
    "input/new-plant-diseases-dataset/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/train"
)
DEFAULT_LABELS_PATH = Path("class_names.txt")


def _candidate_train_dirs(base_dir: Path) -> list[Path]:
    candidates = []
    for path in base_dir.rglob("train"):
        if path.is_dir():
            candidates.append(path)
    return candidates


def _pick_best_train_dir(candidates: list[Path]) -> Path | None:
    best_path = None
    best_score = -1
    for candidate in candidates:
        try:
            class_dirs = [entry for entry in candidate.iterdir() if entry.is_dir()]
        except OSError:
            continue
        score = len(class_dirs)
        if score > best_score:
            best_score = score
            best_path = candidate
    return best_path


def auto_detect_train_dir(base_dir: Path | str = "input") -> Path:
    base_path = Path(base_dir)
    if base_path.is_file():
        base_path = base_path.parent

    if base_path.exists():
        preferred = base_path / "new-plant-diseases-dataset" / "New Plant Diseases Dataset(Augmented)" / "New Plant Diseases Dataset(Augmented)" / "train"
        if preferred.exists():
            return preferred

        candidates = _candidate_train_dirs(base_path)
        best_candidate = _pick_best_train_dir(candidates)
        if best_candidate is not None:
            return best_candidate

    raise FileNotFoundError(
        f"Could not auto-detect a train folder under {base_path.resolve()}. Provide train_dir explicitly."
    )


def ConvBlock(in_channels: int, out_channels: int, pool: bool = False) -> nn.Sequential:
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(4))
    return nn.Sequential(*layers)


class ImageClassificationBase(nn.Module):
    def training_step(self, batch):
        images, labels = batch
        out = self(images)
        return nn.functional.cross_entropy(out, labels)

    def validation_step(self, batch):
        images, labels = batch
        out = self(images)
        loss = nn.functional.cross_entropy(out, labels)
        acc = accuracy(out, labels)
        return {"val_loss": loss.detach(), "val_accuracy": acc}

    def validation_epoch_end(self, outputs):
        batch_losses = [x["val_loss"] for x in outputs]
        batch_accuracy = [x["val_accuracy"] for x in outputs]
        epoch_loss = torch.stack(batch_losses).mean()
        epoch_accuracy = torch.stack(batch_accuracy).mean()
        return {"val_loss": epoch_loss, "val_accuracy": epoch_accuracy}

    def epoch_end(self, epoch, result):
        print(
            "Epoch [{}], last_lr: {:.5f}, train_loss: {:.4f}, val_loss: {:.4f}, val_acc: {:.4f}".format(
                epoch,
                result["lrs"][-1],
                result["train_loss"],
                result["val_loss"],
                result["val_accuracy"],
            )
        )


def accuracy(outputs, labels):
    _, preds = torch.max(outputs, dim=1)
    return torch.tensor(torch.sum(preds == labels).item() / len(preds))


class ResNet9(ImageClassificationBase):
    def __init__(self, in_channels: int, num_diseases: int):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, 64)
        self.conv2 = ConvBlock(64, 128, pool=True)
        self.res1 = nn.Sequential(ConvBlock(128, 128), ConvBlock(128, 128))
        self.conv3 = ConvBlock(128, 256, pool=True)
        self.conv4 = ConvBlock(256, 512, pool=True)
        self.res2 = nn.Sequential(ConvBlock(512, 512), ConvBlock(512, 512))
        self.classifier = nn.Sequential(nn.MaxPool2d(4), nn.Flatten(), nn.Linear(512, num_diseases))

    def forward(self, xb):
        out = self.conv1(xb)
        out = self.conv2(out)
        out = self.res1(out) + out
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.res2(out) + out
        return self.classifier(out)


def build_transform() -> transforms.Compose:
    return transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])


def load_class_names(train_dir: Path | str | None = None, labels_path: Path | str | None = None) -> list[str]:
    if labels_path is not None:
        path = Path(labels_path)
        if path.exists():
            return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    if train_dir is None:
        train_dir = DEFAULT_TRAIN_DIR

    train_path = Path(train_dir)
    if not train_path.exists():
        try:
            train_path = auto_detect_train_dir(train_path.parent if train_path.parent.exists() else train_path)
        except FileNotFoundError:
            pass

    if train_path.exists():
        return sorted([entry.name for entry in train_path.iterdir() if entry.is_dir()])

    raise FileNotFoundError(
        "Could not find class names. Save them to class_names.txt or point train_dir to the dataset train folder."
    )


def save_class_names(train_dir: Path | str, labels_path: Path | str = DEFAULT_LABELS_PATH) -> list[str]:
    class_names = load_class_names(train_dir=train_dir)
    Path(labels_path).write_text("\n".join(class_names), encoding="utf-8")
    return class_names


def _strip_module_prefix(state_dict: dict) -> dict:
    return {key.replace("module.", "", 1): value for key, value in state_dict.items()}


def _infer_num_classes_from_state_dict(state_dict: dict) -> int | None:
    for key in ("classifier.2.weight", "module.classifier.2.weight"):
        tensor = state_dict.get(key)
        if tensor is not None:
            return int(tensor.shape[0])
    return None


def load_model(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    class_names: Sequence[str] | None = None,
    device: str | torch.device | None = None,
    train_dir: Path | str | None = None,
    labels_path: Path | str | None = None,
):
    model_path = Path(model_path)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    if class_names is None:
        if train_dir is None:
            try:
                train_dir = auto_detect_train_dir("input")
            except FileNotFoundError:
                train_dir = DEFAULT_TRAIN_DIR
        class_names = load_class_names(train_dir=train_dir, labels_path=labels_path)

    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, nn.Module):
        model = checkpoint
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
        if any(key.startswith("module.") for key in state_dict.keys()):
            state_dict = _strip_module_prefix(state_dict)
        num_classes = _infer_num_classes_from_state_dict(state_dict) or len(class_names)
        model = ResNet9(3, num_classes)
        model.load_state_dict(state_dict)
    else:
        raise TypeError(f"Unsupported checkpoint format: {type(checkpoint)!r}")

    model = model.to(device)
    model.eval()
    return model, list(class_names), device


@torch.no_grad()
def predict_image(
    image: Image.Image,
    model: nn.Module,
    class_names: Sequence[str],
    device: str | torch.device | None = None,
    top_k: int = 5,
):
    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)

    transform = build_transform()
    tensor = transform(image).unsqueeze(0).to(device)
    logits = model(tensor)
    probabilities = torch.softmax(logits, dim=1)[0]
    top_k = min(top_k, probabilities.shape[0])
    values, indices = torch.topk(probabilities, k=top_k)

    predictions = [
        {"label": class_names[index.item()], "probability": float(value.item())}
        for value, index in zip(values, indices)
    ]
    return predictions


def open_image(image_path: Path | str) -> Image.Image:
    return Image.open(image_path).convert("RGB")
