"""Model tanımı ve çıkarım (inference) mantığı.

Model, 1. görevde Google Colab üzerinde eğitilen "Deney C" modelidir:
ImageNet ile önceden eğitilmiş, donuk bir ResNet50 omurgası üzerine iki başlık eklenmiştir.

- Sınıflandırma başlığı: global average pooling sonrası 2048 boyutlu vektör -> 3 sınıf
- Kutu başlığı: pooling öncesi 2048×7×7 özellik haritası -> normalize (x_min, y_min, x_max, y_max)

Omurga eğitim boyunca hiç değişmediği için `models/detector_heads.pth` dosyası yalnızca
eğitilen başlıkların ağırlıklarını içerir; omurga torchvision'ın standart ImageNet
ağırlıklarından kurulur (Docker imajı oluşturulurken indirilip imaja gömülür).
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50

WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "models" / "detector_heads.pth"


def make_classifier(in_features: int, num_classes: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_features, 512), nn.ReLU(), nn.Dropout(),
        nn.Linear(512, 512), nn.ReLU(), nn.Dropout(),
        nn.Linear(512, num_classes))


class SpatialObjectDetector(nn.Module):
    """ResNet50 omurgası + uzamsal kutu başlığı + sınıflandırma başlığı."""

    def __init__(self, num_classes: int, image_size: int = 224):
        super().__init__()
        base = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        channels, grid = base.fc.in_features, image_size // 32
        self.backbone = nn.Sequential(*list(base.children())[:-2])  # çıkış: 2048 × 7 × 7
        self.regressor = nn.Sequential(
            nn.Conv2d(channels, 256, kernel_size=1), nn.ReLU(), nn.Flatten(),
            nn.Linear(256 * grid * grid, 128), nn.ReLU(),
            nn.Linear(128, 32), nn.ReLU(),
            nn.Linear(32, 4), nn.Sigmoid())
        self.classifier = make_classifier(channels, num_classes)

    def forward(self, x: torch.Tensor):
        fmap = self.backbone(x)
        return self.regressor(fmap), self.classifier(fmap.mean(dim=(2, 3)))


class Detector:
    """Modeli bir kez yükler; ham görüntü baytlarından tahmin üretir."""

    def __init__(self, weights_path: Path = WEIGHTS_PATH):
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        if ckpt.get("arch") != "SpatialObjectDetector":
            raise ValueError(f"Beklenmeyen model mimarisi: {ckpt.get('arch')}")

        self.classes: list[str] = ckpt["classes"]
        self.image_size: int = ckpt["image_size"]
        self.mean = torch.tensor(ckpt["mean"]).view(3, 1, 1)
        self.std = torch.tensor(ckpt["std"]).view(3, 1, 1)

        self.model = SpatialObjectDetector(len(self.classes), self.image_size)
        self.model.regressor.load_state_dict(ckpt["regressor_state"])
        self.model.classifier.load_state_dict(ckpt["classifier_state"])
        self.model.eval()

    def preprocess(self, data: bytes) -> tuple[torch.Tensor, int, int]:
        """Eğitimdekiyle aynı ön işleme: BGR -> RGB, 224×224, ImageNet normalizasyonu."""
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Dosya geçerli bir görüntü olarak okunamadı.")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        resized = cv2.resize(image, (self.image_size, self.image_size))
        x = torch.from_numpy(resized).permute(2, 0, 1).float().div(255)
        return ((x - self.mean) / self.std).unsqueeze(0), width, height

    @torch.inference_mode()
    def predict(self, data: bytes) -> dict:
        start = time.perf_counter()
        x, width, height = self.preprocess(data)
        box, logits = self.model(x)
        probs = logits.softmax(dim=1)[0]
        idx = int(probs.argmax())

        x1, y1, x2, y2 = (box[0].numpy() * np.array([width, height, width, height])).round().astype(int)
        x1, x2 = np.clip(sorted((x1, x2)), 0, width)   # köşe sırasını garanti et, görüntü sınırına kırp
        y1, y2 = np.clip(sorted((y1, y2)), 0, height)
        return {
            "label": self.classes[idx],
            "probability": round(float(probs[idx]), 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(self.classes, probs)},
            "bbox": {"x_min": int(x1), "y_min": int(y1), "x_max": int(x2), "y_max": int(y2)},
            "image_size": {"width": width, "height": height},
            "inference_ms": round((time.perf_counter() - start) * 1000, 1),
        }
