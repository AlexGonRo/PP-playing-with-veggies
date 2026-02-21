import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights


class CustomEfficientNet(nn.Module):
    """EfficientNet-B0 with frozen feature extraction and a custom classifier head."""

    def __init__(self, num_classes=15):
        super().__init__()

        self.model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

        # Freeze all feature extraction layers
        for param in self.model.features.parameters():
            param.requires_grad = False

        # Replace classifier head (original: Dropout → Linear(1280, 1000))
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(1280, num_classes)
        )

    def forward(self, x):
        return self.model(x)
