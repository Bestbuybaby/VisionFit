import torch
import torch.nn as nn
from torchvision import models

class VisionFitModel(nn.Module):
    def __init__(self, n_landmarks: int, n_targets: int):
        super().__init__()
        backbone  = models.mobilenet_v2(weights=None)
        self.cnn  = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        in_dim    = 1280 + n_landmarks
        self.head = nn.Sequential(
            nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Dropout(0.4),
            nn.Linear(512, 256),    nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(256, 128),    nn.ReLU(inplace=True),
            nn.Linear(128, n_targets),
        )

    def forward(self, image, lm_features):
        x = self.pool(self.cnn(image)).view(image.size(0), -1)
        return self.head(torch.cat([x, lm_features], dim=1))
