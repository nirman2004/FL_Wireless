"""
fl/models.py

Model definitions for Federated Learning.

Uses a modified ResNet18 suitable for CIFAR-10.
"""

import torch.nn as nn
from torchvision.models import resnet18


# ==========================================================
# ResNet18 for CIFAR-10
# ==========================================================

class CNN(nn.Module):
    """
    Modified ResNet18 for CIFAR-10.

    Changes:
        - 3x3 first convolution
        - stride = 1
        - remove maxpool
        - replace final FC layer
    """

    def __init__(self, num_classes=10):
        super().__init__()

        self.model = resnet18(weights=None)

        # ------------------------------------------
        # CIFAR-10 first convolution
        # ------------------------------------------
        self.model.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        # ------------------------------------------
        # Remove ImageNet maxpool
        # ------------------------------------------
        self.model.maxpool = nn.Identity()

        # ------------------------------------------
        # Replace classifier
        # ------------------------------------------
        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            num_classes,
        )

    def forward(self, x):
        return self.model(x)


# ==========================================================
# Aliases
# ==========================================================

# Older files may import ResNet18CIFAR
ResNet18CIFAR = CNN


def get_model(num_classes=10):
    """
    Returns a new model instance.
    """
    return CNN(num_classes=num_classes)