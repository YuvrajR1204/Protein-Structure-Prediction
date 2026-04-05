"""
model.py
--------
CNN classifier for protein contact maps.

Input  : (batch, 1, 128, 128) float tensor
Output : (batch, 3) logits — [enzyme, regulatory, binding]

Architecture:
    4 conv blocks (Conv→BN→ReLU→MaxPool)
    Global Average Pooling
    2 FC layers + Dropout
    Output: 3-class softmax
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────
# BUILDING BLOCKS
# ──────────────────────────────────────────────
class ConvBlock(nn.Module):
    """Conv2d → BatchNorm → ReLU → MaxPool2d"""

    def __init__(self, in_ch: int, out_ch: int, pool: bool = True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2, 2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


# ──────────────────────────────────────────────
# MAIN MODEL
# ──────────────────────────────────────────────
class ContactMapCNN(nn.Module):
    """
    CNN for protein contact map classification.

    Input : (B, 1, 128, 128)
    Output: (B, num_classes)

    Spatial flow:
        128 → 64 → 32 → 16 → 8 → GAP → 128
    """

    def __init__(self, num_classes: int = 3, dropout: float = 0.5):
        super().__init__()

        # Feature extraction
        self.features = nn.Sequential(
            ConvBlock(1,   32, pool=True),   # (B, 32,  64, 64)
            ConvBlock(32,  64, pool=True),   # (B, 64,  32, 32)
            ConvBlock(64,  128, pool=True),  # (B, 128, 16, 16)
            ConvBlock(128, 256, pool=True),  # (B, 256,  8,  8)
            # Extra conv without pool to deepen representation
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        # Global Average Pooling: (B, 256, 8, 8) → (B, 256)
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

        # Weight init
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns softmax probabilities."""
        with torch.no_grad():
            logits = self.forward(x)
            return F.softmax(logits, dim=-1)


# ──────────────────────────────────────────────
# SMALLER MODEL FOR VERY SMALL DATASETS
# ──────────────────────────────────────────────
class ContactMapCNNSmall(nn.Module):
    """
    Lighter version — better for tiny datasets (< 20 samples).
    Uses heavier regularization.
    """

    def __init__(self, num_classes: int = 3, dropout: float = 0.6):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(1,   16, pool=True),   # (B, 16,  64, 64)
            ConvBlock(16,  32, pool=True),   # (B, 32,  32, 32)
            ConvBlock(32,  64, pool=True),   # (B, 64,  16, 16)
            ConvBlock(64, 128, pool=True),   # (B, 128,  8,  8)
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x

    def predict_proba(self, x):
        with torch.no_grad():
            return F.softmax(self.forward(x), dim=-1)


# ──────────────────────────────────────────────
# FACTORY
# ──────────────────────────────────────────────
def build_model(num_classes: int = 3, small: bool = True, **kwargs) -> nn.Module:
    """
    Build model. Use small=True for hackathon (11 training proteins).
    """
    if small:
        model = ContactMapCNNSmall(num_classes=num_classes, **kwargs)
    else:
        model = ContactMapCNN(num_classes=num_classes, **kwargs)
    total = sum(p.numel() for p in model.parameters())
    print(f"Model: {'Small' if small else 'Full'} CNN | params={total:,}")
    return model


# ──────────────────────────────────────────────
# QUICK SANITY CHECK
# ──────────────────────────────────────────────
if __name__ == '__main__':
    model = build_model(small=True)
    x = torch.randn(4, 1, 128, 128)
    out = model(x)
    print(f"Input : {x.shape}")
    print(f"Output: {out.shape}")
    proba = model.predict_proba(x)
    print(f"Proba : {proba}")
