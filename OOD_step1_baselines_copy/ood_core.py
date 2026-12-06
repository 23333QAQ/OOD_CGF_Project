"""Shared model, data processing and OOD metrics for the course project."""
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models, transforms

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def device_from_arg(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def get_transforms(training: bool):
    ops = []
    if training:
        ops += [transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip()]
    ops += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(ops)


def split_cifar10_indices(seed: int, val_size: int = 5000):
    """Return disjoint train/validation indices within CIFAR-10's 50k train set."""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(50000)
    return indices[val_size:], indices[:val_size]


class CIFARResNet18(nn.Module):
    """ResNet18 adapted for 32x32 CIFAR images, 10 output classes."""
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.backbone.maxpool = nn.Identity()
        feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.classifier = nn.Linear(feature_dim, 10)

    def forward(self, x, return_features=False):
        features = self.backbone(x)
        logits = self.classifier(features)
        if return_features:
            return logits, F.normalize(features, p=2, dim=1)
        return logits


def ood_metrics(id_scores, ood_scores):
    """Higher scores mean more likely in-distribution (ID is the positive class)."""
    from sklearn.metrics import roc_auc_score
    id_scores = np.asarray(id_scores, dtype=np.float64)
    ood_scores = np.asarray(ood_scores, dtype=np.float64)
    if id_scores.size == 0 or ood_scores.size == 0:
        raise ValueError("Both ID and OOD scores must contain observations.")
    labels = np.r_[np.ones(len(id_scores)), np.zeros(len(ood_scores))]
    scores = np.r_[id_scores, ood_scores]
    auroc = float(roc_auc_score(labels, scores))
    # Empirical threshold accepting about 95% of ID samples.
    # Exact FPR95 conventions/interpolation can differ slightly across libraries.
    threshold = float(np.quantile(id_scores, 0.05))
    fpr95 = float(np.mean(ood_scores >= threshold))
    return {"AUROC": auroc, "FPR95": fpr95, "ID_threshold95": threshold}
